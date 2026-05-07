"""
Conditional Neural Spline Flow (NSF) for 3‑D Bayesian Localization.

Implements the rational‑quadratic spline coupling transform from
    Durkan et al. (2019), "Neural Spline Flows"  (arXiv:1906.04032)
entirely from scratch in PyTorch — no external normalizing‑flow library
is required.

Architecture overview
---------------------
    base distribution              z_0 ~ N(0, I_3)
           |
    K coupling layers              each: split dims → conditioner MLP → RQ‑spline
           |                       masking alternates [1,0,1] / [0,1,0]
    observed space                 x = T(z_0 ; context)  ∈ [0, 1]^3

Conditioning is injected into each coupling layer's conditioner MLP,
which receives (unchanged_dims, context_vector) and outputs the spline
parameters (widths, heights, derivatives) for the transformed dims.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .base import BaseLocalizationModel, ConditioningNetwork


# ======================================================================
# Rational‑Quadratic Spline (Durkan 2019 — Appendix A)
# ======================================================================

DEFAULT_MIN_BIN_WIDTH = 1e-3
DEFAULT_MIN_BIN_HEIGHT = 1e-3
DEFAULT_MIN_DERIVATIVE = 1e-3


def _searchsorted(sorted_sequence, values):
    """
    Batched searchsorted.

    sorted_sequence : (..., K)  — monotonically increasing along last dim
    values          : (...)     — same leading shape, no trailing K dim

    Returns indices in [0, K-1] such that
        sorted_sequence[..., idx] <= values < sorted_sequence[..., idx+1]
    """
    return torch.searchsorted(sorted_sequence, values.unsqueeze(-1)).squeeze(-1) - 1


def rational_quadratic_spline(
    inputs,
    unnormalized_widths,
    unnormalized_heights,
    unnormalized_derivatives,
    inverse=False,
    left=0.0,
    right=1.0,
    bottom=0.0,
    top=1.0,
    min_bin_width=DEFAULT_MIN_BIN_WIDTH,
    min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
    min_derivative=DEFAULT_MIN_DERIVATIVE,
):
    """
    Apply a monotonic rational‑quadratic spline to *inputs*.

    Parameters
    ----------
    inputs : (...,)            values to transform
    unnormalized_widths : (..., K)   raw bin‑width logits
    unnormalized_heights : (..., K)  raw bin‑height logits
    unnormalized_derivatives : (..., K+1) raw derivative params (incl. boundary)
    inverse : bool
    left, right, bottom, top : float   interval bounds

    Returns
    -------
    outputs    : (...,)
    logabsdet  : (...,)   log |dy/dx|
    """
    num_bins = unnormalized_widths.shape[-1]

    # --- widths → cumulative positions in [left, right] ---
    widths = F.softmax(unnormalized_widths, dim=-1)
    widths = min_bin_width + (1.0 - min_bin_width * num_bins) * widths
    cumwidths = torch.cumsum(widths, dim=-1)
    cumwidths = F.pad(cumwidths, pad=(1, 0), mode="constant", value=0.0)
    cumwidths = (right - left) * cumwidths + left
    cumwidths[..., 0] = left
    cumwidths[..., -1] = right
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    # --- heights → cumulative positions in [bottom, top] ---
    heights = F.softmax(unnormalized_heights, dim=-1)
    heights = min_bin_height + (1.0 - min_bin_height * num_bins) * heights
    cumheights = torch.cumsum(heights, dim=-1)
    cumheights = F.pad(cumheights, pad=(1, 0), mode="constant", value=0.0)
    cumheights = (top - bottom) * cumheights + bottom
    cumheights[..., 0] = bottom
    cumheights[..., -1] = top
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    # --- derivatives (positive, via softplus) ---
    derivatives = min_derivative + F.softplus(unnormalized_derivatives)

    # --- locate bin ---
    if inverse:
        bin_idx = _searchsorted(cumheights, inputs).clamp(0, num_bins - 1)
    else:
        bin_idx = _searchsorted(cumwidths, inputs).clamp(0, num_bins - 1)

    # gather per‑sample bin parameters
    idx = bin_idx.unsqueeze(-1)
    input_cumwidths = cumwidths.gather(-1, idx).squeeze(-1)
    input_bin_widths = widths.gather(-1, idx).squeeze(-1)
    input_cumheights = cumheights.gather(-1, idx).squeeze(-1)
    input_heights = heights.gather(-1, idx).squeeze(-1)

    delta = heights / widths
    input_delta = delta.gather(-1, idx).squeeze(-1)

    input_derivatives = derivatives.gather(-1, idx).squeeze(-1)
    input_derivatives_p1 = derivatives[..., 1:].gather(-1, idx).squeeze(-1)

    # --- forward / inverse spline ---
    if inverse:
        a = (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_p1 - 2.0 * input_delta
        ) + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_p1 - 2.0 * input_delta
        )
        c = -input_delta * (inputs - input_cumheights)
        discriminant = b.pow(2) - 4.0 * a * c
        discriminant = discriminant.clamp(min=0)            # numerical safety
        root = (2.0 * c) / (-b - torch.sqrt(discriminant))
        outputs = root * input_bin_widths + input_cumwidths

        theta_one_minus_theta = root * (1.0 - root)
        denominator = input_delta + (
            (input_derivatives + input_derivatives_p1 - 2.0 * input_delta)
            * theta_one_minus_theta
        )
        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_p1 * root.pow(2)
            + 2.0 * input_delta * theta_one_minus_theta
            + input_derivatives * (1.0 - root).pow(2)
        )
        logabsdet = torch.log(derivative_numerator + 1e-12) - 2.0 * torch.log(
            denominator + 1e-12
        )
        return outputs, -logabsdet  # inverse Jacobian
    else:
        theta = (inputs - input_cumwidths) / input_bin_widths
        theta = theta.clamp(0, 1)                           # numerical safety
        theta_one_minus_theta = theta * (1.0 - theta)

        numerator = input_heights * (
            input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta
        )
        denominator = input_delta + (
            (input_derivatives + input_derivatives_p1 - 2.0 * input_delta)
            * theta_one_minus_theta
        )
        outputs = input_cumheights + numerator / denominator

        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_p1 * theta.pow(2)
            + 2.0 * input_delta * theta_one_minus_theta
            + input_derivatives * (1.0 - theta).pow(2)
        )
        logabsdet = torch.log(derivative_numerator + 1e-12) - 2.0 * torch.log(
            denominator + 1e-12
        )
        return outputs, logabsdet


# ======================================================================
# Coupling layer
# ======================================================================

class CouplingLayer(nn.Module):
    """
    Affine‑free coupling layer that uses a rational‑quadratic spline
    transform on the *transformed* dimensions, conditioned on the
    *unchanged* dimensions **plus** an external context vector.
    """

    def __init__(self, mask, context_dim, hidden_dim=64, num_bins=8):
        """
        Parameters
        ----------
        mask       : (3,) bool tensor — True for dims that are *unchanged*
        context_dim: int  — size of the external context vector
        hidden_dim : int  — conditioner MLP hidden size
        num_bins   : int  — number of spline bins (K)
        """
        super().__init__()
        self.register_buffer("mask", mask)
        self.num_bins = num_bins

        n_unchanged = int(mask.sum().item())
        n_transformed = 3 - n_unchanged

        # The conditioner MLP outputs (widths, heights, derivatives) for
        # each transformed dimension.
        # widths: K, heights: K, derivatives: K+1  → per dim: 3K+1
        out_features = n_transformed * (3 * num_bins + 1)

        self.conditioner = nn.Sequential(
            nn.Linear(n_unchanged + context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x, context, inverse=False):
        """
        Parameters
        ----------
        x       : (batch, 3)
        context : (batch, context_dim)
        inverse : bool

        Returns
        -------
        y          : (batch, 3)
        logabsdet  : (batch,)
        """
        x_unchanged = x[:, self.mask]
        x_transform = x[:, ~self.mask]

        # predict spline params from unchanged dims + context
        conditioner_input = torch.cat([x_unchanged, context], dim=-1)
        params = self.conditioner(conditioner_input)

        n_transformed = x_transform.shape[-1]
        K = self.num_bins
        # reshape to (batch, n_transformed, 3K+1)
        params = params.view(-1, n_transformed, 3 * K + 1)

        W = params[..., :K]          # unnormalized widths
        H = params[..., K : 2 * K]   # unnormalized heights
        D = params[..., 2 * K :]     # unnormalized derivatives (K+1)

        # apply spline element‑wise over transformed dims
        y_transform, logabsdet = rational_quadratic_spline(
            x_transform, W, H, D,
            inverse=inverse,
            left=0.0, right=1.0, bottom=0.0, top=1.0,
        )
        # logabsdet has shape (batch, n_transformed) → sum over dims
        logabsdet = logabsdet.sum(dim=-1)

        # reassemble
        y = torch.empty_like(x)
        y[:, self.mask] = x_unchanged
        y[:, ~self.mask] = y_transform
        return y, logabsdet


# ======================================================================
# Full Conditional NSF Model
# ======================================================================

class ConditionalNSF(BaseLocalizationModel):
    """
    Conditional Neural Spline Flow for estimating P(x | z, V).

    Hyperparameters (via config dict)
    ---------------------------------
    latent_dim       : int   — dimensionality of z
    voxel_dim        : int   — dimensionality of V
    context_dim      : int   — conditioning vector size (default 128)
    hidden_dim       : int   — conditioner MLP hidden size (default 64)
    num_flow_layers  : int   — number of coupling layers (default 6)
    num_bins         : int   — RQ‑spline bins per dim (default 8)
    """

    def __init__(self, config):
        super().__init__()

        latent_dim = config["latent_dim"]
        voxel_dim = config["voxel_dim"]
        context_dim = config.get("context_dim", 128)
        hidden_dim = config.get("hidden_dim", 64)
        num_layers = config.get("num_flow_layers", 6)
        num_bins = config.get("num_bins", 8)

        self.context_net = ConditioningNetwork(
            latent_dim, voxel_dim, context_dim=context_dim
        )

        # alternating masks: [True, False, True] and [False, True, False]
        masks = [
            torch.tensor([True, False, True]),
            torch.tensor([False, True, False]),
        ]

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(
                CouplingLayer(
                    mask=masks[i % 2],
                    context_dim=context_dim,
                    hidden_dim=hidden_dim,
                    num_bins=num_bins,
                )
            )

    # --- log probability (exact, via change of variables) ---
    def log_prob(self, x, z, V):
        """
        Compute log p(x | z, V).

        Parameters
        ----------
        x : (batch, 3)  — coordinates in [0, 1]^3
        z : (batch, latent_dim)
        V : (batch, voxel_dim)

        Returns
        -------
        log_prob : (batch,)
        """
        context = self.context_net(z, V)
        log_det_total = torch.zeros(x.shape[0], device=x.device)

        # inverse pass: observed → base (in [0,1]³)
        u = x
        for layer in reversed(self.layers):
            u, logabsdet = layer(u, context, inverse=True)
            log_det_total += logabsdet  # accumulate inverse log‑det

        # logit transform: [0,1]³ → ℝ³ (bridge to Gaussian base)
        u_clamped = u.clamp(1e-6, 1.0 - 1e-6)
        u_logit = torch.log(u_clamped / (1.0 - u_clamped))
        # Jacobian of logit: d(logit)/du = 1/(u(1-u))
        # log|det| = -sum log(u(1-u)) per sample
        log_det_logit = -torch.log(u_clamped * (1.0 - u_clamped)).sum(dim=-1)
        log_det_total += log_det_logit

        # base distribution: standard 3‑D Gaussian (now evaluated in ℝ³)
        log_prob_base = -0.5 * (u_logit.pow(2).sum(dim=-1) + 3.0 * np.log(2.0 * np.pi))

        return log_prob_base + log_det_total

    # --- sample ---
    @torch.no_grad()
    def sample(self, z, V, n_samples=100):
        """
        Sample coordinates from the learned distribution.

        Returns
        -------
        samples : (batch, n_samples, 3)
        """
        context = self.context_net(z, V)                     # (batch, C)
        batch = z.shape[0]

        # expand context for n_samples
        ctx = context.unsqueeze(1).expand(-1, n_samples, -1)  # (B, n, C)
        ctx = ctx.reshape(batch * n_samples, -1)              # (B*n, C)

        # sample from Gaussian base in ℝ³, then sigmoid to [0,1]³
        u = torch.randn(batch * n_samples, 3, device=z.device)
        u = torch.sigmoid(u)  # map to [0,1]³ (inverse of logit)

        # forward pass: base [0,1]³ → observed [0,1]³
        for layer in self.layers:
            u, _ = layer(u, ctx, inverse=False)

        return u.view(batch, n_samples, 3).clamp(0.0, 1.0)

    # --- training loss ---
    def compute_loss(self, z, V, y):
        """Negative log‑likelihood."""
        return -self.log_prob(y, z, V).mean()
