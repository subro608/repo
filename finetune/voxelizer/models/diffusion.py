"""
Conditional Denoising Diffusion Probabilistic Model (DDPM) for 3‑D
Bayesian Localization.

Based on:
    Ho et al. (2020), "Denoising Diffusion Probabilistic Models"

Since the output is low‑dimensional (3‑D coordinates), we use a
lightweight MLP with residual connections instead of a U‑Net.

Architecture overview
---------------------
    Forward process:    x_0  →  x_1  → ··· →  x_T ~ N(0, I)
    Reverse process:    x_T  →  x_{T-1}  → ··· →  x_0   (learned)

    The denoiser ε_θ(x_t, t, c) predicts the noise added at step t,
    conditioned on context c = f(z, V).

Training loss:  E[ || ε − ε_θ(x_t, t, c) ||² ]
Sampling:       Ancestral sampling from T → 0.
"""

import math
import torch
import torch.nn as nn

from .base import (
    BaseLocalizationModel,
    ConditioningNetwork,
    ResidualBlock,
    sinusoidal_embedding,
)


class ConditionalDenoiser(nn.Module):
    """
    MLP‑based noise predictor ε_θ(x_t, t, c).

    Inputs are concatenated: [x_t (3), time_embed (time_dim), context (ctx_dim)]
    then passed through residual blocks.
    """

    def __init__(self, data_dim=3, context_dim=128, time_dim=64,
                 hidden_dim=256, num_blocks=4):
        super().__init__()
        self.time_dim = time_dim

        # project sinusoidal time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # input projection
        self.input_proj = nn.Linear(data_dim + context_dim, hidden_dim)

        # residual blocks
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim) for _ in range(num_blocks)]
        )

        # output
        self.out = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(self, x_t, t, context):
        """
        Parameters
        ----------
        x_t     : (batch, 3)
        t       : (batch,)  — integer timestep
        context : (batch, context_dim)

        Returns
        -------
        eps_pred : (batch, 3)
        """
        t_emb = sinusoidal_embedding(t, self.time_dim)   # (B, time_dim)
        t_emb = self.time_mlp(t_emb)                     # (B, hidden)

        h = self.input_proj(torch.cat([x_t, context], dim=-1))
        h = h + t_emb                                    # inject time
        for block in self.blocks:
            h = block(h)
        return self.out(h)


# ======================================================================
# DDPM Diffusion Schedule
# ======================================================================

class DiffusionSchedule:
    """Pre‑computed linear noise schedule."""

    def __init__(self, T=100, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T
        betas = torch.linspace(beta_start, beta_end, T, device=device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bar = self.alpha_bar.to(device)
        self.sqrt_alpha_bar = self.sqrt_alpha_bar.to(device)
        self.sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bar.to(device)
        return self


# ======================================================================
# Conditional Diffusion Model
# ======================================================================

class ConditionalDiffusion(BaseLocalizationModel):
    """
    Conditional DDPM for estimating P(x | z, V).

    Hyperparameters (via config dict)
    ---------------------------------
    latent_dim   : int
    voxel_dim    : int
    context_dim  : int  (default 128)
    time_dim     : int  (default 64)
    hidden_dim   : int  (default 256)
    num_blocks   : int  (default 4)
    T            : int  (default 100) — number of diffusion steps
    beta_start   : float (default 1e‑4)
    beta_end     : float (default 0.02)
    """

    def __init__(self, config):
        super().__init__()

        latent_dim = config["latent_dim"]
        voxel_dim = config["voxel_dim"]
        context_dim = config.get("context_dim", 128)
        time_dim = config.get("time_dim", 64)
        hidden_dim = config.get("hidden_dim", 256)
        num_blocks = config.get("num_blocks", 4)
        self.T = config.get("T", 100)

        self.context_net = ConditioningNetwork(
            latent_dim, voxel_dim, context_dim=context_dim
        )
        self.denoiser = ConditionalDenoiser(
            data_dim=3,
            context_dim=context_dim,
            time_dim=time_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
        )
        self.schedule = DiffusionSchedule(
            T=self.T,
            beta_start=config.get("beta_start", 1e-4),
            beta_end=config.get("beta_end", 0.02),
        )

    def _ensure_schedule_device(self, device):
        if self.schedule.betas.device != device:
            self.schedule = self.schedule.to(device)

    # --- training loss ---
    def compute_loss(self, z, V, y):
        """
        Standard DDPM training objective:
            L = E_t,ε [ || ε − ε_θ(x_t, t, c) ||² ]
        """
        device = y.device
        self._ensure_schedule_device(device)
        batch = y.shape[0]

        context = self.context_net(z, V)

        # sample random timestep per sample
        t = torch.randint(0, self.T, (batch,), device=device)

        # sample noise
        eps = torch.randn_like(y)

        # noisy version of y
        sqrt_ab = self.schedule.sqrt_alpha_bar[t].unsqueeze(-1)       # (B,1)
        sqrt_1_ab = self.schedule.sqrt_one_minus_alpha_bar[t].unsqueeze(-1)
        x_t = sqrt_ab * y + sqrt_1_ab * eps

        # predict noise
        eps_pred = self.denoiser(x_t, t.float(), context)

        return nn.functional.mse_loss(eps_pred, eps)

    # --- sampling (ancestral) ---
    @torch.no_grad()
    def sample(self, z, V, n_samples=100):
        device = z.device
        self._ensure_schedule_device(device)
        batch = z.shape[0]

        context = self.context_net(z, V)                      # (B, C)
        ctx = context.unsqueeze(1).expand(-1, n_samples, -1)  # (B, n, C)
        ctx = ctx.reshape(batch * n_samples, -1)

        # start from pure noise
        x = torch.randn(batch * n_samples, 3, device=device)

        for i in reversed(range(self.T)):
            t = torch.full((batch * n_samples,), i, device=device, dtype=torch.float)

            eps_pred = self.denoiser(x, t, ctx)

            alpha = self.schedule.alphas[i]
            alpha_bar = self.schedule.alpha_bar[i]
            beta = self.schedule.betas[i]

            # DDPM mean prediction
            coeff = beta / self.schedule.sqrt_one_minus_alpha_bar[i]
            mean = (1.0 / alpha.sqrt()) * (x - coeff * eps_pred)

            if i > 0:
                noise = torch.randn_like(x)
                sigma = beta.sqrt()
                x = mean + sigma * noise
            else:
                x = mean

        return x.view(batch, n_samples, 3).clamp(0.0, 1.0)
