"""
Hybrid Bayesian Model for 3‑D Bayesian Localization.

Implements the structured Bayesian approach:

    P(x | z, V)  ∝  P(x | z) · P(x | V)

where:
    P(x | z)  — learned prior   (neural network → Gaussian Mixture Model)
    P(x | V)  — spatial likelihood (neural network → Gaussian Mixture Model)

The product of two GMMs is not a GMM in closed form, but the product of
individual Gaussian components *is* Gaussian.  We enumerate all K₁ × K₂
component pairs, compute their product Gaussians, and normalise.

Training objective: negative log‑likelihood of the product distribution
evaluated at the true coordinate y.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLocalizationModel, ConditioningNetwork


# ======================================================================
# Gaussian Mixture Model head
# ======================================================================

class GMMHead(nn.Module):
    """
    Predicts the parameters of a K‑component diagonal‑covariance GMM
    in 3‑D from a conditioning vector.

    Outputs per component:
        π_k          : mixture weight  (via softmax)
        μ_k          : 3‑D mean        (sigmoid → [0, 1]³)
        log_σ²_k     : 3‑D log‑variance  (unconstrained)
    """

    def __init__(self, input_dim, n_components=5, hidden_dim=128):
        super().__init__()
        self.n_components = n_components

        # per component: 1 (weight) + 3 (mean) + 3 (log_var) = 7
        out_dim = n_components * 7

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, h):
        """
        Parameters
        ----------
        h : (batch, input_dim)

        Returns
        -------
        log_weights : (batch, K)
        means       : (batch, K, 3)   in [0, 1]
        log_vars    : (batch, K, 3)
        """
        params = self.net(h)
        params = params.view(-1, self.n_components, 7)

        log_weights = F.log_softmax(params[..., 0], dim=-1)   # (B, K)
        means = torch.sigmoid(params[..., 1:4])               # (B, K, 3)
        log_vars = params[..., 4:7]                            # (B, K, 3)

        return log_weights, means, log_vars


# ======================================================================
# Product‑of‑Gaussians utilities
# ======================================================================

def _gaussian_log_prob(x, mean, log_var):
    """
    Diagonal Gaussian log‑probability.

    x    : (... , 3)
    mean : (... , 3)
    log_var : (... , 3)

    Returns (... ,) — summed over the 3 dimensions.
    """
    var = log_var.exp()
    return -0.5 * (
        3.0 * math.log(2.0 * math.pi)
        + log_var.sum(dim=-1)
        + ((x - mean).pow(2) / var).sum(dim=-1)
    )


def _product_of_two_gaussians(mu1, lv1, mu2, lv2):
    """
    Product of two diagonal Gaussians (component‑wise).

    Returns the parameters of the resulting (un‑normalised) Gaussian and
    the log of the normalisation constant.

    Parameters
    ----------
    mu1, mu2   : (..., 3)
    lv1, lv2   : (..., 3)   log‑variance

    Returns
    -------
    mu_prod    : (..., 3)
    lv_prod    : (..., 3)
    log_norm   : (...,)      log‑normalisation constant
    """
    var1 = lv1.exp()
    var2 = lv2.exp()
    var_prod = 1.0 / (1.0 / var1 + 1.0 / var2)
    mu_prod = var_prod * (mu1 / var1 + mu2 / var2)
    lv_prod = var_prod.log()

    # log normalisation: C = N(μ₁; μ₂, σ₁²+σ₂²)
    # Need log(var1 + var2), not log(var1 * var2)
    lv_sum = torch.logaddexp(lv1, lv2)  # log(exp(lv1) + exp(lv2)) = log(var1 + var2)
    log_norm = _gaussian_log_prob(mu1, mu2, lv_sum.clamp(min=-20))
    return mu_prod, lv_prod, log_norm


# ======================================================================
# Hybrid Bayesian Model
# ======================================================================

class HybridBayesian(BaseLocalizationModel):
    """
    Structured Bayesian model: P(x|z,V) ∝ P(x|z)·P(x|V).

    Both P(x|z) and P(x|V) are parameterised as Gaussian Mixture Models.
    The product is evaluated by enumerating all K₁×K₂ component pairs.

    Hyperparameters (via config dict)
    ---------------------------------
    latent_dim   : int
    voxel_dim    : int
    n_components : int  (default 5) — components per GMM head
    hidden_dim   : int  (default 128)
    """

    def __init__(self, config):
        super().__init__()

        latent_dim = config["latent_dim"]
        voxel_dim = config["voxel_dim"]
        K = config.get("n_components", 5)
        hidden_dim = config.get("hidden_dim", 128)

        # prior network: z → GMM params
        self.prior_encoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.prior_gmm = GMMHead(hidden_dim, n_components=K, hidden_dim=hidden_dim)

        # likelihood network: V → GMM params
        self.likelihood_encoder = nn.Sequential(
            nn.Linear(voxel_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.likelihood_gmm = GMMHead(hidden_dim, n_components=K, hidden_dim=hidden_dim)

    def _product_log_prob(self, x, z, V):
        """
        Evaluate log P(x | z, V) under the product‑of‑GMMs model.

        Parameters
        ----------
        x : (batch, 3)
        z : (batch, latent_dim)
        V : (batch, voxel_dim)

        Returns
        -------
        log_prob : (batch,)
        """
        # prior GMM
        h_prior = self.prior_encoder(z)
        lw1, mu1, lv1 = self.prior_gmm(h_prior)     # (B,K1), (B,K1,3), (B,K1,3)

        # likelihood GMM
        h_lik = self.likelihood_encoder(V)
        lw2, mu2, lv2 = self.likelihood_gmm(h_lik)   # (B,K2), (B,K2,3), (B,K2,3)

        K1 = lw1.shape[1]
        K2 = lw2.shape[1]
        B = x.shape[0]

        # enumerate all K1 x K2 pairs
        # expand: (B, K1, 1, ...) x (B, 1, K2, ...) → (B, K1, K2, ...)
        mu1_e = mu1.unsqueeze(2).expand(-1, -1, K2, -1)   # (B, K1, K2, 3)
        lv1_e = lv1.unsqueeze(2).expand(-1, -1, K2, -1)
        mu2_e = mu2.unsqueeze(1).expand(-1, K1, -1, -1)   # (B, K1, K2, 3)
        lv2_e = lv2.unsqueeze(1).expand(-1, K1, -1, -1)

        # product Gaussian for each pair
        mu_prod, lv_prod, log_norm = _product_of_two_gaussians(
            mu1_e, lv1_e, mu2_e, lv2_e
        )  # each (B, K1, K2, 3) or (B, K1, K2)

        # log weight of each product component
        lw1_e = lw1.unsqueeze(2).expand(-1, -1, K2)     # (B, K1, K2)
        lw2_e = lw2.unsqueeze(1).expand(-1, K1, -1)
        log_weights_prod = lw1_e + lw2_e + log_norm     # (B, K1, K2)

        # evaluate each product Gaussian at x
        x_e = x.unsqueeze(1).unsqueeze(1).expand(-1, K1, K2, -1)  # (B,K1,K2,3)
        log_probs = _gaussian_log_prob(x_e, mu_prod, lv_prod)     # (B,K1,K2)

        # combine: log Σ_{i,j} w_{ij} N(x; μ_{ij}, σ_{ij})
        log_total = log_weights_prod + log_probs         # (B, K1, K2)
        log_total = log_total.view(B, K1 * K2)

        # log‑sum‑exp for the mixture
        return torch.logsumexp(log_total, dim=-1)        # (B,)

    def compute_loss(self, z, V, y):
        """Negative log‑likelihood of the product distribution."""
        return -self._product_log_prob(y, z, V).mean()

    @torch.no_grad()
    def sample(self, z, V, n_samples=100):
        """
        Sample from the product distribution via importance sampling.

        We draw proposal samples from the prior GMM P(x|z), then
        re‑weight by the likelihood P(x|V) and resample.
        """
        B = z.shape[0]
        device = z.device

        # ---- prior GMM ----
        h_prior = self.prior_encoder(z)
        lw1, mu1, lv1 = self.prior_gmm(h_prior)     # (B,K), (B,K,3), (B,K,3)
        K1 = lw1.shape[1]

        # sample component indices
        weights = lw1.exp()                           # (B, K)
        comp_idx = torch.multinomial(
            weights.unsqueeze(1).expand(-1, n_samples, -1).reshape(B * n_samples, K1),
            num_samples=1
        ).squeeze(-1)                                 # (B*n,)

        mu_sel = mu1.unsqueeze(1).expand(-1, n_samples, -1, -1)
        mu_sel = mu_sel.reshape(B * n_samples, K1, 3)
        lv_sel = lv1.unsqueeze(1).expand(-1, n_samples, -1, -1)
        lv_sel = lv_sel.reshape(B * n_samples, K1, 3)

        idx = comp_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, 3)
        mu_chosen = mu_sel.gather(1, idx).squeeze(1)     # (B*n, 3)
        lv_chosen = lv_sel.gather(1, idx).squeeze(1)

        # sample from chosen component
        std = (0.5 * lv_chosen).exp()
        proposals = mu_chosen + std * torch.randn_like(std)
        proposals = proposals.clamp(0.0, 1.0)

        # ---- importance weights: P(x|V) / proposal density ----
        h_lik = self.likelihood_encoder(V)
        lw2, mu2, lv2 = self.likelihood_gmm(h_lik)

        # evaluate likelihood GMM at proposals
        proposals_r = proposals.view(B, n_samples, 3)
        proposals_e = proposals_r.unsqueeze(2).expand(-1, -1, lw2.shape[1], -1)
        mu2_e = mu2.unsqueeze(1).expand(-1, n_samples, -1, -1)
        lv2_e = lv2.unsqueeze(1).expand(-1, n_samples, -1, -1)
        lw2_e = lw2.unsqueeze(1).expand(-1, n_samples, -1)

        log_lik = _gaussian_log_prob(proposals_e, mu2_e, lv2_e) + lw2_e
        log_lik = torch.logsumexp(log_lik, dim=-1)  # (B, n)

        # systematic resampling with importance weights
        w = F.softmax(log_lik, dim=-1)                # (B, n)
        resample_idx = torch.multinomial(w, n_samples, replacement=True)  # (B, n)
        resample_idx = resample_idx.unsqueeze(-1).expand(-1, -1, 3)
        samples = proposals_r.gather(1, resample_idx)  # (B, n, 3)

        return samples
