"""
Direct Regression MLP baseline for 3‑D Bayesian Localization.

Outputs a diagonal Gaussian per sample so that at least basic
uncertainty is modelled (unlike a pure point‑estimate regressor).

    (z, V)  →  MLP  →  (μ_x, μ_y, μ_z, log_σ_x, log_σ_y, log_σ_z)

Training loss: negative log‑likelihood of the true coordinate under
the predicted Gaussian.
"""

import math
import torch
import torch.nn as nn

from .base import BaseLocalizationModel


class DirectRegression(BaseLocalizationModel):
    """
    MLP regressor that predicts a diagonal Gaussian over 3‑D coordinates.

    Hyperparameters (via config dict)
    ---------------------------------
    latent_dim  : int
    voxel_dim   : int
    hidden_dim  : int  (default 256)
    num_layers  : int  (default 4)
    """

    def __init__(self, config):
        super().__init__()

        latent_dim = config["latent_dim"]
        voxel_dim = config["voxel_dim"]
        hidden_dim = config.get("hidden_dim", 256)
        num_layers = config.get("num_layers", 4)

        layers = [nn.Linear(latent_dim + voxel_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers += [
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.SiLU(),
            ]
        self.backbone = nn.Sequential(*layers)

        # output: mean (3) + log_var (3)
        self.mean_head = nn.Linear(hidden_dim, 3)
        self.logvar_head = nn.Linear(hidden_dim, 3)

    def _predict(self, z, V):
        """
        Returns
        -------
        mean    : (batch, 3)   — sigmoid‑squashed to [0, 1]
        log_var : (batch, 3)
        """
        h = self.backbone(torch.cat([z, V], dim=-1))
        mean = torch.sigmoid(self.mean_head(h))       # enforce [0, 1] bounds
        log_var = self.logvar_head(h)
        return mean, log_var

    def compute_loss(self, z, V, y):
        """
        Negative Gaussian log‑likelihood at the true coordinate.
        """
        mean, log_var = self._predict(z, V)
        var = log_var.exp()
        nll = 0.5 * (
            3.0 * math.log(2.0 * math.pi)
            + log_var.sum(dim=-1)
            + ((y - mean).pow(2) / var).sum(dim=-1)
        )
        return nll.mean()

    @torch.no_grad()
    def sample(self, z, V, n_samples=100):
        mean, log_var = self._predict(z, V)           # (B, 3), (B, 3)
        std = (0.5 * log_var).exp()                   # (B, 3)

        # expand for n_samples
        mean = mean.unsqueeze(1).expand(-1, n_samples, -1)   # (B, n, 3)
        std = std.unsqueeze(1).expand(-1, n_samples, -1)

        samples = mean + std * torch.randn_like(std)
        return samples.clamp(0.0, 1.0)
