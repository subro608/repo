"""
Base class and shared utilities for all localization models.

All models in this project estimate the continuous 3D distribution
    P(x, y, z | z_latent, V)
given a latent vector z and a voxel probability distribution V.
"""

import math
import torch
import torch.nn as nn


class BaseLocalizationModel(nn.Module):
    """
    Abstract base class for 3D Bayesian localization models.

    Every subclass MUST implement:
        compute_loss(z, V, y)  -> scalar loss tensor
        sample(z, V, n_samples) -> (batch, n_samples, 3)

    Convention:
        z : (batch, latent_dim)   — dense global‐prior vector
        V : (batch, voxel_dim)    — flattened voxel probability distribution
        y : (batch, 3)            — ground‐truth continuous 3‑D coordinate
    """

    def compute_loss(self, z, V, y):
        """Return a scalar loss for one batch (used by pipeline for training)."""
        raise NotImplementedError

    def sample(self, z, V, n_samples=100):
        """
        Draw *n_samples* 3‑D coordinate samples per batch element.

        Returns
        -------
        samples : (batch, n_samples, 3)
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Forward is defined so Ray Tune's default wrapper can call model(z, V).
    # In the pipeline we use compute_loss directly, but some utilities
    # expect a standard forward().
    # ------------------------------------------------------------------
    def forward(self, z, V):
        """Default forward returns the mean of sampled coordinates."""
        return self.sample(z, V, n_samples=1).squeeze(1)


# ======================================================================
# Shared building blocks
# ======================================================================

class ConditioningNetwork(nn.Module):
    """
    Encodes the conditioning inputs (latent vector z and voxel probs V)
    into a single dense context vector.  Used by every model that needs
    to condition on the inputs.
    """

    def __init__(self, latent_dim, voxel_dim, context_dim=128, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + voxel_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, context_dim),
        )

    def forward(self, z, V):
        return self.net(torch.cat([z, V], dim=-1))


class ResidualBlock(nn.Module):
    """Pre‑activation residual block with SiLU."""

    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


def sinusoidal_embedding(timesteps, dim):
    """
    Sinusoidal positional embedding for scalar timesteps.

    Parameters
    ----------
    timesteps : (batch,)  int or float tensor
    dim       : int — embedding dimensionality

    Returns
    -------
    (batch, dim)
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
