"""
Energy‑Based Model (EBM) for 3‑D Bayesian Localization.

The model learns an unnormalised log‑density (energy function):

    E_θ(x, z, V)    — lower is more probable

Training uses **Contrastive Divergence**: push energy down on real data
and up on "negative" samples produced by short‑run Langevin MCMC.

Sampling uses **Langevin dynamics** with an optional persistent replay
buffer for faster convergence.

Key references:
    Du & Mordatch (2019), "Implicit Generation and Modeling with EBMs"
    Nijkamp et al. (2020), "Learning Non‑Convergent NSGs"
"""

import torch
import torch.nn as nn

from .base import BaseLocalizationModel, ConditioningNetwork, ResidualBlock


# ======================================================================
# Energy Network
# ======================================================================

class EnergyNetwork(nn.Module):
    """
    Maps (x, context) → scalar energy.

    Uses SiLU activations throughout for smooth gradients (important
    for Langevin dynamics).
    """

    def __init__(self, data_dim=3, context_dim=128, hidden_dim=256,
                 num_blocks=3):
        super().__init__()

        self.input_proj = nn.Linear(data_dim + context_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim) for _ in range(num_blocks)]
        )
        self.out = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, context):
        """
        Parameters
        ----------
        x       : (batch, 3)
        context : (batch, context_dim)

        Returns
        -------
        energy  : (batch, 1)
        """
        h = self.input_proj(torch.cat([x, context], dim=-1))
        for block in self.blocks:
            h = block(h)
        return self.out(h)


# ======================================================================
# Langevin MCMC Sampler
# ======================================================================

def langevin_sample(energy_fn, x_init, context, step_size=0.01,
                    n_steps=60, noise_scale=None, clamp_min=0.0,
                    clamp_max=1.0):
    """
    Run Langevin dynamics to sample from p(x) ∝ exp(−E(x)).

    Parameters
    ----------
    energy_fn   : callable(x, context) → (batch, 1)
    x_init      : (batch, 3) — starting points (noise or replay buffer)
    context     : (batch, context_dim)
    step_size   : float
    n_steps     : int
    noise_scale : float or None (defaults to sqrt(2 * step_size))
    clamp_min, clamp_max : boundary constraints

    Returns
    -------
    x_final : (batch, 3)  detached
    """
    if noise_scale is None:
        noise_scale = (2.0 * step_size) ** 0.5

    x = x_init.clone().detach().requires_grad_(True)

    for _ in range(n_steps):
        energy = energy_fn(x, context)              # (B, 1)
        grad = torch.autograd.grad(
            energy.sum(), x, create_graph=False
        )[0]                                         # (B, 3)

        noise = torch.randn_like(x) * noise_scale
        x = x - step_size * grad + noise
        x = x.detach().clamp(clamp_min, clamp_max).requires_grad_(True)

    return x.detach()


# ======================================================================
# Replay Buffer
# ======================================================================

class ReplayBuffer:
    """
    Simple FIFO replay buffer that stores Langevin samples for
    persistent‑chain training.
    """

    def __init__(self, max_size=10000, data_dim=3):
        self.max_size = max_size
        self.data_dim = data_dim
        self.buffer = []

    def push(self, samples):
        """Add a batch of samples (detached CPU tensors)."""
        samples = samples.detach().cpu()
        for s in samples:
            if len(self.buffer) >= self.max_size:
                self.buffer.pop(0)
            self.buffer.append(s)

    def sample(self, n, device):
        """
        Return *n* samples.  If the buffer has fewer entries, fill the
        rest with uniform random noise in [0, 1]^3.
        """
        if len(self.buffer) == 0:
            return torch.rand(n, self.data_dim, device=device)

        n_from_buffer = min(n, len(self.buffer))
        n_random = n - n_from_buffer

        import random
        idx = random.sample(range(len(self.buffer)), n_from_buffer)
        buf_samples = torch.stack([self.buffer[i] for i in idx]).to(device)

        if n_random > 0:
            rand_samples = torch.rand(n_random, self.data_dim, device=device)
            return torch.cat([buf_samples, rand_samples], dim=0)
        return buf_samples


# ======================================================================
# EBM Model
# ======================================================================

class EnergyBasedModel(BaseLocalizationModel):
    """
    Energy‑Based Model for estimating P(x | z, V).

    Hyperparameters (via config dict)
    ---------------------------------
    latent_dim      : int
    voxel_dim       : int
    context_dim     : int  (default 128)
    hidden_dim      : int  (default 256)
    num_blocks      : int  (default 3)
    langevin_steps  : int  (default 60)
    langevin_lr     : float (default 0.01)
    grad_penalty    : float (default 0.1) — coeff for gradient penalty
    buffer_size     : int  (default 10000)
    """

    def __init__(self, config):
        super().__init__()

        latent_dim = config["latent_dim"]
        voxel_dim = config["voxel_dim"]
        context_dim = config.get("context_dim", 128)
        hidden_dim = config.get("hidden_dim", 256)
        num_blocks = config.get("num_blocks", 3)

        self.langevin_steps = config.get("langevin_steps", 60)
        self.langevin_lr = config.get("langevin_lr", 0.01)
        self.grad_penalty_coeff = config.get("grad_penalty", 0.1)

        self.context_net = ConditioningNetwork(
            latent_dim, voxel_dim, context_dim=context_dim
        )
        self.energy_net = EnergyNetwork(
            data_dim=3,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
        )

        self.replay_buffer = ReplayBuffer(
            max_size=config.get("buffer_size", 10000), data_dim=3
        )

    def compute_loss(self, z, V, y):
        """
        Contrastive divergence loss:
            L = E[E(y_pos)] − E[E(y_neg)] + λ · grad_penalty

        Gradient penalty (on positive samples) stabilises training.
        """
        device = y.device
        batch = y.shape[0]
        context = self.context_net(z, V)

        # --- positive energy ---
        y_pos = y.clone().detach().requires_grad_(True)
        e_pos = self.energy_net(y_pos, context)          # (B, 1)

        # --- generate negative samples via Langevin ---
        x_init = self.replay_buffer.sample(batch, device)
        x_neg = langevin_sample(
            self.energy_net, x_init, context.detach(),
            step_size=self.langevin_lr,
            n_steps=self.langevin_steps,
        )
        self.replay_buffer.push(x_neg)

        e_neg = self.energy_net(x_neg, context)          # (B, 1)

        # --- contrastive divergence ---
        cd_loss = e_pos.mean() - e_neg.mean()

        # --- gradient penalty on positive samples ---
        grad = torch.autograd.grad(
            e_pos.sum(), y_pos, create_graph=True
        )[0]
        gp = grad.pow(2).sum(dim=-1).mean()

        return cd_loss + self.grad_penalty_coeff * gp

    @torch.no_grad()
    def sample(self, z, V, n_samples=100):
        device = z.device
        batch = z.shape[0]
        context = self.context_net(z, V)

        ctx = context.unsqueeze(1).expand(-1, n_samples, -1)
        ctx = ctx.reshape(batch * n_samples, -1)

        x_init = torch.rand(batch * n_samples, 3, device=device)

        # longer Langevin chain for better samples at test time
        # Temporarily enable grad for Langevin
        with torch.enable_grad():
            samples = langevin_sample(
                self.energy_net, x_init, ctx,
                step_size=self.langevin_lr,
                n_steps=self.langevin_steps * 2,
            )

        return samples.view(batch, n_samples, 3)
