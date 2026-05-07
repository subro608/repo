"""XYZ coordinate regression losses used by the SSL auxiliary head and by
ft_gauss fine-tuning.

Two flavors:

  - ``xyz_mse_loss``           -- vanilla MSE on z-scored coordinates.
  - ``xyz_gaussian_nll_loss``  -- Gaussian negative log-likelihood with
                                  predicted per-axis log-variance (the
                                  Gaussian head used in ``ft_gauss``).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def xyz_mse_loss(
    pred_xyz: torch.Tensor,
    target_xyz: torch.Tensor,
) -> torch.Tensor:
    """Mean-squared-error loss for the XYZ auxiliary head."""
    return F.mse_loss(pred_xyz, target_xyz)


def xyz_gaussian_nll_loss(
    pred_mean: torch.Tensor,
    pred_log_var: torch.Tensor,
    target_xyz: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Diagonal Gaussian NLL with predicted log-variance (per axis).

    L = 0.5 * [ log(var) + (mu - y)^2 / var ] (averaged across batch and axes)
    """
    var = pred_log_var.exp().clamp(min=eps)
    sq = (pred_mean - target_xyz) ** 2
    return 0.5 * (pred_log_var + sq / var).mean()


class XYZHead(nn.Module):
    """Small MLP producing XYZ mean (and optional log-variance)."""

    def __init__(self, hidden_dim: int, predict_var: bool = False):
        super().__init__()
        out_dim = 6 if predict_var else 3
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, out_dim),
        )
        self.predict_var = predict_var

    def forward(self, x: torch.Tensor):
        out = self.net(x)
        if not self.predict_var:
            return out
        mu, log_var = out[..., :3], out[..., 3:]
        return mu, log_var
