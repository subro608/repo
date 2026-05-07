"""VICReg variance + covariance regularization (Bardes et al. 2021).

Used as an anti-collapse auxiliary loss across multiple backbones.
"""

from typing import Tuple

import torch
import torch.nn.functional as F


def vicreg_loss(z: torch.Tensor, gamma: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """VICReg variance + covariance regularization.

    Args:
        z: [B, D] embeddings (NOT L2-normalized).
        gamma: target std per dimension.

    Returns:
        (var_loss, cov_loss) -- both scalar tensors on the same device as z.
    """
    N, D = z.shape
    if N < 2:
        zero = torch.tensor(0.0, device=z.device)
        return zero, zero
    z = z - z.mean(dim=0)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = F.relu(gamma - std).mean()
    cov = (z.T @ z) / (N - 1)
    diag_mask = torch.eye(D, device=z.device, dtype=torch.bool)
    cov_loss = cov.masked_fill(diag_mask, 0.0).pow(2).sum() / D
    return var_loss, cov_loss
