"""Soft distance-weighted contrastive loss (distc).

Pairwise embedding similarities are pushed toward Gaussian-kernel soft targets
computed from CCF (or probe-frame) coordinate distances, so that spatially
close electrodes acquire similar embeddings.

Optionally extends the negative pool with a MoCo-style memory queue.
"""

from typing import Optional

import torch
import torch.nn.functional as F


def dist_contrastive_loss(
    chunk_embeds: torch.Tensor,
    coords: torch.Tensor,
    dist_temperature: float,
    dist_sigma: float,
    queue_z: Optional[torch.Tensor] = None,
    queue_c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Soft distance-weighted contrastive loss on embeddings.

    Args:
        chunk_embeds: [B, D] embedding (will be L2-normalized internally).
        coords:       [B, C] coordinates (3 for CCF, 2 for probe shank).
        dist_temperature: temperature applied to logits before softmax.
        dist_sigma:   Gaussian-kernel bandwidth (in coord units, e.g. um).
        queue_z, queue_c: optional [Q, D] / [Q, C] memory bank entries.

    Returns:
        Scalar contrastive loss tensor.
    """
    z = F.normalize(chunk_embeds, dim=-1)
    B = z.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=z.device)

    if queue_z is not None and queue_c is not None and queue_z.shape[0] > 0:
        all_z = torch.cat([z, queue_z.to(z.dtype)], dim=0)
        all_c = torch.cat([coords.float(), queue_c.to(z.dtype)], dim=0)
    else:
        all_z = z
        all_c = coords.float()

    K = all_z.shape[0]

    sim_matrix = z @ all_z.T / dist_temperature
    diag_mask = torch.zeros(B, K, device=z.device, dtype=torch.bool)
    diag_mask[:, :B] = torch.eye(B, device=z.device, dtype=torch.bool)
    sim_matrix = sim_matrix.masked_fill(diag_mask, float("-inf"))
    log_probs = F.log_softmax(sim_matrix, dim=-1)

    with torch.no_grad():
        diff = coords.float().unsqueeze(1) - all_c.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=-1)
        soft_target = torch.exp(-dist_sq / (2.0 * dist_sigma ** 2))
        soft_target.masked_fill_(diag_mask, 0.0)
        row_sums = soft_target.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        soft_target = soft_target / row_sums

    log_probs = log_probs.masked_fill(diag_mask, 0.0)
    return -(soft_target * log_probs).sum(dim=-1).mean()
