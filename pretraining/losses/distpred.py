"""Pairwise distance prediction loss.

Concatenates the embeddings of B random pairs and regresses the log-scaled
Euclidean distance between their CCF coordinates with an MLP head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_dist_pred_head(hidden_dim: int) -> nn.Sequential:
    """Default MLP head used by every backbone for the distpred loss."""
    return nn.Sequential(
        nn.Linear(2 * hidden_dim, 256),
        nn.GELU(),
        nn.Linear(256, 64),
        nn.GELU(),
        nn.Linear(64, 1),
    )


def pairwise_dist_pred_loss(
    chunk_embeds: torch.Tensor,
    coords: torch.Tensor,
    head: nn.Module,
) -> torch.Tensor:
    """Pairwise distance prediction loss.

    Args:
        chunk_embeds: [B, D] mean-pooled embeddings.
        coords:       [B, 3] coordinates (in um).
        head:         MLP returning a scalar per pair.

    Returns:
        MSE loss between predicted log(1+dist) and target log(1+dist).
    """
    B = chunk_embeds.shape[0]
    if B < 2:
        return (chunk_embeds * 0.0).sum()

    idx_i = torch.randint(0, B, (B,), device=chunk_embeds.device)
    idx_j = torch.randint(0, B - 1, (B,), device=chunk_embeds.device)
    idx_j = idx_j + (idx_j >= idx_i).long()

    z_i = chunk_embeds[idx_i]
    z_j = chunk_embeds[idx_j]
    pair_embeds = torch.cat([z_i, z_j], dim=-1)

    pred_dist = head(pair_embeds).squeeze(-1)

    with torch.no_grad():
        coord_diff = coords[idx_i] - coords[idx_j]
        euclidean_dist = torch.sqrt((coord_diff ** 2).sum(dim=-1) + 1e-8)
        target_dist = torch.log1p(euclidean_dist)

    return F.mse_loss(pred_dist, target_dist)
