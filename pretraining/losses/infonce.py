"""InfoNCE contrastive losses used for SSL pre-training.

Two flavors are exposed:

1. ``hf_wav2vec2_contrastive_loss`` -- a thin re-export pointing at the
   HuggingFace ``Wav2Vec2ForPreTraining`` forward pass. The actual InfoNCE +
   diversity computation lives inside the HF module and is invoked when the
   backbone calls ``self.model(...)``. We keep the function here so that the
   loss has a named home in ``pretraining/losses`` even though we do not
   re-implement it.

2. ``bypass_contrastive_loss`` -- the BENDR / DirectCLR-style two-pass
   stop-grad InfoNCE used when ``bypass_quantizer=True``. Pass 1 (no_grad)
   computes targets from the unmasked encoder; pass 2 computes queries from
   the masked encoder; cross-entropy over the full B*T negative pool.
"""

from typing import Callable, Tuple

import torch
import torch.nn.functional as F


def hf_wav2vec2_contrastive_loss(*args, **kwargs):
    """Placeholder pointer to HuggingFace's Wav2Vec2ForPreTraining loss.

    The InfoNCE + diversity loss is computed inside
    ``transformers.Wav2Vec2ForPreTraining.forward`` and returned via
    ``outputs.loss``. The wav2vec2 backbone calls that forward directly; this
    function exists only so the loss has a named module entry.
    """
    raise NotImplementedError(
        "hf_wav2vec2_contrastive_loss is computed inside "
        "transformers.Wav2Vec2ForPreTraining.forward; call the HF model "
        "directly and read outputs.loss."
    )


def bypass_contrastive_loss(
    input_values: torch.Tensor,
    mask_time_indices: torch.Tensor,
    encoder_forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    project_hid: Callable[[torch.Tensor], torch.Tensor],
    temperature: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two-pass stop-grad InfoNCE (BENDR / DirectCLR style).

    Args:
        input_values: [B, T] raw waveform.
        mask_time_indices: [B, T_feat] bool mask.
        encoder_forward: callable (input_values, mask) -> [B, T_feat, D] hidden.
        project_hid: linear projection to embed dim.
        temperature: contrastive softmax temperature.

    Returns:
        (loss, query_hidden) where query_hidden [B, T_feat, D] is exposed for
        downstream auxiliary losses (e.g. VICReg).
    """
    B = input_values.shape[0]
    device = input_values.device

    # Pass 1: targets (no grad, no mask)
    with torch.no_grad():
        target_hidden = encoder_forward(input_values, None)
        target_proj = project_hid(target_hidden)
        target_proj = F.normalize(target_proj, dim=-1)

    # Pass 2: queries (grad, masked)
    query_hidden = encoder_forward(input_values, mask_time_indices)
    query_proj = project_hid(query_hidden)
    query_proj = F.normalize(query_proj, dim=-1)

    mask = mask_time_indices.bool()
    q = query_proj[mask]
    if q.shape[0] == 0:
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return zero, query_hidden

    t_all = target_proj.reshape(-1, target_proj.shape[-1])
    pos_idx = mask.reshape(-1).nonzero(as_tuple=True)[0]

    logits = q @ t_all.T / temperature
    loss = F.cross_entropy(logits, pos_idx)
    return loss, query_hidden
