"""Quantizer-v3 wav2vec2 SSL loss (InfoNCE + diversity).

The "quantizer v3" recipe refers to a *configuration* of the standard
HuggingFace ``Wav2Vec2ForPreTraining`` contrastive + diversity loss, not a new
loss function. The differentiating ingredients are:

  - ``num_codevectors_per_group = 64``  (vs default 320)
  - ``num_codevector_groups   = 2``
  - ``diversity_loss_weight   = 1.0``  (vs default 0.1)
  - ``normalize_context = True``       (L2-normalize ``project_hid`` output)
  - optional Gumbel-logit clamp on ``quantizer.weight_proj``

These knobs are applied via the YAML config (e.g.
``configs/wav2vec2_quantizer_best_v3.yaml``); the loss tensor is still
``outputs.loss`` from the HF model. This module exposes a documentation
helper plus a thin wrapper that builds a quantizer-v3-flavored
``Wav2Vec2Config`` for users who want it programmatically.
"""

from typing import Any, Dict


QUANTIZER_V3_DEFAULTS: Dict[str, Any] = {
    "num_codevectors_per_group": 64,
    "num_codevector_groups": 2,
    "diversity_loss_weight": 1.0,
    "normalize_context": True,
    # Optional, off by default; set >0 (e.g. 10.0) to clamp gumbel logits.
    "gumbel_logit_clamp": 0.0,
}


def apply_quantizer_v3_defaults(config: Dict[str, Any]) -> Dict[str, Any]:
    """Overlay quantizer-v3 hyper-parameters onto an existing config dict.

    Existing keys are preserved; only missing keys are filled in.
    """
    merged = dict(config)
    for k, v in QUANTIZER_V3_DEFAULTS.items():
        merged.setdefault(k, v)
    return merged
