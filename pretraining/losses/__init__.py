"""Loss functions used in SSL pre-training and XYZ fine-tuning.

Module map
----------
- ``infonce``           InfoNCE contrastive losses (HF wav2vec2 + bypass two-pass).
- ``dist_contrastive``  Soft distance-weighted contrastive loss (distc).
- ``probe_dist``        Probe-frame distance contrastive loss (re-export of distc).
- ``distpred``          Pairwise distance prediction loss + MLP head builder.
- ``quantizer_v3``      Quantizer-v3 hyper-parameter overlay (HF loss configured).
- ``xyz_regression``    XYZ MSE / Gaussian NLL loss + small head module.
- ``vicreg``            VICReg variance + covariance anti-collapse regularizer.

Notes on what is NOT extracted
------------------------------
Several SSL losses are tightly entangled with their host backbone's forward
pass and cannot be hoisted into a standalone module without changing
behavior:

- The wav2vec2 contrastive + diversity loss is computed inside
  ``transformers.Wav2Vec2ForPreTraining.forward`` and returned as
  ``outputs.loss``. ``infonce.hf_wav2vec2_contrastive_loss`` documents this
  dependency but does not re-implement it.
- The whisper distillation (``distc``) loss is the L2 regression between the
  EMA teacher's averaged top-K hidden states and the student's masked
  predictions; the EMA update + masking + averaging are interleaved with the
  encoder forward pass in ``WhisperDistillBackbone.ssl_forward``. We leave
  the implementation inline there.

For both, the standalone losses below (distc, probe_dist, distpred, vicreg,
xyz) are imported and used directly by every backbone -- no behavior change.
"""

from .dist_contrastive import dist_contrastive_loss
from .distpred import make_dist_pred_head, pairwise_dist_pred_loss
from .infonce import bypass_contrastive_loss, hf_wav2vec2_contrastive_loss
from .probe_dist import probe_dist_loss
from .quantizer_v3 import QUANTIZER_V3_DEFAULTS, apply_quantizer_v3_defaults
from .vicreg import vicreg_loss
from .xyz_regression import XYZHead, xyz_gaussian_nll_loss, xyz_mse_loss

__all__ = [
    "dist_contrastive_loss",
    "make_dist_pred_head",
    "pairwise_dist_pred_loss",
    "bypass_contrastive_loss",
    "hf_wav2vec2_contrastive_loss",
    "probe_dist_loss",
    "QUANTIZER_V3_DEFAULTS",
    "apply_quantizer_v3_defaults",
    "vicreg_loss",
    "XYZHead",
    "xyz_gaussian_nll_loss",
    "xyz_mse_loss",
]
