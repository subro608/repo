"""Backbone registry for Lfp2vec multi-backbone benchmark."""

from backbones.base import BackboneBase
from backbones.wav2vec2_backbone import Wav2Vec2Backbone
from backbones.wavlm_backbone import WavLMBackbone
from backbones.patchtst_backbone import PatchTSTBackbone
from backbones.moment_backbone import MOMENTBackbone
from backbones.ttm_backbone import TTMBackbone
from backbones.data2vec_backbone import Data2VecBackbone
from backbones.data2vec_native_backbone import Data2VecNativeBackbone
from backbones.wavlm_native_backbone import WavLMNativeBackbone
from backbones.whisper_backbone import WhisperBackbone
from backbones.whisper_distill_backbone import WhisperDistillBackbone
from backbones.whisper_distpred_backbone import WhisperDistPredBackbone

BACKBONE_REGISTRY = {
    "wav2vec2": Wav2Vec2Backbone,
    "wavlm": WavLMBackbone,
    "wavlm_native": WavLMNativeBackbone,
    "data2vec": Data2VecBackbone,
    "data2vec_native": Data2VecNativeBackbone,
    "patchtst": PatchTSTBackbone,
    "moment": MOMENTBackbone,
    "ttm": TTMBackbone,
    "whisper": WhisperBackbone,
    "whisper_distill": WhisperDistillBackbone,
    "whisper_distpred": WhisperDistPredBackbone,
}


def get_backbone(name: str, config: dict) -> BackboneBase:
    """Instantiate a backbone by name.

    Args:
        name: One of 'wav2vec2', 'wavlm', 'patchtst', 'moment', 'ttm', 'whisper'
        config: Dict of backbone-specific hyperparameters

    Returns:
        BackboneBase instance
    """
    if name not in BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown backbone '{name}'. Available: {list(BACKBONE_REGISTRY.keys())}"
        )
    return BACKBONE_REGISTRY[name](config)
