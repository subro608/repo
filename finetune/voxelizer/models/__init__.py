"""
Model registry for the 3‑D Bayesian Localization pipeline.

Import this package to get MODEL_DICT — a mapping from short string
names to model classes.  All models share the interface defined in
``base.BaseLocalizationModel``.
"""

from .nsf import ConditionalNSF
from .diffusion import ConditionalDiffusion
from .hybrid_bayesian import HybridBayesian
from .ebm import EnergyBasedModel
from .regression import DirectRegression

MODEL_DICT = {
    "nsf": ConditionalNSF,
    "diffusion": ConditionalDiffusion,
    "hybrid": HybridBayesian,
    "ebm": EnergyBasedModel,
    "regression": DirectRegression,
}

__all__ = [
    "MODEL_DICT",
    "ConditionalNSF",
    "ConditionalDiffusion",
    "HybridBayesian",
    "EnergyBasedModel",
    "DirectRegression",
]
