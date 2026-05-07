"""Shared preprocessing utilities for all backbones."""

import torch
import torchaudio.functional as AF

INPUT_SR = 1250
MODEL_SR = 16000
ZSCORE_EPS = 1e-8


def resample_to_16k(x: torch.Tensor) -> torch.Tensor:
    """Resample from 1250 Hz to 16000 Hz on GPU."""
    return AF.resample(x, orig_freq=INPUT_SR, new_freq=MODEL_SR)


def zscore_per_sample(x: torch.Tensor, eps: float = ZSCORE_EPS) -> torch.Tensor:
    """Z-score each sample independently over time dimension.
    x: [B, T] → mean≈0, std≈1 per sample.
    """
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False)
    return (x - mean) / std.clamp_min(eps)


def preprocess_batch(
    x: torch.Tensor, needs_resampling: bool
) -> torch.Tensor:
    """Preprocess a batch based on backbone requirements.

    Args:
        x: [B, T] raw waveform at 1250 Hz
        needs_resampling: True for wav2vec2/WavLM (→16kHz), False for PatchTST/MOMENT/TTM

    Returns:
        [B, T'] preprocessed waveform
    """
    if needs_resampling:
        x = resample_to_16k(x)
    # z-scoring disabled: wav2vec2/data2vec/WavLM have built-in feature normalization
    # double z-scoring hurts SSL loss convergence (see raytune branch commit 0b908de)
    return x
