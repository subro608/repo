#!/usr/bin/env python3
"""
Forward-pass frozen HuggingFace pretrained models (whisper-base, wav2vec2-base)
on the 5K val set and save embeddings as embeddings_ep0000.npz.

Uses the actual backbone classes so preprocessing exactly matches SSL training:
  - WhisperBackbone:  raw 1250Hz → 16kHz resample → log-mel → encoder → mean-pool → 512d
  - Wav2Vec2Backbone: raw 1250Hz → 16kHz resample → encoder → mean-pool → 768d

Output:
  RESULTS_BASE/whisper_pretrained_hf/embeddings/embeddings_ep0000.npz  (512-d)
  RESULTS_BASE/wav2vec2_pretrained_hf/embeddings/embeddings_ep0000.npz (768-d)

Usage:
    singularity exec --nv $SIF python3 extract_pretrained_embeddings.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "Lfp2vec_benchmarks"))

# Backbones must be imported BEFORE lazyloader_dataset — the dataset's numpy shim
# modifies sys.modules and conflicts with transformers imports that follow it.
from backbones.whisper_backbone import WhisperBackbone
from backbones.wav2vec2_backbone import Wav2Vec2Backbone
from blind_localization.data.lazyloader_dataset import CompactDataset

RESULTS_BASE = Path("${RESULTS_DIR}/benchmarks")
DATA_DIR     = REPO / "blind_localization/data/atlas_data/compact_atlas_5k"
BATCH_SIZE   = 32
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")


def preprocess_batch(waveforms, needs_resampling):
    if needs_resampling:
        waveforms = torchaudio.functional.resample(waveforms, 1250, 16000)
    return waveforms


@torch.no_grad()
def extract(backbone, out_dir):
    out_dir  = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "embeddings_ep0000.npz"
    if out_path.exists():
        print(f"  Already exists: {out_path} — skipping")
        return

    ds     = CompactDataset(compact_dir=str(DATA_DIR / "val"), include_labels=True,
                            atlas_depth=9)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    backbone.eval()
    all_emb, all_labels = [], []
    for i, batch in enumerate(loader):
        waveforms    = batch[0].float().to(DEVICE)
        batch_labels = batch[1]   # (signal, label_id, coords)
        waveforms    = preprocess_batch(waveforms, backbone.needs_resampling)
        emb          = backbone.encode(waveforms)       # (B, D)
        all_emb.append(emb.cpu().numpy())
        if torch.is_tensor(batch_labels):
            all_labels.append(batch_labels.cpu().numpy())
        else:
            all_labels.append(np.array(batch_labels))
        if i % 10 == 0:
            print(f"    batch {i}/{len(loader)}")

    all_emb    = np.concatenate(all_emb,    axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    np.savez_compressed(out_path, embeddings=all_emb, labels=all_labels)
    print(f"  Saved: {out_path}  shape={all_emb.shape}")


# ── Whisper-base ──────────────────────────────────────────────────────────────

print("\n=== Whisper-base (frozen HF pretrained) ===")
whisper_backbone = WhisperBackbone({
    "pretrained_model": "openai/whisper-base",
    "rand_init": False,
    "hidden_size": 512,
    "num_hidden_layers": 6,
    "num_attention_heads": 8,
    "intermediate_size": 2048,
    "predictor_hidden": 256,
    "mask_time_prob": 0.3,
    "mask_time_length": 10,
}).to(DEVICE)

extract(whisper_backbone,
        RESULTS_BASE / "whisper_pretrained_hf/embeddings")

# ── Wav2Vec2-base ─────────────────────────────────────────────────────────────

print("\n=== Wav2Vec2-base (frozen HF pretrained) ===")
w2v2_backbone = Wav2Vec2Backbone({
    "pretrained_model": "facebook/wav2vec2-base",
    "rand_init": False,
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "intermediate_size": 3072,
    "mask_time_prob": 0.3,
    "mask_time_length": 10,
    "num_negatives": 100,
    "hidden_dropout": 0.0,
    "attention_dropout": 0.0,
    "final_dropout": 0.0,
}).to(DEVICE)

extract(w2v2_backbone,
        RESULTS_BASE / "wav2vec2_pretrained_hf/embeddings")

print("\nDone.")
