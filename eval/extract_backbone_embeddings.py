import os
"""Extract and save backbone embeddings to .npz files (no plotting).

Run this via sbatch, then use plot_embeddings_from_npz.py --embeddings_dir
to plot UMAP/t-SNE/PCA without needing model loading.

Usage:
    python3 extract_backbone_embeddings.py --output_dir /path/to/embeddings [--no_checkpoint]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

BENCH_ROOT = Path(__file__).resolve().parent.parent
ALPHA_ROOT = BENCH_ROOT.parent
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(ALPHA_ROOT))

# Import backbones at module level — lazy import inside @torch.no_grad() causes
# structseq.c:481 segfault on first import due to Python/C extension interaction.
from backbones.whisper_distill_backbone import WhisperDistillBackbone
from backbones.wav2vec2_backbone import Wav2Vec2Backbone
from backbones.wavlm_backbone import WavLMBackbone
from backbones.data2vec_backbone import Data2VecBackbone
from data.lazyloader_dataset import CompactDataset

RESULTS_BASE = Path(os.path.expandvars("${RESULTS_DIR}/benchmarks"))

DATA_5K  = ALPHA_ROOT / os.path.expandvars("${DATA_DIR}/atlas_data/scale_5k")
DATA_25K = ALPHA_ROOT / os.path.expandvars("${DATA_DIR}/atlas_data/scale_25k")

CONFIGS_PRETRAINED = {
    "5K": {
        "whisper_base":  {"backbone": "whisper_distill", "model_id": "openai/whisper-base",          "checkpoint": None, "data": DATA_5K},
        "whisper_small": {"backbone": "whisper_small",   "model_id": "openai/whisper-small",         "checkpoint": None, "data": DATA_5K},
        "wav2vec2":      {"backbone": "wav2vec2",        "model_id": "facebook/wav2vec2-base",       "checkpoint": None, "data": DATA_5K},
        "wavlm":         {"backbone": "wavlm",           "model_id": "microsoft/wavlm-base",         "checkpoint": None, "data": DATA_5K},
        "data2vec":      {"backbone": "data2vec",        "model_id": "facebook/data2vec-audio-base", "checkpoint": None, "data": DATA_5K},
    },
    "25K": {
        "whisper_base":  {"backbone": "whisper_distill", "model_id": "openai/whisper-base",          "checkpoint": None, "data": DATA_25K},
        "whisper_small": {"backbone": "whisper_small",   "model_id": "openai/whisper-small",         "checkpoint": None, "data": DATA_25K},
        "wav2vec2":      {"backbone": "wav2vec2",        "model_id": "facebook/wav2vec2-base",       "checkpoint": None, "data": DATA_25K},
        "wavlm":         {"backbone": "wavlm",           "model_id": "microsoft/wavlm-base",         "checkpoint": None, "data": DATA_25K},
        "data2vec":      {"backbone": "data2vec",        "model_id": "facebook/data2vec-audio-base", "checkpoint": None, "data": DATA_25K},
    },
}


def build_backbone(backbone_name, model_id):
    if backbone_name == "whisper_distill":
        cfg = {"pretrained_model": model_id, "distpred_lambda": 0.0,
               "xyz_loss_weight": 0.0, "dist_contrastive_weight": 0.0}
        return WhisperDistillBackbone(cfg)
    elif backbone_name == "whisper_small":
        cfg = {"pretrained_model": model_id, "distpred_lambda": 0.0,
               "xyz_loss_weight": 0.0, "dist_contrastive_weight": 0.0}
        return WhisperDistillBackbone(cfg)
    elif backbone_name == "wav2vec2":
        cfg = {"pretrained_model": model_id, "distpred_lambda": 0.0,
               "xyz_loss_weight": 0.0, "dist_contrastive_weight": 0.0}
        return Wav2Vec2Backbone(cfg)
    elif backbone_name == "wavlm":
        cfg = {"pretrained_model": model_id, "distpred_lambda": 0.0,
               "xyz_loss_weight": 0.0, "dist_contrastive_weight": 0.0}
        return WavLMBackbone(cfg)
    elif backbone_name == "data2vec":
        cfg = {"pretrained_model": model_id, "distpred_lambda": 0.0,
               "xyz_loss_weight": 0.0, "dist_contrastive_weight": 0.0}
        return Data2VecBackbone(cfg)
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")


@torch.no_grad()
def extract(cfg, split, batch_size, max_samples, device):
    backbone = build_backbone(cfg["backbone"], cfg["model_id"])
    print(f"  Using pretrained HF weights (no SSL checkpoint)")
    backbone = backbone.to(device).eval()

    dataset = CompactDataset(str(cfg["data"] / split), atlas_depth=9, include_labels=True)
    n = min(len(dataset), max_samples)
    indices = np.random.RandomState(42).choice(len(dataset), n, replace=False)

    all_embs, all_labels = [], []
    for start in range(0, n, batch_size):
        batch_idx = indices[start:start + batch_size]
        signals, labels = [], []
        for i in batch_idx:
            sample = dataset[i]
            signals.append(sample[0].float())
            labels.append(int(sample[1].item()))
        signals = torch.stack(signals).to(device)
        if backbone.needs_resampling:
            import torchaudio
            signals = torchaudio.functional.resample(signals, orig_freq=1250, new_freq=16000)
        embs = backbone.encode(signals).float()
        all_embs.append(embs.cpu().numpy())
        all_labels.extend(labels)
        print(f"    {min(start+batch_size, n)}/{n}", end="\r")

    print(f"\n  Done: {n} samples, dim={all_embs[0].shape[1]}")
    return np.concatenate(all_embs, axis=0), np.array(all_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test"],
                        help="Splits to extract (default: val test)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_samples_5k",  type=int, default=5000)
    parser.add_argument("--max_samples_25k", type=int, default=22004,
                        help="Full 25K val set by default")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    max_by_scale = {"5K": args.max_samples_5k, "25K": args.max_samples_25k}

    for split in args.splits:
        for scale, models in CONFIGS_PRETRAINED.items():
            print(f"\n=== Scale: {scale} | Split: {split} ===")
            for key, cfg in models.items():
                save_path = out / f"{scale.lower()}_{key}_{split}.npz"
                if save_path.exists():
                    print(f"  {key}: already exists, skipping")
                    continue
                print(f"\n  {key}:")
                embs, labels = extract(cfg, split, args.batch_size,
                                       max_by_scale[scale], device)
                np.savez_compressed(save_path, embeddings=embs, labels=labels)
                print(f"  Saved: {save_path}")

    print(f"\nDone. Embeddings at: {out}")


if __name__ == "__main__":
    main()
