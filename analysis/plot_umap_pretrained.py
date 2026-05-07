"""UMAP of frozen pretrained encoder embeddings (no SSL training).

Compares whisper-base, whisper-small, and wav2vec2-base on 5K and 25K val sets.
Layout: 2 rows (5K, 25K) × 3 cols (whisper-base, whisper-small, wav2vec2) = 6 panels.

Usage:
    singularity exec --nv --writable-tmpfs $CONTAINER bash -c \
        "pip install umap-learn -q && python3 plot_umap_pretrained.py \
         --data_5k /path/to/compact_atlas_5k \
         --data_25k /path/to/compact_atlas_25k \
         --output_dir /path/to/output"
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchaudio.functional import resample as ta_resample

BENCH_ROOT = Path(__file__).resolve().parent.parent
ALPHA_ROOT = BENCH_ROOT.parent
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(ALPHA_ROOT))

from blind_localization.data.lazyloader_dataset import CompactDataset
from backbones.whisper_distill_backbone import WhisperDistillBackbone
from backbones.wav2vec2_backbone import Wav2Vec2Backbone


# ── Atlas colors ──────────────────────────────────────────────────────────────

def load_atlas_colors():
    import json
    st_path = ALPHA_ROOT / "data" / "allen_ccf" / "structure_tree.json"
    with open(st_path) as f:
        st = json.load(f)
    acr_to_color = {}
    for s in st:
        h = s.get("color_hex_triplet", "aaaaaa")
        try:
            r, g, b = int(h[0:2],16)/255, int(h[2:4],16)/255, int(h[4:6],16)/255
            acr_to_color[s["acronym"]] = (r, g, b)
        except Exception:
            acr_to_color[s["acronym"]] = (0.6, 0.6, 0.6)
    return acr_to_color


def load_label_map(data_dir, depth=9):
    meta_path = Path(data_dir).parent / "metadata.pkl"
    if not meta_path.exists():
        meta_path = Path(data_dir) / "metadata.pkl"
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    label_map = meta["effective_label_maps_by_depth"][depth]
    id_to_name = meta["effective_id_to_name_by_depth"][depth]
    return label_map, id_to_name


# ── Extract embeddings ────────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(backbone, dataset, batch_size=64, device="cuda", max_samples=5000):
    """Mean-pool encoder output over time → [N, D]."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    all_emb, all_labels = [], []
    n = 0
    backbone.eval()
    for batch in loader:
        if n >= max_samples:
            break
        signals = batch[0].to(device, non_blocking=True)  # [B, T] @ 1250 Hz
        labels  = batch[1]                                  # [B]

        # Resample 1250 Hz → 16000 Hz before encode
        signals = ta_resample(signals, 1250, 16000)
        emb = backbone.encode(signals)                      # [B, D]
        all_emb.append(emb.cpu().float())
        all_labels.append(labels)
        n += len(signals)
        if n % 1000 < batch_size:
            print(f"    {n} samples processed...")

    emb = torch.cat(all_emb, dim=0)[:max_samples]
    lbl = torch.cat(all_labels, dim=0)[:max_samples]
    return emb.numpy(), lbl.numpy()


# ── Build backbone (frozen pretrained) ───────────────────────────────────────

def build_frozen_backbone(model_name, device):
    """Load pretrained backbone with no SSL training — frozen weights."""
    if model_name == "whisper-base":
        config = {
            "backbone": "whisper_distill",
            "pretrained_model": "openai/whisper-base",
            "hidden_size": 512,
            "num_hidden_layers": 6,
            "num_attention_heads": 8,
            "intermediate_size": 2048,
            "hidden_dropout": 0.0,
            "attention_dropout": 0.0,
        }
        backbone = WhisperDistillBackbone(config)
    elif model_name == "whisper-small":
        config = {
            "backbone": "whisper_distill",
            "pretrained_model": "openai/whisper-small",
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "hidden_dropout": 0.0,
            "attention_dropout": 0.0,
        }
        backbone = WhisperDistillBackbone(config)
    elif model_name == "wav2vec2":
        config = {
            "backbone": "wav2vec2",
            "pretrained_model": "facebook/wav2vec2-base",
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "hidden_dropout": 0.0,
            "attention_dropout": 0.0,
        }
        backbone = Wav2Vec2Backbone(config)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Freeze all weights
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()
    return backbone.to(device)


# ── UMAP fit + plot ───────────────────────────────────────────────────────────

def fit_and_plot_umap(ax, embeddings, labels, id_to_name, acr_to_color,
                      title, n_neighbors=15, min_dist=0.1):
    from umap import UMAP
    print(f"  Fitting UMAP on {embeddings.shape}...")
    reducer = UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=min_dist,
                   random_state=42, verbose=False)
    emb2d = reducer.fit_transform(embeddings)

    # Colors per sample
    unique_ids = np.unique(labels)
    colors = []
    for lbl in labels:
        name = id_to_name.get(int(lbl), "?")
        c = acr_to_color.get(name, (0.6, 0.6, 0.6))
        colors.append(c)
    colors = np.array(colors)

    ax.scatter(emb2d[:, 0], emb2d[:, 1], c=colors, s=2, alpha=0.5, linewidths=0)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f"n={len(labels)}", fontsize=9)
    print(f"  Done.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_5k",  required=True, help="compact_atlas_5k root")
    parser.add_argument("--data_25k", required=True, help="compact_atlas_25k root")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", default="val", choices=["val","test","train"])
    parser.add_argument("--max_samples", type=int, default=5000,
                        help="Max samples per panel (subsampled if larger)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_neighbors", type=int, default=15)
    parser.add_argument("--min_dist", type=float, default=0.1)
    parser.add_argument("--dpi", type=int, default=130)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    acr_to_color = load_atlas_colors()

    MODELS = ["whisper-base", "whisper-small", "wav2vec2"]
    SCALES = [("5K",  args.data_5k),
              ("25K", args.data_25k)]

    fig, axes = plt.subplots(len(SCALES), len(MODELS),
                              figsize=(6 * len(MODELS), 6 * len(SCALES)))
    fig.patch.set_facecolor("white")

    for row, (scale_name, data_root) in enumerate(SCALES):
        split_dir = os.path.join(data_root, args.split)
        label_map, id_to_name = load_label_map(split_dir)
        print(f"\n=== {scale_name} / {args.split}  ({len(label_map)} classes) ===")

        dataset = CompactDataset(split_dir, include_labels=True, gpu_resample=True, atlas_depth=9)
        print(f"  Dataset size: {len(dataset)}")

        for col, model_name in enumerate(MODELS):
            ax = axes[row, col]
            print(f"\n[{scale_name}] {model_name}")

            backbone = build_frozen_backbone(model_name, device)
            print(f"  Built backbone: {model_name}")

            embeddings, labels = extract_embeddings(
                backbone, dataset,
                batch_size=args.batch_size,
                device=device,
                max_samples=args.max_samples,
            )
            print(f"  Embeddings: {embeddings.shape}")

            # Subsample for UMAP if needed
            if len(embeddings) > args.max_samples:
                idx = np.random.RandomState(42).choice(len(embeddings), args.max_samples, replace=False)
                embeddings = embeddings[idx]
                labels = labels[idx]

            title = f"{model_name}\n{scale_name} ({args.split})\nfrozen pretrained"
            fit_and_plot_umap(ax, embeddings, labels, id_to_name, acr_to_color,
                              title, args.n_neighbors, args.min_dist)

            # Free GPU memory
            del backbone
            torch.cuda.empty_cache()

    fig.suptitle("UMAP of Frozen Pretrained Encoders — No SSL Training\n"
                 "(colored by Allen atlas depth-9 brain region)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    out = os.path.join(args.output_dir, "umap_pretrained_comparison.png")
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved: {out}")
    print("Done.")


if __name__ == "__main__":
    main()
