"""Extract w2v2 embeddings from collaborator's monkey data, plot PCA/UMAP by probe.

Loads a trained w2v2 probe_dist_v2 matched checkpoint, passes monkey LFP
through it, and visualizes whether the 4 probes (imec0-3) cluster.

Usage:
    python3 monkey_embed_probe.py \
        --checkpoint /path/to/ssl_wav2vec2_best.pt \
        --monkey-dir ${MONKEY_DIR} \
        --output-dir ${RESULTS_DIR}/Neurips_2026/monkey_embeddings \
        --samples-per-probe 500
"""

import argparse
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio

SCRIPT_DIR = Path(__file__).resolve().parent
ALPHA_ROOT = SCRIPT_DIR.parent
BENCH_ROOT = ALPHA_ROOT / "."
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(ALPHA_ROOT))

from backbones.wav2vec2_backbone import Wav2Vec2Backbone  # noqa: E402


def load_backbone(checkpoint_path, device):
    if checkpoint_path == "pretrained":
        # Load raw HuggingFace wav2vec2-base without any SSL training
        config = {
            "backbone": "wav2vec2",
            "pretrained_model": "facebook/wav2vec2-base",
            "rand_init": False,
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
        }
        backbone = Wav2Vec2Backbone(config)
        backbone.to(device)
        backbone.eval()
        print("Loaded pretrained wav2vec2-base (no SSL training)")
        return backbone

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    backbone = Wav2Vec2Backbone(config)
    state = ckpt["backbone_state_dict"]
    backbone.load_state_dict(state, strict=False)
    backbone.to(device)
    backbone.eval()
    epoch = ckpt.get("epoch", "?")
    print(f"Loaded backbone from epoch {epoch}")
    return backbone


@torch.no_grad()
def extract_embeddings(backbone, signals, device, batch_size=64):
    """Extract mean-pooled embeddings from raw signals.

    signals: list of np.ndarray (7500,) at 2500 Hz
    Returns: np.ndarray (N, hidden_dim)
    """
    all_embeds = []
    for i in range(0, len(signals), batch_size):
        batch = signals[i:i + batch_size]
        waveforms = torch.tensor(np.stack(batch), dtype=torch.float32, device=device)
        # Resample 2500 Hz -> 16000 Hz (monkey is 2500, not 1250 like Allen)
        waveforms = torchaudio.functional.resample(waveforms, 2500, 16000)
        embeds = backbone.encode(waveforms)  # [B, 768]
        all_embeds.append(embeds.cpu().numpy())
        if (i // batch_size) % 10 == 0:
            print(f"  batch {i // batch_size}/{len(signals) // batch_size}", flush=True)
    return np.concatenate(all_embeds, axis=0)


def load_and_subsample(filepath, n_samples, seed=42):
    """Load a probe pickle and randomly subsample."""
    print(f"Loading {filepath}...")
    t0 = time.time()
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    print(f"  Loaded {len(data)} samples in {time.time() - t0:.1f}s")

    rng = random.Random(seed)
    indices = rng.sample(range(len(data)), min(n_samples, len(data)))
    signals = [data[i][0].astype(np.float32) for i in indices]
    sample_ids = [str(data[i][1]) for i in indices]
    del data
    return signals, sample_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help='Path to SSL checkpoint, or "pretrained" for raw HF model')
    parser.add_argument("--monkey-dir", default=os.path.expandvars("${MONKEY_DIR}"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default=None, help="Label for plots (auto-derived if omitted)")
    parser.add_argument("--samples-per-probe", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Derive model name for plot titles
    if args.model_name:
        model_name = args.model_name
    elif args.checkpoint == "pretrained":
        model_name = "w2v2 pretrained (no SSL)"
    else:
        model_name = os.path.basename(os.path.dirname(os.path.dirname(args.checkpoint)))
    print(f"Model: {model_name}")

    # Load model
    backbone = load_backbone(args.checkpoint, device)

    # Process each probe
    probe_names = ["imec0", "imec1", "imec2", "imec3"]
    probe_labels = {
        "imec0": "Area 46 (dlPFC)",
        "imec1": "Area 8m (dlPFC)",
        "imec2": "Area 8p (dlPFC)",
        "imec3": "Area 45 (vlPFC)",
    }
    all_embeddings = []
    all_labels = []
    all_sample_ids = []
    loaded_probes = []

    for probe in probe_names:
        fpath = os.path.join(args.monkey_dir, f"samples_{probe}.pkl")
        if not os.path.exists(fpath):
            print(f"  SKIP {probe}: file not found")
            continue

        signals, sample_ids = load_and_subsample(fpath, args.samples_per_probe, args.seed)
        print(f"  Extracting embeddings for {probe} ({len(signals)} samples)...")
        embeds = extract_embeddings(backbone, signals, device, args.batch_size)
        all_embeddings.append(embeds)
        all_labels.extend([probe] * len(embeds))
        all_sample_ids.extend(sample_ids)
        loaded_probes.append(probe)
        print(f"  {probe}: {embeds.shape}")

    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.array(all_labels)
    sample_ids_arr = np.array(all_sample_ids)
    print(f"\nTotal embeddings: {embeddings.shape}")

    # Save embeddings with sample IDs for traceability
    np.savez(
        os.path.join(args.output_dir, "monkey_embeddings.npz"),
        embeddings=embeddings,
        labels=labels,
        sample_ids=sample_ids_arr,
    )
    print(f"Saved embeddings to {args.output_dir}/monkey_embeddings.npz")

    # --- PCA ---
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    scaler = StandardScaler()
    embeds_scaled = scaler.fit_transform(embeddings)

    pca = PCA(n_components=3, random_state=0)
    pca_coords = pca.fit_transform(embeds_scaled)
    var_explained = pca.explained_variance_ratio_ * 100

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"imec0": "#e41a1c", "imec1": "#377eb8", "imec2": "#4daf4a", "imec3": "#ff7f00"}

    # 2D PCA
    fig, ax = plt.subplots(figsize=(10, 8))
    for probe in loaded_probes:
        mask = labels == probe
        ax.scatter(
            pca_coords[mask, 0], pca_coords[mask, 1],
            c=colors[probe], label=probe_labels[probe],
            alpha=0.5, s=15, edgecolors="none",
        )
    ax.set_xlabel(f"PC1 ({var_explained[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var_explained[1]:.1f}%)")
    ax.set_title(f"Monkey PFC Embeddings — {model_name}")
    ax.legend(fontsize=11, markerscale=2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "monkey_pca_2d.png"), dpi=150)
    print(f"Saved PCA 2D plot")

    # 3D PCA (Plotly)
    try:
        import plotly.graph_objects as go
        fig3d = go.Figure()
        for probe in loaded_probes:
            mask = labels == probe
            fig3d.add_trace(go.Scatter3d(
                x=pca_coords[mask, 0], y=pca_coords[mask, 1], z=pca_coords[mask, 2],
                mode="markers",
                marker=dict(size=3, color=colors[probe], opacity=0.6),
                name=probe_labels[probe],
            ))
        fig3d.update_layout(
            title=f"Monkey PFC — 3D PCA ({model_name})",
            scene=dict(
                xaxis_title=f"PC1 ({var_explained[0]:.1f}%)",
                yaxis_title=f"PC2 ({var_explained[1]:.1f}%)",
                zaxis_title=f"PC3 ({var_explained[2]:.1f}%)",
            ),
            width=900, height=700,
        )
        fig3d.write_html(os.path.join(args.output_dir, "monkey_pca_3d.html"))
        print("Saved PCA 3D HTML")
    except ImportError:
        print("plotly not available, skipping 3D PCA")

    # --- UMAP ---
    try:
        import umap
        print("Running UMAP...")
        reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3, random_state=42)
        umap_coords = reducer.fit_transform(embeds_scaled)

        fig2, ax2 = plt.subplots(figsize=(10, 8))
        for probe in loaded_probes:
            mask = labels == probe
            ax2.scatter(
                umap_coords[mask, 0], umap_coords[mask, 1],
                c=colors[probe], label=probe_labels[probe],
                alpha=0.5, s=15, edgecolors="none",
            )
        ax2.set_xlabel("UMAP 1")
        ax2.set_ylabel("UMAP 2")
        ax2.set_title(f"Monkey PFC Embeddings — UMAP ({model_name})")
        ax2.legend(fontsize=11, markerscale=2)
        fig2.tight_layout()
        fig2.savefig(os.path.join(args.output_dir, "monkey_umap.png"), dpi=150)
        print("Saved UMAP plot")
    except ImportError:
        print("umap not available, skipping UMAP")

    # --- Cosine similarity between probes ---
    print("\n--- Inter-probe cosine similarity ---")
    from sklearn.metrics.pairwise import cosine_similarity
    probe_means = {}
    for probe in loaded_probes:
        mask = labels == probe
        probe_means[probe] = embeddings[mask].mean(axis=0)

    for i, p1 in enumerate(loaded_probes):
        for p2 in loaded_probes[i + 1:]:
            sim = cosine_similarity(
                probe_means[p1].reshape(1, -1),
                probe_means[p2].reshape(1, -1),
            )[0, 0]
            print(f"  {p1} vs {p2}: {sim:.4f}")

    print("\nDONE")


if __name__ == "__main__":
    main()
