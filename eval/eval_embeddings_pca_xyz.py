#!/usr/bin/env python3
"""Evaluate SSL embeddings: PCA evolution across epochs + XYZ coordinate prediction.

Usage:
    python eval_embeddings_pca_xyz.py \
        --results-dir ${RESULTS_DIR}/benchmarks/whisper_30s_xyz_2231054 \
        --data-dir blind_localization/data/compact_balanced_session_level \
        --backbone whisper_distill \
        --output-dir ${RESULTS_DIR}/eval/pca_xyz_analysis

Produces:
    1. PCA evolution: all epoch embeddings projected onto a shared 3-PC space
       - Grid of subplots (one per epoch) colored by class label
       - Animated GIF of PCA evolution
    2. Train/Val/Test split PCA: embeddings from best checkpoint, colored by split
    3. XYZ prediction: Ridge regression from embeddings → (AP, DV, LR)
       - Scatter plots of actual vs predicted for each coordinate
       - Per-split R² and MAE metrics
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from torch.utils.data import DataLoader

# Add project roots to path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_ROOT = os.path.dirname(SCRIPT_DIR)
ALPHA_ROOT = os.path.dirname(BENCH_ROOT)
for p in [BENCH_ROOT, ALPHA_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from backbones import get_backbone
from utils.preprocessing import preprocess_batch
from blind_localization.data.lazyloader_dataset import CompactDataset


def log(msg):
    from datetime import datetime
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ── 1. Load saved epoch embeddings ──────────────────────────────────────────

def load_epoch_embeddings(embed_dir):
    """Load all saved embeddings_ep*.npz files, sorted by epoch."""
    files = sorted(glob.glob(os.path.join(embed_dir, "embeddings_ep*.npz")))
    if not files:
        raise FileNotFoundError(f"No embedding files found in {embed_dir}")

    epochs = []
    all_embeddings = []
    all_labels = []
    for f in files:
        # Parse epoch from filename: embeddings_ep0042.npz -> 42
        basename = os.path.basename(f)
        ep = int(basename.replace("embeddings_ep", "").replace(".npz", ""))
        data = np.load(f)
        epochs.append(ep)
        all_embeddings.append(data["embeddings"])
        all_labels.append(data["labels"])

    log(f"Loaded {len(epochs)} epoch snapshots from {embed_dir} "
        f"(epochs {epochs[0]}..{epochs[-1]}, {all_embeddings[0].shape[1]}D)")
    return epochs, all_embeddings, all_labels


# ── 2. PCA evolution plot ───────────────────────────────────────────────────

def _get_plotly_colors(n_classes):
    """Generate distinct colors for plotly traces."""
    import plotly.colors as pc
    if n_classes <= 10:
        palette = pc.qualitative.D3
    else:
        palette = pc.qualitative.Light24
    return [palette[i % len(palette)] for i in range(n_classes)]


def plot_pca_evolution(epochs, all_embeddings, all_labels, output_dir, label_names=None):
    """Fit PCA on ALL embeddings combined, then produce per-epoch 3D HTML + 2D PNG."""
    log("Fitting shared PCA on all epoch embeddings combined...")
    combined = np.concatenate(all_embeddings, axis=0)
    pca = PCA(n_components=3)
    pca.fit(combined)
    var_explained = pca.explained_variance_ratio_
    log(f"PCA variance explained: {var_explained[0]:.3f}, {var_explained[1]:.3f}, {var_explained[2]:.3f} "
        f"(total: {sum(var_explained):.3f})")

    n_epochs = len(epochs)
    n_classes = len(np.unique(all_labels[0]))

    # Project all epochs once
    all_projected = [pca.transform(e) for e in all_embeddings]
    all_pc = np.concatenate(all_projected, axis=0)

    # Global axis limits (consistent across all epochs)
    axis_range = {}
    for i, name in enumerate(["PC1", "PC2", "PC3"]):
        lo = np.percentile(all_pc[:, i], 1)
        hi = np.percentile(all_pc[:, i], 99)
        pad = (hi - lo) * 0.05
        axis_range[name] = (lo - pad, hi + pad)

    # ── Per-epoch directories ──
    epoch_dir = os.path.join(output_dir, "per_epoch")
    os.makedirs(epoch_dir, exist_ok=True)

    # ── Per-epoch 3D interactive HTML (plotly) ──
    try:
        import plotly.graph_objects as go
        colors = _get_plotly_colors(n_classes)

        for idx, (ep, labels, proj) in enumerate(zip(epochs, all_labels, all_projected)):
            fig3d = go.Figure()
            for cls_id in range(n_classes):
                mask = labels == cls_id
                if not mask.any():
                    continue
                lbl = label_names[cls_id] if (label_names and cls_id < len(label_names)) else str(cls_id)
                fig3d.add_trace(go.Scatter3d(
                    x=proj[mask, 0], y=proj[mask, 1], z=proj[mask, 2],
                    mode="markers",
                    marker=dict(size=2, color=colors[cls_id], opacity=0.6),
                    name=lbl,
                ))
            fig3d.update_layout(
                title=f"Epoch {ep} — 3D PCA (var: {var_explained[0]:.1%}+{var_explained[1]:.1%}+{var_explained[2]:.1%})",
                scene=dict(
                    xaxis=dict(title=f"PC1 ({var_explained[0]:.1%})", range=list(axis_range["PC1"])),
                    yaxis=dict(title=f"PC2 ({var_explained[1]:.1%})", range=list(axis_range["PC2"])),
                    zaxis=dict(title=f"PC3 ({var_explained[2]:.1%})", range=list(axis_range["PC3"])),
                ),
                width=900, height=700,
                legend=dict(itemsizing="constant"),
            )
            html_path = os.path.join(epoch_dir, f"pca_3d_ep{ep:04d}.html")
            fig3d.write_html(html_path)

        log(f"Saved {n_epochs} interactive 3D HTML files to {epoch_dir}/")
    except ImportError:
        log("plotly not available, skipping 3D HTML generation")

    # ── Per-epoch 2D PNG (matplotlib) ──
    cmap = matplotlib.colormaps.get_cmap("tab20" if n_classes > 10 else "tab10").resampled(n_classes)

    for idx, (ep, labels, proj) in enumerate(zip(epochs, all_labels, all_projected)):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f"Epoch {ep} — PCA Embeddings "
                     f"(var: {var_explained[0]:.1%}+{var_explained[1]:.1%}+{var_explained[2]:.1%})",
                     fontsize=13, fontweight="bold")

        pc_pairs = [((0, 1), "PC1", "PC2"), ((0, 2), "PC1", "PC3"), ((1, 2), "PC2", "PC3")]
        for ax, (pair, xn, yn) in zip(axes, pc_pairs):
            for cls_id in range(n_classes):
                mask = labels == cls_id
                if not mask.any():
                    continue
                lbl = label_names[cls_id] if (label_names and cls_id < len(label_names)) else str(cls_id)
                ax.scatter(proj[mask, pair[0]], proj[mask, pair[1]],
                           s=3, alpha=0.4, c=[cmap(cls_id)], label=lbl)
            ax.set_xlim(axis_range[xn])
            ax.set_ylim(axis_range[yn])
            ax.set_xlabel(xn, fontsize=10)
            ax.set_ylabel(yn, fontsize=10)

        # Legend on rightmost panel
        handles, lbls = axes[0].get_legend_handles_labels()
        axes[-1].legend(handles, lbls, fontsize=6, ncol=1, markerscale=3,
                        loc="center left", bbox_to_anchor=(1.02, 0.5))

        plt.tight_layout(rect=[0, 0, 0.92, 0.94])
        fig.savefig(os.path.join(epoch_dir, f"pca_2d_ep{ep:04d}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    log(f"Saved {n_epochs} 2D PNG files to {epoch_dir}/")

    # ── Summary grid (small multiples) — PC1 vs PC2 only ──
    ncols = min(6, n_epochs)
    nrows = (n_epochs + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
    fig.suptitle(f"PCA Evolution Overview: PC1 vs PC2\n"
                 f"(var explained: {var_explained[0]:.1%} + {var_explained[1]:.1%})",
                 fontsize=14, fontweight="bold")

    for idx, (ep, labels, proj) in enumerate(zip(epochs, all_labels, all_projected)):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        for cls_id in range(n_classes):
            mask = labels == cls_id
            if not mask.any():
                continue
            lbl = label_names[cls_id] if (label_names and cls_id < len(label_names)) else str(cls_id)
            ax.scatter(proj[mask, 0], proj[mask, 1],
                       s=3, alpha=0.4, c=[cmap(cls_id)], label=lbl if idx == 0 else None)
        ax.set_xlim(axis_range["PC1"])
        ax.set_ylim(axis_range["PC2"])
        ax.set_title(f"Epoch {ep}", fontsize=9)
        ax.set_xlabel("PC1", fontsize=7)
        ax.set_ylabel("PC2", fontsize=7)
        ax.tick_params(labelsize=6)

    for idx in range(n_epochs, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    if label_names:
        handles, lbls = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, lbls, loc="lower right", fontsize=7, ncol=min(4, n_classes),
                   markerscale=3)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.savefig(os.path.join(output_dir, "pca_evolution_overview.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("Saved pca_evolution_overview.png")

    # ── Animated GIF ──
    try:
        from PIL import Image
        frames = []
        for idx, (ep, labels, proj) in enumerate(zip(epochs, all_labels, all_projected)):
            fig_f, ax_f = plt.subplots(1, 1, figsize=(6, 5))
            for cls_id in range(n_classes):
                mask = labels == cls_id
                if not mask.any():
                    continue
                lbl = label_names[cls_id] if (label_names and cls_id < len(label_names)) else str(cls_id)
                ax_f.scatter(proj[mask, 0], proj[mask, 1], s=5, alpha=0.5, c=[cmap(cls_id)], label=lbl)
            ax_f.set_xlim(axis_range["PC1"])
            ax_f.set_ylim(axis_range["PC2"])
            ax_f.set_xlabel("PC1", fontsize=10)
            ax_f.set_ylabel("PC2", fontsize=10)
            ax_f.set_title(f"Epoch {ep} — PC1 vs PC2", fontsize=12)
            if idx == 0:
                ax_f.legend(fontsize=6, ncol=min(4, n_classes), markerscale=2, loc="upper right")
            plt.tight_layout()
            fig_f.canvas.draw()
            buf = np.asarray(fig_f.canvas.buffer_rgba())[:, :, :3].copy()
            frames.append(Image.fromarray(buf))
            plt.close(fig_f)

        gif_path = os.path.join(output_dir, "pca_evolution_animated.gif")
        frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                       duration=500, loop=0)
        log(f"Saved animated GIF ({len(frames)} frames) to {gif_path}")
    except ImportError:
        log("Pillow not available, skipping GIF generation")

    return pca


# ── 3. Extract embeddings from checkpoint for all splits ────────────────────

def extract_split_embeddings(checkpoint_path, data_dir, backbone_name, config, device,
                             batch_size=32, num_workers=4, tile_to_length=None):
    """Load checkpoint, extract embeddings + coords for train/val/test."""
    log(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    backbone = get_backbone(backbone_name, config).to(device)
    backbone.load_state_dict(ckpt["backbone_state_dict"])
    backbone.eval()

    results = {}
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            log(f"  Skipping {split} — directory not found: {split_dir}")
            continue

        ds = CompactDataset(
            split_dir,
            include_labels=True,
            already_resampled=False,
            gpu_resample=True,
            input_sr=1250,
            model_sr=16000 if backbone.needs_resampling else 1250,
            super_regions=True,
            tile_to_length=tile_to_length,
            verbose=False,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

        embs, labels, coords = [], [], []
        with torch.no_grad():
            for batch in loader:
                waveforms = batch[0].float().to(device, non_blocking=True)
                batch_labels = batch[1]
                batch_coords = batch[2]
                waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                pooled = backbone.encode(waveforms)
                embs.append(pooled.cpu().numpy())
                labels.append(batch_labels.numpy())
                coords.append(batch_coords.numpy())

        results[split] = {
            "embeddings": np.concatenate(embs, axis=0),
            "labels": np.concatenate(labels, axis=0),
            "coords": np.concatenate(coords, axis=0),
        }
        log(f"  {split}: {results[split]['embeddings'].shape[0]} samples, "
            f"emb_dim={results[split]['embeddings'].shape[1]}")

    return results


# ── 4. Plot split PCA ──────────────────────────────────────────────────────

def plot_split_pca(split_data, output_dir, pca=None, label_names=None):
    """PCA of train/val/test embeddings, colored by class and by split."""
    all_emb = np.concatenate([d["embeddings"] for d in split_data.values()], axis=0)
    all_labels = np.concatenate([d["labels"] for d in split_data.values()], axis=0)

    if pca is None:
        pca = PCA(n_components=3)
        pca.fit(all_emb)

    n_classes = len(np.unique(all_labels))
    cmap_class = matplotlib.colormaps.get_cmap("tab20" if n_classes > 10 else "tab10").resampled(n_classes)
    split_colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}

    for pc_pair, pc_names in [((0, 1), ("PC1", "PC2")), ((0, 2), ("PC1", "PC3"))]:
        # ── Colored by class ──
        fig, axes = plt.subplots(1, len(split_data), figsize=(6 * len(split_data), 5), squeeze=False)
        fig.suptitle(f"Embeddings by Class — {pc_names[0]} vs {pc_names[1]}", fontsize=13, fontweight="bold")

        for ax_idx, (split_name, data) in enumerate(split_data.items()):
            ax = axes[0][ax_idx]
            proj = pca.transform(data["embeddings"])
            for cls_id in range(n_classes):
                mask = data["labels"] == cls_id
                if not mask.any():
                    continue
                lbl = label_names[cls_id] if (label_names and cls_id < len(label_names)) else str(cls_id)
                ax.scatter(proj[mask, pc_pair[0]], proj[mask, pc_pair[1]],
                           s=5, alpha=0.4, c=[cmap_class(cls_id)], label=lbl)
            ax.set_title(f"{split_name} (n={len(data['labels'])})", fontsize=11)
            ax.set_xlabel(pc_names[0])
            ax.set_ylabel(pc_names[1])
            if ax_idx == 0:
                ax.legend(fontsize=6, ncol=min(3, n_classes), markerscale=3, loc="best")

        plt.tight_layout()
        fname = f"split_pca_by_class_{pc_names[0].lower()}_{pc_names[1].lower()}.png"
        fig.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches="tight")
        plt.close(fig)
        log(f"Saved {fname}")

        # ── Colored by split (all overlaid) ──
        fig2, ax2 = plt.subplots(1, 1, figsize=(7, 6))
        for split_name, data in split_data.items():
            proj = pca.transform(data["embeddings"])
            ax2.scatter(proj[:, pc_pair[0]], proj[:, pc_pair[1]],
                        s=3, alpha=0.3, c=split_colors.get(split_name, "gray"), label=split_name)
        ax2.set_xlabel(pc_names[0], fontsize=11)
        ax2.set_ylabel(pc_names[1], fontsize=11)
        ax2.set_title(f"Embeddings by Split — {pc_names[0]} vs {pc_names[1]}", fontsize=13, fontweight="bold")
        ax2.legend(fontsize=10, markerscale=4)
        plt.tight_layout()
        fname2 = f"split_pca_by_split_{pc_names[0].lower()}_{pc_names[1].lower()}.png"
        fig2.savefig(os.path.join(output_dir, fname2), dpi=150, bbox_inches="tight")
        plt.close(fig2)
        log(f"Saved {fname2}")


# ── 5. XYZ coordinate prediction ───────────────────────────────────────────

def predict_xyz(split_data, output_dir):
    """Train Ridge regression: embeddings → (AP, DV, LR), evaluate per split."""
    coord_names = ["AP", "DV", "LR"]

    train_emb = split_data["train"]["embeddings"]
    train_coords = split_data["train"]["coords"]

    # Fit ridge on train
    log("Training Ridge regression (embeddings → XYZ)...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(train_emb, train_coords)

    results = {}
    for split_name, data in split_data.items():
        pred = ridge.predict(data["embeddings"])
        actual = data["coords"]
        r2 = [r2_score(actual[:, i], pred[:, i]) for i in range(3)]
        mae = [mean_absolute_error(actual[:, i], pred[:, i]) for i in range(3)]
        results[split_name] = {"pred": pred, "actual": actual, "r2": r2, "mae": mae}
        log(f"  {split_name}: R²=[{r2[0]:.4f}, {r2[1]:.4f}, {r2[2]:.4f}]  "
            f"MAE=[{mae[0]:.0f}, {mae[1]:.0f}, {mae[2]:.0f}] µm")

    # ── Scatter: actual vs predicted ──
    fig, axes = plt.subplots(3, len(split_data), figsize=(5 * len(split_data), 12), squeeze=False)
    fig.suptitle("XYZ Coordinate Prediction (Ridge Regression from Embeddings)",
                 fontsize=14, fontweight="bold")

    for col_idx, (split_name, res) in enumerate(results.items()):
        for row_idx, cname in enumerate(coord_names):
            ax = axes[row_idx][col_idx]
            actual = res["actual"][:, row_idx]
            pred = res["pred"][:, row_idx]

            ax.scatter(actual, pred, s=2, alpha=0.2, c="#1f77b4")

            # Perfect prediction line
            lo = min(actual.min(), pred.min())
            hi = max(actual.max(), pred.max())
            ax.plot([lo, hi], [lo, hi], "r--", linewidth=1, alpha=0.8, label="y=x")

            ax.set_xlabel(f"Actual {cname} (µm)", fontsize=9)
            ax.set_ylabel(f"Predicted {cname} (µm)", fontsize=9)
            ax.set_title(f"{split_name} — {cname}\nR²={res['r2'][row_idx]:.4f}  "
                         f"MAE={res['mae'][row_idx]:.0f} µm", fontsize=10)
            ax.legend(fontsize=7)
            ax.tick_params(labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(output_dir, "xyz_prediction_scatter.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("Saved xyz_prediction_scatter.png")

    # ── Residual histograms ──
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4))
    fig2.suptitle("XYZ Prediction Residuals (Val Set)", fontsize=13, fontweight="bold")
    val_res = results.get("val", results.get("test"))
    for i, cname in enumerate(coord_names):
        residuals = val_res["actual"][:, i] - val_res["pred"][:, i]
        axes2[i].hist(residuals, bins=50, alpha=0.7, color="#1f77b4", edgecolor="black", linewidth=0.5)
        axes2[i].axvline(0, color="red", linestyle="--", linewidth=1)
        axes2[i].set_xlabel(f"Residual {cname} (µm)", fontsize=10)
        axes2[i].set_ylabel("Count", fontsize=10)
        axes2[i].set_title(f"{cname}: mean={residuals.mean():.0f}, std={residuals.std():.0f} µm", fontsize=10)
    plt.tight_layout()
    fig2.savefig(os.path.join(output_dir, "xyz_residual_histograms.png"),
                 dpi=150, bbox_inches="tight")
    plt.close(fig2)
    log("Saved xyz_residual_histograms.png")

    # ── Spatial error map (color-coded by error magnitude) ──
    fig3, axes3 = plt.subplots(1, 3, figsize=(18, 5))
    fig3.suptitle("Spatial Error Map (Val Set) — Color = Total Euclidean Error",
                  fontsize=13, fontweight="bold")
    val_actual = val_res["actual"]
    val_pred = val_res["pred"]
    euclidean_err = np.sqrt(np.sum((val_actual - val_pred) ** 2, axis=1))
    vmin, vmax = np.percentile(euclidean_err, [5, 95])

    projections = [
        (0, 2, "AP", "LR", "Horizontal"),   # AP vs LR
        (2, 1, "LR", "DV", "Coronal"),       # LR vs DV
        (0, 1, "AP", "DV", "Sagittal"),      # AP vs DV
    ]
    for ax, (xi, yi, xn, yn, title) in zip(axes3, projections):
        sc = ax.scatter(val_actual[:, xi], val_actual[:, yi],
                        c=euclidean_err, s=3, alpha=0.5, cmap="hot_r", vmin=vmin, vmax=vmax)
        ax.set_xlabel(f"{xn} (µm)", fontsize=10)
        ax.set_ylabel(f"{yn} (µm)", fontsize=10)
        ax.set_title(f"{title} Projection", fontsize=11)
        plt.colorbar(sc, ax=ax, label="Euclidean Error (µm)", shrink=0.8)

    plt.tight_layout()
    fig3.savefig(os.path.join(output_dir, "xyz_spatial_error_map.png"),
                 dpi=150, bbox_inches="tight")
    plt.close(fig3)
    log("Saved xyz_spatial_error_map.png")

    # ── Summary table ──
    summary_lines = [
        "# XYZ Prediction Summary",
        "",
        "| Split | R²(AP) | R²(DV) | R²(LR) | MAE(AP) | MAE(DV) | MAE(LR) | Mean Eucl. Error |",
        "|-------|:------:|:------:|:------:|:-------:|:-------:|:-------:|:----------------:|",
    ]
    for split_name, res in results.items():
        eucl = np.sqrt(np.sum((res["actual"] - res["pred"]) ** 2, axis=1)).mean()
        summary_lines.append(
            f"| {split_name} | {res['r2'][0]:.4f} | {res['r2'][1]:.4f} | {res['r2'][2]:.4f} | "
            f"{res['mae'][0]:.0f} | {res['mae'][1]:.0f} | {res['mae'][2]:.0f} | {eucl:.0f} µm |"
        )
    summary_path = os.path.join(output_dir, "xyz_prediction_summary.md")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines) + "\n")
    log(f"Saved {summary_path}")

    return results


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PCA evolution + XYZ prediction from SSL embeddings")
    parser.add_argument("--results-dir", required=True,
                        help="Trial results dir (contains embeddings/ and checkpoints/)")
    parser.add_argument("--data-dir", required=True,
                        help="Compact data dir (contains train/val/test splits)")
    parser.add_argument("--backbone", default="whisper_distill",
                        help="Backbone name (default: whisper_distill)")
    parser.add_argument("--checkpoint", default=None,
                        help="Specific checkpoint path (default: auto-detect best probe checkpoint)")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory (default: <results-dir>/pca_xyz_analysis)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tile-to-length", type=int, default=None,
                        help="Tile short signals to this length (e.g. 37500 for 30s)")
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.join(args.results_dir, "pca_xyz_analysis")
    os.makedirs(output_dir, exist_ok=True)
    log(f"Output: {output_dir}")

    # ── Detect label names from data ──
    label_names = None
    test_split = os.path.join(args.data_dir, "val")
    if os.path.exists(test_split):
        import pickle
        # Scan ALL sample files to find the true max label
        labels_found = set()
        for sf in sorted(glob.glob(os.path.join(test_split, "samples_*.pkl"))):
            with open(sf, "rb") as f:
                samples = pickle.load(f)
            labels_found.update(s[2] for s in samples)
        if labels_found:
            max_label = max(labels_found)
            REGION_NAMES = {
                0: 'VIS', 1: 'HPF', 2: 'OLF', 3: 'AMY', 4: 'CTX-STR',
                5: 'TH-GEN', 6: 'VIS-TH', 7: 'AUD-TH', 8: 'SM-TH',
                9: 'RT-ZI', 10: 'MB-Tect', 11: 'MB-Teg', 12: 'Misc'
            }
            if max_label <= 12 and all(l in REGION_NAMES for l in labels_found):
                label_names = [REGION_NAMES.get(i, f"class_{i}") for i in range(max_label + 1)]
            else:
                label_names = [f"Bin {i}" for i in range(max_label + 1)]
    if label_names:
        log(f"Detected {len(label_names)} classes: {label_names}")

    # ── Part 1: PCA evolution from saved embeddings ──
    embed_dir = os.path.join(args.results_dir, "embeddings")
    pca_shared = None
    if os.path.exists(embed_dir):
        epochs, all_embeddings, all_labels = load_epoch_embeddings(embed_dir)
        pca_shared = plot_pca_evolution(epochs, all_embeddings, all_labels, output_dir,
                                        label_names=label_names)
    else:
        log(f"No embeddings directory found at {embed_dir}, skipping PCA evolution")

    # ── Part 2 & 3: Extract fresh embeddings from checkpoint ──
    # Find checkpoint
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpt_dir = os.path.join(args.results_dir, "checkpoints")
        candidates = [
            os.path.join(ckpt_dir, f"ssl_{args.backbone}_best.pt"),      # probe-acc best
            os.path.join(ckpt_dir, f"ssl_{args.backbone}_best_valloss.pt"),  # val-loss best
        ]
        for c in candidates:
            if os.path.exists(c):
                ckpt_path = c
                break

    if ckpt_path is None or not os.path.exists(ckpt_path):
        log(f"No checkpoint found in {args.results_dir}/checkpoints/, skipping split analysis + XYZ")
        return

    # Load config from checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu")
    config = ckpt.get("config", {})
    log(f"Checkpoint config keys: {list(config.keys())}")

    # Detect tile_to_length from data
    tile_to_length = args.tile_to_length
    if tile_to_length is None:
        # Check if data has tile_to_length in config
        tile_cfg = config.get("tile_to_length", None)
        if tile_cfg:
            tile_to_length = int(tile_cfg)
            log(f"Auto-detected tile_to_length={tile_to_length} from config")

    # Extract embeddings for all splits
    split_data = extract_split_embeddings(
        ckpt_path, args.data_dir, args.backbone, config,
        device=torch.device(args.device),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tile_to_length=tile_to_length,
    )

    if not split_data:
        log("No split data extracted, exiting")
        return

    # ── Part 2: Split PCA ──
    plot_split_pca(split_data, output_dir, pca=pca_shared, label_names=label_names)

    # ── Part 3: XYZ prediction ──
    # Check if coords are valid (not all zeros)
    has_coords = any(
        np.any(data["coords"] != 0) for data in split_data.values()
    )
    if has_coords and "train" in split_data:
        predict_xyz(split_data, output_dir)
    else:
        log("No valid coordinates found in data or no train split, skipping XYZ prediction")

    log(f"All done! Output in: {output_dir}")


if __name__ == "__main__":
    main()
