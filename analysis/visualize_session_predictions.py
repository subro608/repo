"""Full-session electrode visualization with 5 plot types.

Generates rich visualizations of probe inference results on full NWB sessions:
  1. Prediction heatmap — channels × time, colored by Allen atlas region colors
  2. Correctness heatmap — channels × time, green=correct / gray=wrong
  3. Coronal + sagittal atlas slice overlays with electrode predictions
  4. Depth profile — stacked bar per probe showing region distribution
  5. Prediction entropy heatmap — channels × time, softmax entropy

Usage:
    singularity exec --nv $CONTAINER python3 visualize_session_predictions.py \
        --backbone whisper_distill \
        --checkpoint /path/to/ssl_best.pt \
        --probe_head /path/to/best_linear_head.pt \
        --session_dir /path/to/session_768515987 \
        --train_data /path/to/compact_atlas_25k/train \
        --output_dir /path/to/output \
        [--n_chunks 500]
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import numpy as np
import nrrd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF

# Add project paths
SCRIPT_DIR = Path(__file__).resolve().parent
BENCH_ROOT = SCRIPT_DIR.parent                     # repo root
PRETRAIN_ROOT = BENCH_ROOT / "pretraining"
ALPHA_ROOT = BENCH_ROOT.parent
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(PRETRAIN_ROOT))             # exposes `backbones`
sys.path.insert(0, str(ALPHA_ROOT))

from backbones import get_backbone

# ===================== Probe Heads (copied from probe_inference_test.py) ===================== #

class LinearHead(nn.Module):
    def __init__(self, hidden_dim, num_classes):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        return self.linear(x)


class MLPHead(nn.Module):
    def __init__(self, hidden_dim, num_classes, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(128, num_classes)
    def forward(self, x):
        return self.classifier(self.proj(x))


def load_probe_head(probe_head_path, num_classes, device):
    ckpt = torch.load(probe_head_path, map_location=device)
    hidden_dim = ckpt["hidden_dim"]
    mode = ckpt["mode"]
    if mode == "linear":
        head = LinearHead(hidden_dim, num_classes)
    elif mode in ("mlp", "finetune", "full_finetune"):
        head = MLPHead(hidden_dim, num_classes)
    else:
        raise ValueError(f"Unknown probe head mode: {mode}")
    head.load_state_dict(ckpt["head_state_dict"])
    head.to(device).eval()
    print(f"  Loaded {mode} probe head: hidden_dim={hidden_dim}, num_classes={num_classes}")
    return head, mode


# ===================== Atlas + Data Loading ===================== #

NATIVE_SR = 1250
CHUNK_SEC = 3
CHUNK_SAMPLES = NATIVE_SR * CHUNK_SEC

ATLAS_ANNO_PATH = ALPHA_ROOT / "data" / "allen_ccf" / "annotation_25.nrrd"
ATLAS_TEMPLATE_PATH = ALPHA_ROOT / "data" / "allen_ccf" / "average_template_25.nrrd"
ATLAS_TREE_PATH = ALPHA_ROOT / "data" / "allen_ccf" / "structure_tree.json"
CHANNELS_CSV_PATH = ALPHA_ROOT / "data" / "channels.csv"


def load_atlas():
    print(f"Loading atlas from {ATLAS_ANNO_PATH}")
    anno, _ = nrrd.read(str(ATLAS_ANNO_PATH))
    with open(ATLAS_TREE_PATH) as f:
        tree = json.load(f)
    id_to_struct = {s["id"]: s for s in tree}
    # Build acronym-to-color map
    acr_to_color = {}
    for s in tree:
        hex_str = s.get("color_hex_triplet", "CCCCCC")
        acr_to_color[s["acronym"]] = f"#{hex_str}"
    print(f"  Atlas shape: {anno.shape}, structures: {len(id_to_struct)}")
    return anno, id_to_struct, acr_to_color


def load_channels_csv():
    channels = {}
    with open(CHANNELS_CSV_PATH) as f:
        for row in csv.DictReader(f):
            channels[int(row["id"])] = row
    print(f"  Loaded {len(channels)} channels from channels.csv")
    return channels


def load_label_map(train_data_dir):
    meta_path = Path(train_data_dir).parent / "metadata.pkl"
    if not meta_path.exists():
        meta_path = Path(train_data_dir) / "metadata.pkl"
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    label_map = meta["effective_label_maps_by_depth"][9]
    id_to_name = meta["effective_id_to_name_by_depth"][9]
    n_classes = len(label_map)
    print(f"  Label map: {n_classes} depth-9 classes")
    return label_map, id_to_name, n_classes


def get_deepest_mapped(struct_id, label_map, id_to_struct):
    sid = struct_id
    while sid:
        s = id_to_struct.get(sid)
        if s is None:
            return None
        if s["acronym"] in label_map:
            return s["acronym"]
        sid = s.get("parent_structure_id")
    return None


def lookup_electrode_region(eid, channels, anno, id_to_struct, label_map):
    ch = channels.get(eid)
    if ch is None:
        return None, None, None
    try:
        ap = float(ch["anterior_posterior_ccf_coordinate"])
        dv = float(ch["dorsal_ventral_ccf_coordinate"])
        ml = float(ch["left_right_ccf_coordinate"])
    except (ValueError, KeyError):
        return None, None, None

    vi, vj, vk = int(ap / 25.0), int(dv / 25.0), int(ml / 25.0)
    if not (0 <= vi < anno.shape[0] and 0 <= vj < anno.shape[1] and 0 <= vk < anno.shape[2]):
        return None, None, None

    struct_id = int(anno[vi, vj, vk])
    if struct_id == 0:
        return None, None, None

    region = get_deepest_mapped(struct_id, label_map, id_to_struct)
    if region is None:
        return None, None, None
    return region, label_map[region], (ap, dv, ml)


def load_session_probes(session_dir, channels, anno, id_to_struct, label_map):
    session_dir = Path(session_dir)
    nwb_files = sorted(session_dir.glob("probe_*_lfp.nwb"))
    probes = []
    for nwb_path in nwb_files:
        pid = nwb_path.stem.replace("_lfp", "").replace("probe_", "")
        f = h5py.File(nwb_path, "r")
        data_grp = f[f"acquisition/probe_{pid}_lfp/probe_{pid}_lfp_data"]
        data = data_grp["data"]
        col_to_row = data_grp["electrodes"][:]
        elec_grp = f["general/extracellular_ephys/electrodes"]

        all_electrodes = []  # ALL channels in probe order (mapped and unmapped)
        electrodes = []      # Only mapped channels (for inference)
        for col_idx in range(data.shape[1]):
            row_idx = int(col_to_row[col_idx])
            eid = int(elec_grp["id"][row_idx])
            region, label_id, coords = lookup_electrode_region(
                eid, channels, anno, id_to_struct, label_map,
            )
            elec_info = {
                "channel_idx": col_idx,
                "electrode_id": eid,
                "region": region,
                "label_id": label_id,
                "x": coords[0] if coords else None,
                "y": coords[1] if coords else None,
                "z": coords[2] if coords else None,
                "mapped": region is not None,
            }
            all_electrodes.append(elec_info)
            if region is not None:
                electrodes.append(elec_info)

        probes.append({
            "probe_id": pid,
            "h5_file": f,
            "data": data,
            "n_timepoints": data.shape[0],
            "electrodes": electrodes,
            "all_electrodes": all_electrodes,  # all channels including unmapped
        })
        print(f"  Probe {pid}: {data.shape[0]} timepoints, {len(electrodes)}/{len(all_electrodes)} mapped electrodes")
    return probes


def chunk_electrode(data, channel_idx, n_chunks, chunk_samples=None):
    if chunk_samples is None:
        chunk_samples = CHUNK_SAMPLES
    total_t = data.shape[0]
    max_start = total_t - chunk_samples
    if max_start < 0:
        return []
    max_non_overlap = max(1, total_t // chunk_samples)
    actual_n = min(n_chunks, max_non_overlap)
    starts = np.linspace(0, max_start, actual_n, dtype=int)
    chunks = []
    for s in starts:
        chunk = data[s:s + chunk_samples, channel_idx].astype(np.float32)
        chunks.append(chunk)
    return chunks


def get_embeddings(backbone, signals, device, batch_size=16):
    backbone.eval()
    all_embeds = []
    with torch.no_grad():
        for i in range(0, len(signals), batch_size):
            batch = torch.stack([torch.from_numpy(s) for s in signals[i:i + batch_size]]).to(device)
            if backbone.needs_resampling:
                batch = AF.resample(batch, NATIVE_SR, 16000)
            embeds = backbone.encode(batch)
            all_embeds.append(embeds.cpu())
    return torch.cat(all_embeds, dim=0)


def classify_with_probe(embeddings, head, max_k=10):
    device = next(head.parameters()).device
    with torch.no_grad():
        logits = head(embeddings.to(device))
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = probs.topk(min(max_k, probs.shape[1]), dim=-1)
        predictions = topk_idx[:, 0]
    return predictions.cpu(), probs.cpu()


# ===================== Inference ===================== #

def run_inference(probes, backbone, probe_head, device, n_chunks):
    """Run inference on all electrodes, returning structured results.

    Returns list of dicts per electrode with:
      - predictions: [n_chunks] int array of predicted class IDs
      - probs: [n_chunks, n_classes] softmax probabilities
      - true_label: int
      - region: str (ground truth region acronym)
      - coord: (ap, dv, ml) tuple
      - probe_id: str
      - electrode_id: int
    """
    results = []
    for probe in probes:
        pid = probe["probe_id"]
        print(f"\n  Probe {pid}: {len(probe['electrodes'])} electrodes")

        for elec in probe["electrodes"]:
            chunks = chunk_electrode(probe["data"], elec["channel_idx"], n_chunks)
            if len(chunks) < 2:
                continue

            embeds = get_embeddings(backbone, chunks, device)
            preds, probs = classify_with_probe(embeds, probe_head)

            results.append({
                "predictions": preds.numpy(),
                "probs": probs.numpy(),
                "embeddings": embeds.numpy(),       # (n_chunks, hidden_dim) — all chunks
                "true_label": elec["label_id"],
                "region": elec["region"],
                "coord": (elec["x"], elec["y"], elec["z"]),
                "probe_id": pid,
                "electrode_id": elec["electrode_id"],
                "n_chunks": len(chunks),
            })
            print(f"    eid={elec['electrode_id']:>6d} [{elec['region']:>12s}] "
                  f"n_chunks={len(chunks)}, top1_acc={( preds.numpy() == elec['label_id']).mean():.1%}")

    return results


# ===================== Sort Channels ===================== #

def _probe_sort_key(probe_id):
    """Convert probe_id to numeric for proper sorting (e.g., '2' < '10')."""
    try:
        return int(probe_id)
    except ValueError:
        return probe_id


def sort_results_by_probe_dv(results):
    """Sort results by probe_id (numeric-aware) then DV coordinate (dorsal→ventral)."""
    return sorted(results, key=lambda r: (_probe_sort_key(r["probe_id"]), r["coord"][1]))


# ===================== Plot 1: Prediction Heatmap ===================== #

def plot_prediction_heatmap(results, id_to_name, acr_to_color, output_dir):
    """Channels × time heatmap colored by predicted region's Allen atlas color.

    Left strip: ground truth region color per channel (narrow colored bar).
    Main panel: predicted region color per time chunk.
    Right legend: all ground truth regions with their Allen atlas colors.
    """
    from matplotlib.gridspec import GridSpec

    results = sort_results_by_probe_dv(results)
    n_ch = len(results)
    n_t = max(r["n_chunks"] for r in results)

    # Collect all predicted class IDs and build colormap
    all_pred_ids = set()
    for r in results:
        all_pred_ids.update(r["predictions"].tolist())
    pred_ids_sorted = sorted(all_pred_ids)
    id_to_idx = {pid: i for i, pid in enumerate(pred_ids_sorted)}

    colors_list = []
    for pid in pred_ids_sorted:
        name = id_to_name.get(pid, "?")
        colors_list.append(acr_to_color.get(name, "#CCCCCC"))
    cmap = mcolors.ListedColormap(colors_list)

    # Prediction image matrix (channel × time)
    img = np.full((n_ch, n_t), np.nan)
    for i, r in enumerate(results):
        for j, p in enumerate(r["predictions"]):
            img[i, j] = id_to_idx[int(p)]

    # Ground truth color strip: (n_ch, 1, 4) RGBA
    gt_rgba = np.array(
        [mcolors.to_rgba(acr_to_color.get(r["region"], "#CCCCCC")) for r in results]
    ).reshape(n_ch, 1, 4)

    fig_w = max(14, n_t * 0.03)
    fig_h = max(8, n_ch * 0.12)
    fig = plt.figure(figsize=(fig_w + 1, fig_h))

    # Layout: [gt_strip | main_heatmap]  — strip is ~2% of total width
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.6, fig_w], wspace=0.01,
                  left=0.05, right=0.78, top=0.95, bottom=0.07)

    ax_strip = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    # --- GT color strip ---
    ax_strip.imshow(gt_rgba, aspect="auto", interpolation="nearest")
    ax_strip.set_xticks([])
    ax_strip.set_yticks(range(n_ch))
    ax_strip.set_yticklabels([r["region"] for r in results], fontsize=5)
    ax_strip.set_title("GT", fontsize=8)
    _add_probe_separators(ax_strip, results)

    # --- Main heatmap ---
    ax.imshow(img, aspect="auto", interpolation="nearest", cmap=cmap,
              vmin=-0.5, vmax=len(pred_ids_sorted) - 0.5)
    ax.set_xlabel("Time chunk")
    ax.set_yticks([])
    ax.set_title("Predicted Region per Chunk (Allen Atlas Colors)")
    _add_probe_separators(ax, results)

    # --- Right legend: all unique GT regions, sorted alphabetically, with Allen colors ---
    seen = {}
    for r in results:
        reg = r["region"]
        if reg not in seen:
            seen[reg] = acr_to_color.get(reg, "#CCCCCC")

    gt_patches = [
        Patch(facecolor=color, edgecolor="black", linewidth=0.5, label=reg)
        for reg, color in sorted(seen.items())
    ]
    fig.legend(
        handles=gt_patches,
        loc="center left",
        bbox_to_anchor=(0.79, 0.5),
        fontsize=7,
        title="Ground Truth\nRegions",
        title_fontsize=8,
        ncol=1,
        frameon=True,
        borderaxespad=0,
    )

    path = Path(output_dir) / "prediction_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ===================== Plot 2: Correctness Heatmap ===================== #

def plot_correctness_heatmap(results, output_dir):
    """Channels × time: green if prediction matches ground truth, gray if wrong."""
    results = sort_results_by_probe_dv(results)
    n_ch = len(results)
    n_t = max(r["n_chunks"] for r in results)

    # 0 = wrong (gray), 1 = correct (green), NaN = no data
    img = np.full((n_ch, n_t), np.nan)
    for i, r in enumerate(results):
        correct_mask = (r["predictions"] == r["true_label"]).astype(float)
        img[i, :len(correct_mask)] = correct_mask

    cmap = mcolors.ListedColormap(["#D0D0D0", "#2ecc71"])
    fig, ax = plt.subplots(figsize=(max(14, n_t * 0.03), max(8, n_ch * 0.12)))
    ax.imshow(img, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-0.5, vmax=1.5)
    ax.set_xlabel("Time chunk")
    ax.set_ylabel("Channel (sorted by probe + DV)")

    # Per-channel accuracy bar on right
    _add_region_annotations(ax, [r["region"] for r in results])
    _add_probe_separators(ax, results)

    # Per-channel accuracy text
    per_ch_acc = []
    for r in results:
        acc = (r["predictions"] == r["true_label"]).mean()
        per_ch_acc.append(acc)
    overall_acc = np.mean(per_ch_acc)
    ax.set_title(f"Prediction Correctness (green=correct, gray=wrong) — Overall: {overall_acc:.1%}")

    # Right-side accuracy bar
    ax_bar = fig.add_axes([0.92, 0.11, 0.03, 0.77])  # [left, bottom, width, height]
    ax_bar.barh(range(n_ch), per_ch_acc, color=["#2ecc71" if a > 0.5 else "#D0D0D0" for a in per_ch_acc],
                height=1.0, edgecolor="none")
    ax_bar.set_ylim(-0.5, n_ch - 0.5)
    ax_bar.set_xlim(0, 1)
    ax_bar.set_xlabel("Acc", fontsize=7)
    ax_bar.set_yticks([])
    ax_bar.invert_yaxis()

    plt.tight_layout(rect=[0, 0, 0.91, 1])
    path = Path(output_dir) / "correctness_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ===================== Plot 3: Atlas Slice Overlays ===================== #

def plot_atlas_slices(results, id_to_name, acr_to_color, output_dir):
    """Coronal + sagittal + axial slice overlays with confidence-shaded electrodes and legend."""
    if not ATLAS_TEMPLATE_PATH.exists():
        print(f"  SKIP atlas slices: {ATLAS_TEMPLATE_PATH} not found")
        return

    template, _ = nrrd.read(str(ATLAS_TEMPLATE_PATH))
    # template shape: [AP, DV, ML] in 25µm voxels

    coords_um = np.array([r["coord"] for r in results])  # (N, 3) AP, DV, ML in µm
    coords_vox = coords_um / 25.0

    majority_preds, confidences = [], []
    for r in results:
        preds = r["predictions"]
        majority_preds.append(int(np.bincount(preds, minlength=r["probs"].shape[1]).argmax()))
        confidences.append(r["probs"].max(axis=1).mean())

    pred_colors = [acr_to_color.get(id_to_name.get(pid, "?"), "#CCCCCC") for pid in majority_preds]
    true_colors = [acr_to_color.get(r["region"], "#CCCCCC") for r in results]

    confidences = np.array(confidences)
    if confidences.max() > confidences.min():
        alphas = 0.3 + 0.7 * (confidences - confidences.min()) / (confidences.max() - confidences.min())
    else:
        alphas = np.ones_like(confidences)

    fig, axes = plt.subplots(1, 3, figsize=(26, 8))

    def _scatter_electrodes(ax, x_vals, y_vals):
        for i in range(len(results)):
            ax.scatter(x_vals[i], y_vals[i], c=pred_colors[i], s=40,
                       alpha=float(alphas[i]), edgecolors="black", linewidths=0.5, zorder=5)
            ax.scatter(x_vals[i], y_vals[i], facecolors="none", edgecolors=true_colors[i],
                       s=100, linewidths=1.5, alpha=0.7, zorder=4)

    def _show_proj(ax, proj, title, xlabel, ylabel):
        ax.imshow(proj.T, cmap="gray", aspect="auto", origin="lower",
                  vmin=np.percentile(proj, 2), vmax=np.percentile(proj, 98))
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")

    # Coronal: project along AP → show DV (x) vs ML (y)
    _show_proj(axes[0], np.max(template, axis=0),
               "Coronal  (AP projection)", "DV (voxels)", "ML (voxels)")
    _scatter_electrodes(axes[0], coords_vox[:, 1], coords_vox[:, 2])

    # Sagittal: project along ML → show AP (x) vs DV (y)
    _show_proj(axes[1], np.max(template, axis=2),
               "Sagittal  (ML projection)", "AP (voxels)", "DV (voxels)")
    _scatter_electrodes(axes[1], coords_vox[:, 0], coords_vox[:, 1])

    # Axial: project along DV → show AP (x) vs ML (y)
    _show_proj(axes[2], np.max(template, axis=1),
               "Axial  (DV projection)", "AP (voxels)", "ML (voxels)")
    _scatter_electrodes(axes[2], coords_vox[:, 0], coords_vox[:, 2])

    # Legend: unique predicted regions (Allen atlas colors)
    seen_pred, seen_true = {}, {}
    for i, r in enumerate(results):
        pred_name = id_to_name.get(majority_preds[i], "?")
        if pred_name not in seen_pred:
            seen_pred[pred_name] = pred_colors[i]
        if r["region"] not in seen_true:
            seen_true[r["region"]] = true_colors[i]

    pred_patches = [Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=n)
                    for n, c in sorted(seen_pred.items())]
    true_patches = [Patch(facecolor="none", edgecolor=c, linewidth=2, label=n)
                    for n, c in sorted(seen_true.items())]

    leg1 = fig.legend(handles=pred_patches, loc="lower left",
                      bbox_to_anchor=(0.01, -0.02), ncol=4, fontsize=7,
                      title="Predicted Regions (filled dot)", title_fontsize=8, frameon=True)
    fig.legend(handles=true_patches, loc="lower right",
               bbox_to_anchor=(0.99, -0.02), ncol=4, fontsize=7,
               title="True Regions (ring outline)", title_fontsize=8, frameon=True)
    fig.add_artist(leg1)

    plt.suptitle("Atlas Slice Overlays — Electrode Predictions  (alpha ∝ confidence, filled=predicted, ring=true)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.12, 1, 0.96])
    path = Path(output_dir) / "atlas_slice_overlay.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ===================== Plot 4: Depth Profile ===================== #

def plot_depth_profile(results, id_to_name, acr_to_color, output_dir, n_classes):
    """Stacked bar per probe: each channel row shows distribution of predicted classes across time."""
    # Group by probe
    by_probe = defaultdict(list)
    for r in results:
        by_probe[r["probe_id"]].append(r)

    # Sort within each probe by DV
    for pid in by_probe:
        by_probe[pid].sort(key=lambda r: r["coord"][1])

    n_probes = len(by_probe)
    if n_probes == 0:
        return

    fig, axes = plt.subplots(1, n_probes, figsize=(6 * n_probes, max(8, max(len(v) for v in by_probe.values()) * 0.15)),
                              sharey=False)
    if n_probes == 1:
        axes = [axes]

    # Collect all classes that appear in predictions across all probes
    all_pred_classes = set()
    for r in results:
        all_pred_classes.update(r["predictions"].tolist())
    all_pred_classes = sorted(all_pred_classes)

    for ax_idx, (pid, probe_results) in enumerate(sorted(by_probe.items())):
        ax = axes[ax_idx]
        n_ch = len(probe_results)
        y_positions = np.arange(n_ch)

        # For each channel, compute fraction of each predicted class
        class_fractions = np.zeros((n_ch, len(all_pred_classes)))
        for i, r in enumerate(probe_results):
            preds = r["predictions"]
            counts = np.bincount(preds, minlength=n_classes)
            total = len(preds)
            for j, cls_id in enumerate(all_pred_classes):
                if cls_id < len(counts):
                    class_fractions[i, j] = counts[cls_id] / total

        # Draw horizontal stacked bars
        left = np.zeros(n_ch)
        for j, cls_id in enumerate(all_pred_classes):
            frac = class_fractions[:, j]
            name = id_to_name.get(cls_id, str(cls_id))
            color = acr_to_color.get(name, "#CCCCCC")
            ax.barh(y_positions, frac, left=left, color=color, height=0.9, edgecolor="none")
            left += frac

        ax.set_yticks(y_positions)
        ax.set_yticklabels([f"{r['region'][:8]}" for r in probe_results], fontsize=6)
        ax.set_xlabel("Fraction of time chunks")
        ax.set_title(f"Probe {pid} ({n_ch} channels)")
        ax.set_xlim(0, 1)
        ax.invert_yaxis()

    # Legend with top-15 most common classes
    pred_counts = defaultdict(int)
    for r in results:
        for p in r["predictions"]:
            pred_counts[int(p)] += 1
    top_preds = sorted(pred_counts, key=pred_counts.get, reverse=True)[:15]
    legend_patches = [Patch(facecolor=acr_to_color.get(id_to_name.get(pid, "?"), "#CCCCCC"),
                            edgecolor="black", linewidth=0.5,
                            label=id_to_name.get(pid, str(pid)))
                      for pid in top_preds]
    fig.legend(handles=legend_patches, loc="lower center", ncol=min(8, len(legend_patches)),
               fontsize=7, title="Predicted Regions")

    plt.suptitle("Depth Profile — Predicted Region Distribution per Channel", fontsize=12)
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    path = Path(output_dir) / "depth_profile.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ===================== Plot 5: Entropy Heatmap ===================== #

def plot_entropy_heatmap(results, output_dir, n_classes):
    """Channels × time heatmap of prediction entropy (normalized Shannon entropy)."""
    results = sort_results_by_probe_dv(results)
    n_ch = len(results)
    n_t = max(r["n_chunks"] for r in results)

    # Compute normalized entropy: H / log(n_classes)
    max_entropy = np.log(n_classes)
    img = np.full((n_ch, n_t), np.nan)
    for i, r in enumerate(results):
        probs = r["probs"]  # [n_chunks, n_classes]
        # Clip to avoid log(0)
        probs_clipped = np.clip(probs, 1e-10, 1.0)
        entropy = -np.sum(probs_clipped * np.log(probs_clipped), axis=1)  # [n_chunks]
        normalized_entropy = entropy / max_entropy  # [0, 1]
        img[i, :len(normalized_entropy)] = normalized_entropy

    fig, ax = plt.subplots(figsize=(max(14, n_t * 0.03), max(8, n_ch * 0.12)))
    im = ax.imshow(img, aspect="auto", interpolation="nearest", cmap="viridis",
                   vmin=0, vmax=1)
    ax.set_xlabel("Time chunk")
    ax.set_ylabel("Channel (sorted by probe + DV)")
    ax.set_title("Prediction Entropy (0=confident, 1=uniform)")

    _add_region_annotations(ax, [r["region"] for r in results])
    _add_probe_separators(ax, results)

    cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label("Normalized entropy")

    plt.tight_layout()
    path = Path(output_dir) / "entropy_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ===================== Per-Probe Plots ===================== #

def plot_probe_prediction_heatmap(probe, results_by_eid, id_to_name, acr_to_color, output_dir):
    """Per-probe prediction heatmap with ALL raw channels; empty rows for unmapped channels.

    Rows correspond exactly to the raw probe channel order so they align with depth profile.
    """
    from matplotlib.gridspec import GridSpec

    all_ch = probe["all_electrodes"]
    n_ch = len(all_ch)
    if n_ch == 0:
        return

    mapped_results = [results_by_eid[e["electrode_id"]]
                      for e in all_ch
                      if e["mapped"] and e["electrode_id"] in results_by_eid]
    if not mapped_results:
        return

    n_t = max(r["n_chunks"] for r in mapped_results)

    # Build colormap from all predicted classes
    all_pred_ids = set()
    for r in mapped_results:
        all_pred_ids.update(r["predictions"].tolist())
    pred_ids_sorted = sorted(all_pred_ids)
    id_to_idx = {pid: i for i, pid in enumerate(pred_ids_sorted)}
    colors_list = [acr_to_color.get(id_to_name.get(pid, "?"), "#CCCCCC") for pid in pred_ids_sorted]
    cmap = mcolors.ListedColormap(colors_list) if colors_list else mcolors.ListedColormap(["#CCCCCC"])

    # Prediction image and GT color strip (one row per raw channel)
    img = np.full((n_ch, n_t), np.nan)
    gt_rgba = np.tile(np.array([0.85, 0.85, 0.85, 0.4], dtype=np.float32), (n_ch, 1, 1)).reshape(n_ch, 1, 4)
    row_labels = []
    for i, e in enumerate(all_ch):
        if e["mapped"] and e["electrode_id"] in results_by_eid:
            r = results_by_eid[e["electrode_id"]]
            for j, p in enumerate(r["predictions"]):
                img[i, j] = id_to_idx[int(p)]
            gt_rgba[i, 0, :] = mcolors.to_rgba(acr_to_color.get(e["region"], "#CCCCCC"))
            row_labels.append(e["region"][:10])
        else:
            row_labels.append("")

    fig_w = max(14, n_t * 0.03)
    fig_h = max(8, n_ch * 0.12)
    fig = plt.figure(figsize=(fig_w + 1, fig_h))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.6, fig_w], wspace=0.01,
                  left=0.05, right=0.78, top=0.95, bottom=0.07)
    ax_strip = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    ax_strip.imshow(gt_rgba, aspect="auto", interpolation="nearest")
    ax_strip.set_xticks([])
    ax_strip.set_yticks(range(n_ch))
    ax_strip.set_yticklabels(row_labels, fontsize=5)
    ax_strip.set_title("GT", fontsize=8)

    ax.imshow(img, aspect="auto", interpolation="nearest", cmap=cmap,
              vmin=-0.5, vmax=max(len(pred_ids_sorted) - 0.5, 0.5))
    ax.set_xlabel("Time chunk")
    ax.set_yticks([])
    ax.set_title(f"Probe {probe['probe_id']} — Predicted Region ({n_ch} channels)")

    seen = {e["region"]: acr_to_color.get(e["region"], "#CCCCCC")
            for e in all_ch if e["mapped"]}
    gt_patches = [Patch(facecolor=color, edgecolor="black", linewidth=0.5, label=reg)
                  for reg, color in sorted(seen.items())]
    fig.legend(handles=gt_patches, loc="center left", bbox_to_anchor=(0.79, 0.5),
               fontsize=7, title="Ground Truth\nRegions", title_fontsize=8, ncol=1, frameon=True)

    path = Path(output_dir) / f"prediction_heatmap_probe{probe['probe_id']}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_probe_depth_all_channels(probe, results_by_eid, id_to_name, acr_to_color, output_dir, n_classes):
    """Per-probe depth profile with ALL raw channels; empty bars for unmapped.

    Row order matches plot_probe_prediction_heatmap for visual alignment.
    """
    all_ch = probe["all_electrodes"]
    n_ch = len(all_ch)
    if n_ch == 0:
        return

    mapped_results = [results_by_eid[e["electrode_id"]]
                      for e in all_ch
                      if e["mapped"] and e["electrode_id"] in results_by_eid]
    if not mapped_results:
        return

    all_pred_classes = set()
    for r in mapped_results:
        all_pred_classes.update(r["predictions"].tolist())
    all_pred_classes = sorted(all_pred_classes)

    fig, ax = plt.subplots(figsize=(7, max(8, n_ch * 0.15)))
    y_positions = np.arange(n_ch)
    row_labels = []

    # Pre-compute fractions per class
    left = np.zeros(n_ch)
    for cls_id in all_pred_classes:
        frac = np.zeros(n_ch)
        for i, e in enumerate(all_ch):
            if e["mapped"] and e["electrode_id"] in results_by_eid:
                r = results_by_eid[e["electrode_id"]]
                preds = r["predictions"]
                counts = np.bincount(preds, minlength=n_classes)
                if cls_id < len(counts):
                    frac[i] = counts[cls_id] / len(preds)
        name = id_to_name.get(cls_id, str(cls_id))
        color = acr_to_color.get(name, "#CCCCCC")
        ax.barh(y_positions, frac, left=left, color=color, height=0.9, edgecolor="none")
        left += frac

    for e in all_ch:
        row_labels.append(e["region"][:10] if e["mapped"] else "")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(row_labels, fontsize=6)
    ax.set_xlabel("Fraction of time chunks")
    ax.set_title(f"Probe {probe['probe_id']} — Depth Profile ({n_ch} channels total, "
                 f"{len(mapped_results)} mapped)")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()

    pred_counts = defaultdict(int)
    for r in mapped_results:
        for p in r["predictions"]:
            pred_counts[int(p)] += 1
    top_preds = sorted(pred_counts, key=pred_counts.get, reverse=True)[:15]
    legend_patches = [Patch(facecolor=acr_to_color.get(id_to_name.get(pid, "?"), "#CCCCCC"),
                            edgecolor="black", linewidth=0.5,
                            label=id_to_name.get(pid, str(pid)))
                      for pid in top_preds]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=7, title="Top Predicted")

    plt.tight_layout()
    path = Path(output_dir) / f"depth_profile_probe{probe['probe_id']}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_probe_embedding_pca(probe, results_by_eid, id_to_name, acr_to_color, output_dir):
    """PCA scatter of mean embeddings for all mapped channels in this probe, colored by true region.

    Each dot = one electrode (channel); position from PCA of mean embedding vector.
    """
    try:
        from sklearn.decomposition import PCA
    except ImportError:
        print(f"    Skip embedding PCA for probe {probe['probe_id']}: sklearn not available")
        return

    mapped = [(e, results_by_eid[e["electrode_id"]])
              for e in probe["all_electrodes"]
              if e["mapped"] and e["electrode_id"] in results_by_eid
              and "embedding" in results_by_eid[e["electrode_id"]]]

    if len(mapped) < 3:
        print(f"    Skip embedding PCA for probe {probe['probe_id']}: only {len(mapped)} mapped channels with embeddings")
        return

    embeddings = np.array([r["embedding"] for _, r in mapped])  # (N, hidden_dim)
    regions = [e["region"] for e, _ in mapped]

    n_components = min(2, embeddings.shape[0] - 1, embeddings.shape[1])
    pca = PCA(n_components=n_components)
    coords_2d = pca.fit_transform(embeddings)
    var_explained = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(8, 7))
    unique_regions = sorted(set(regions))
    for reg in unique_regions:
        idx = [i for i, r in enumerate(regions) if r == reg]
        color = acr_to_color.get(reg, "#CCCCCC")
        x = coords_2d[idx, 0]
        y = coords_2d[idx, 1] if n_components > 1 else np.zeros(len(idx))
        ax.scatter(x, y, c=color, label=reg, s=60, alpha=0.85, edgecolors="black", linewidths=0.5)

    ax.set_xlabel(f"PC1 ({var_explained[0]:.1%} var)" if len(var_explained) > 0 else "PC1")
    ax.set_ylabel(f"PC2 ({var_explained[1]:.1%} var)" if len(var_explained) > 1 else "PC2")
    ax.set_title(f"Probe {probe['probe_id']} — Mean Embedding PCA "
                 f"({len(mapped)} channels, colored by true region)")
    ax.legend(fontsize=7, title="True Region", ncol=2, loc="best")

    plt.tight_layout()
    path = Path(output_dir) / f"embedding_pca_probe{probe['probe_id']}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {path}")


# ===================== Helpers ===================== #

def _add_region_annotations(ax, regions_list):
    """Add region labels on a twin right y-axis with separator lines."""
    blocks = []
    prev = regions_list[0]
    start = 0
    for i, reg in enumerate(regions_list):
        if reg != prev:
            blocks.append((prev, start, i))
            ax.axhline(y=i - 0.5, color="white", linewidth=0.8, alpha=0.8)
            start = i
            prev = reg
    blocks.append((prev, start, len(regions_list)))

    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    yticks = [(s + e) / 2 for _, s, e in blocks]
    ylabels = [name for name, _, _ in blocks]
    ax2.set_yticks(yticks)
    ax2.set_yticklabels(ylabels, fontsize=6, fontweight="bold")
    ax2.tick_params(length=0)
    return ax2


def _add_probe_separators(ax, results):
    """Add thick lines between different probes."""
    prev_probe = results[0]["probe_id"]
    for i, r in enumerate(results):
        if r["probe_id"] != prev_probe:
            ax.axhline(y=i - 0.5, color="red", linewidth=2, alpha=0.8)
            prev_probe = r["probe_id"]


# ===================== Main ===================== #

def main():
    parser = argparse.ArgumentParser(description="Session visualization (5 plots)")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--probe_head", type=str, default=None)
    parser.add_argument("--session_dir", required=True, type=str)
    parser.add_argument("--train_data", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--n_chunks", type=int, default=500)
    parser.add_argument("--chunk_sec", type=int, default=3)
    parser.add_argument("--distpred_lambda", type=float, default=0.0,
                        help="Set >0 for models trained with distpred loss (adds dist_pred_head to backbone)")
    parser.add_argument("--replot", action="store_true",
                        help="Skip inference; load predictions from existing predictions.npz and regenerate all plots")
    args = parser.parse_args()

    if not args.replot:
        if not args.backbone:
            parser.error("--backbone is required unless --replot is set")
        if not args.checkpoint:
            parser.error("--checkpoint is required unless --replot is set")
        if not args.probe_head:
            parser.error("--probe_head is required unless --replot is set")

    global CHUNK_SEC, CHUNK_SAMPLES
    CHUNK_SEC = args.chunk_sec
    CHUNK_SAMPLES = NATIVE_SR * CHUNK_SEC

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load atlas, channels, labels
    anno, id_to_struct, acr_to_color = load_atlas()
    channels = load_channels_csv()
    label_map, id_to_name, n_classes = load_label_map(args.train_data)

    session_dir = Path(args.session_dir)
    session_id = session_dir.name

    if args.replot:
        # ── Replot mode: load predictions.npz + session metadata, skip inference ──
        npz_path = Path(args.output_dir) / "predictions.npz"
        if not npz_path.exists():
            print(f"ERROR: --replot requires existing predictions.npz at {npz_path}")
            return

        print(f"\n[replot] Loading predictions from {npz_path}")
        with np.load(npz_path, allow_pickle=False) as data:
            npz_files = list(data.files)
            npz_arrays = {k: data[k] for k in npz_files}

        # Parse electrode IDs from npz keys (keys are e{eid}_preds, e{eid}_probs, ...)
        eids = sorted({int(k.split("_")[0][1:]) for k in npz_files})
        print(f"[replot] Found {len(eids)} electrodes in npz")

        # Load session probe metadata (probe_id, region, coord) without running inference
        print(f"\n[replot] Loading probe metadata from {session_id}")
        probes = load_session_probes(args.session_dir, channels, anno, id_to_struct, label_map)
        eid_to_meta = {}
        for probe in probes:
            for elec in probe["electrodes"]:
                eid_to_meta[elec["electrode_id"]] = {
                    "probe_id": probe["probe_id"],
                    "region": elec["region"],
                    "true_label": elec["label_id"],
                    "coord": (elec["x"], elec["y"], elec["z"]),
                    "electrode_id": elec["electrode_id"],
                }
            probe["h5_file"].close()

        n_fallback = 0
        results = []
        for eid in eids:
            preds = npz_arrays[f"e{eid}_preds"]
            probs = npz_arrays[f"e{eid}_probs"]
            true_arr = npz_arrays[f"e{eid}_true"]
            coord_arr = npz_arrays[f"e{eid}_coord"]
            meta = eid_to_meta.get(eid)
            if meta is None:
                # Fallback: reconstruct from npz alone (no probe_id / region)
                n_fallback += 1
                meta = {
                    "probe_id": "0",
                    "region": id_to_name.get(int(true_arr), "?"),
                    "true_label": int(true_arr),
                    "coord": tuple(float(v) for v in coord_arr),
                    "electrode_id": eid,
                }
            entry = {
                "predictions": preds,
                "probs": probs,
                "true_label": meta["true_label"],
                "region": meta["region"],
                "coord": meta["coord"],
                "probe_id": meta["probe_id"],
                "electrode_id": eid,
                "n_chunks": len(preds),
            }
            embed_key = f"e{eid}_embed"
            if embed_key in npz_arrays:
                entry["embedding"] = npz_arrays[embed_key]
            results.append(entry)
        if n_fallback:
            print(f"[replot] WARNING: {n_fallback}/{len(eids)} electrodes not found in session metadata — using npz fallback (GT labels/probe grouping may be inaccurate)")

        head_mode = "replot"
        if not results:
            print("ERROR: No electrodes found in predictions.npz")
            return

    else:
        # ── Normal mode: build model + run inference ──
        # Build backbone — whisper-base: 512d/6L; wav2vec2-base: 768d/12L
        is_wav2vec2 = args.backbone == "wav2vec2"
        config = {
            "backbone": args.backbone,
            "pretrained_model": "openai/whisper-base" if not is_wav2vec2 else "facebook/wav2vec2-base",
            "hidden_size": 768 if is_wav2vec2 else 512,
            "num_hidden_layers": 12 if is_wav2vec2 else 6,
            "num_attention_heads": 12 if is_wav2vec2 else 8,
            "intermediate_size": 3072 if is_wav2vec2 else 2048,
            "hidden_dropout": 0.0,
            "attention_dropout": 0.0,
            "distpred_lambda": args.distpred_lambda,
        }
        print(f"\nBuilding backbone: {args.backbone}")
        backbone = get_backbone(args.backbone, config).to(device)

        if args.checkpoint != "pretrained":
            print(f"Loading checkpoint: {args.checkpoint}")
            ckpt = torch.load(args.checkpoint, map_location=device)
            missing, unexpected = backbone.load_state_dict(ckpt["backbone_state_dict"], strict=False)
            if missing:
                print(f"  [warn] Missing keys (not needed for inference): {missing[:4]}{'...' if len(missing)>4 else ''}")
            print(f"  Checkpoint epoch: {ckpt.get('epoch', '?')}")
        backbone.eval()

        # Load probe head
        print(f"\nLoading probe head: {args.probe_head}")
        probe_head, head_mode = load_probe_head(args.probe_head, n_classes, device)

        # Load session
        print(f"\nLoading probes from {session_id}")
        probes = load_session_probes(args.session_dir, channels, anno, id_to_struct, label_map)
        print(f"Loaded {len(probes)} probes")

        # Run inference
        print(f"\nRunning inference ({args.n_chunks} chunks/electrode)...")
        t0 = time.perf_counter()
        results = run_inference(probes, backbone, probe_head, device, args.n_chunks)
        t1 = time.perf_counter()
        print(f"\nInference done: {len(results)} electrodes in {t1-t0:.1f}s")

        # Close NWB files
        for probe in probes:
            probe["h5_file"].close()

        if not results:
            print("ERROR: No electrodes analyzed")
            return

    # Generate all 5 global plots
    print("\nGenerating global plots...")

    print("\n  [1/5] Prediction heatmap...")
    plot_prediction_heatmap(results, id_to_name, acr_to_color, args.output_dir)

    print("\n  [2/5] Correctness heatmap...")
    plot_correctness_heatmap(results, args.output_dir)

    print("\n  [3/5] Atlas slice overlays...")
    plot_atlas_slices(results, id_to_name, acr_to_color, args.output_dir)

    print("\n  [4/5] Depth profile...")
    plot_depth_profile(results, id_to_name, acr_to_color, args.output_dir, n_classes)

    print("\n  [5/5] Entropy heatmap...")
    plot_entropy_heatmap(results, args.output_dir, n_classes)

    # Save raw data for later analysis (skip in replot mode — npz already exists)
    if not args.replot:
        npz_path = Path(args.output_dir) / "predictions.npz"
        pred_arrays = {}
        for r in results:
            key = f"e{r['electrode_id']}"
            pred_arrays[f"{key}_preds"] = r["predictions"]
            pred_arrays[f"{key}_probs"] = r["probs"]
            pred_arrays[f"{key}_true"] = np.array(r["true_label"])
            pred_arrays[f"{key}_coord"] = np.array(r["coord"])
            if "embeddings" in r:
                pred_arrays[f"{key}_embed"] = r["embeddings"]  # (n_chunks, hidden_dim)
        np.savez_compressed(npz_path, **pred_arrays)
        print(f"\n  Saved raw data: {npz_path}")

    # Per-probe plots: prediction heatmap + depth profile + embedding PCA
    # Each probe gets its own subdir; rows = ALL raw channels for visual alignment
    print("\nGenerating per-probe plots...")
    results_by_eid = {r["electrode_id"]: r for r in results}
    for probe in probes:
        pid = probe["probe_id"]
        if not probe.get("all_electrodes"):
            continue
        probe_dir = Path(args.output_dir) / f"probe_{pid}"
        os.makedirs(probe_dir, exist_ok=True)
        print(f"\n  Probe {pid} ({len(probe['all_electrodes'])} total channels)...")
        plot_probe_prediction_heatmap(probe, results_by_eid, id_to_name, acr_to_color, probe_dir)
        plot_probe_depth_all_channels(probe, results_by_eid, id_to_name, acr_to_color, probe_dir, n_classes)
        plot_probe_embedding_pca(probe, results_by_eid, id_to_name, acr_to_color, probe_dir)

    # Summary
    correct = sum(1 for r in results
                  if int(np.bincount(r["predictions"], minlength=n_classes).argmax()) == r["true_label"])
    print(f"\n{'='*60}")
    print(f"DONE — {session_id}, {head_mode} head")
    print(f"  Electrodes: {len(results)}")
    print(f"  Majority-vote accuracy: {correct}/{len(results)} ({correct/len(results):.1%})")
    print(f"  Output: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
