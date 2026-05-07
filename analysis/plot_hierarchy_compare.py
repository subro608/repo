#!/usr/bin/env python3
"""Compare hierarchy plots across multiple models.

Generates:
  1. grouped_bar_compare_{mode}_{split}.png — horizontal bars, ALL classes, models side-by-side
  2. depth_acc_compare_{mode}_{split}.png   — overlaid top-1 depth-accuracy curves
  3. depth_topk_compare_top{K}_{mode}_{split}.png — one plot per K (1,5,10):
        all models' depth-wise top-K accuracy + per-K chance baseline
  4. distance_topk_compare_top{K}_{mode}_{split}.png — one plot per K (1,5,10):
        all models' distance-threshold top-K accuracy + chance annotation

Usage:
    python plot_hierarchy_compare.py \
        --eval_dirs dir1 dir2 dir3 \
        --model_names ssl dist_c xyz \
        --modes linear mlp finetune full_finetune \
        --splits test val \
        --scale 5K \
        --centroids_json data/allen_ccf/class_centroids_5k.json \
        --output_dir /path/to/output
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Add project root for imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_ROOT = os.path.dirname(SCRIPT_DIR)
ALPHA_ROOT = os.path.dirname(BENCH_ROOT)
sys.path.insert(0, BENCH_ROOT)
sys.path.insert(0, ALPHA_ROOT)

from scripts.plot_hierarchy_accuracy import (
    load_atlas_from_html,
    build_lookup,
    prune_tree,
    propagate_label_accuracies,
    _build_ancestor_map,
)

MODEL_COLORS = {
    "distcontrastive": "#E53935",
    "dist_c": "#E53935",
    "ssl_only": "#1E88E5",
    "ssl": "#1E88E5",
    "ssl_xyz": "#43A047",
    "xyz": "#43A047",
    "pretrained_baseline": "#8E24AA",
    "pretrained": "#8E24AA",
    "ssl_distpred": "#FF8F00",
    "ssl_dp": "#FF8F00",
    "distpred": "#00ACC1",
    "distc_distpred": "#D81B60",
    "dc_dp": "#D81B60",
    # Whisper-base (wb_*) — solid colours
    "wb_ssl":        "#1E88E5",
    "wb_xyz":        "#43A047",
    "wb_distc":      "#E53935",
    "wb_distpred":   "#00ACC1",
    "wb_ssldp":      "#FF8F00",
    "wb_dcdp":       "#D81B60",
    "wb_pretrained": "#8E24AA",
    # Whisper-small (ws_*) — lighter/pastel variants of same hues
    "ws_ssl":        "#90CAF9",
    "ws_xyz":        "#A5D6A7",
    "ws_distc":      "#EF9A9A",
    "ws_distpred":   "#80DEEA",
    "ws_dcdp":       "#F48FB1",
    "ws_pretrained": "#CE93D8",
    # Wav2Vec2 (w2v2_*)
    "w2v2_ssl":        "#5C6BC0",
    "w2v2_xyz":        "#26A69A",
    "w2v2_distc":      "#EF5350",
    "w2v2_distpred":   "#26C6DA",
    "w2v2_dcdp":       "#EC407A",
    "w2v2_pretrained": "#AB47BC",
}

MODEL_DISPLAY = {
    "distcontrastive": "Dist-Contrastive",
    "ssl_only": "SSL-Only",
    "ssl_xyz": "SSL+XYZ",
    "pretrained_baseline": "Pretrained",
    "ssl_distpred": "SSL+DistPred",
    "distpred": "DistPred",
    "distc_distpred": "DC+DistPred",
    # Whisper-base
    "wb_ssl":        "WB-SSL",
    "wb_xyz":        "WB-XYZ",
    "wb_distc":      "WB-DistC",
    "wb_distpred":   "WB-DistPred",
    "wb_ssldp":      "WB-SSL+DP",
    "wb_dcdp":       "WB-DC+DP",
    "wb_pretrained": "WB-Pretrained",
    # Whisper-small
    "ws_ssl":        "WS-SSL",
    "ws_xyz":        "WS-XYZ",
    "ws_distc":      "WS-DistC",
    "ws_distpred":   "WS-DistPred",
    "ws_dcdp":       "WS-DC+DP",
    "ws_pretrained": "WS-Pretrained",
    # Wav2Vec2
    "w2v2_ssl":        "W2V2-SSL",
    "w2v2_xyz":        "W2V2-XYZ",
    "w2v2_distc":      "W2V2-DistC",
    "w2v2_distpred":   "W2V2-DistPred",
    "w2v2_dcdp":       "W2V2-DC+DP",
    "w2v2_pretrained": "W2V2-Pretrained",
}

MARKERS = ["o", "s", "^", "D", "v", "P", "*"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_model_depth_summary(eval_dir, model_name, mode, split, class_names, lookup, pruned):
    """Load predictions and compute depth summary for one model."""
    results_json = os.path.join(eval_dir, "results.json")
    if not os.path.exists(results_json):
        from scripts.plot_hierarchy_accuracy import recover_from_eval_progress
        recover_from_eval_progress(eval_dir, mode)

    if not os.path.exists(results_json):
        print(f"  SKIP {model_name}/{mode}/{split}: no results.json")
        return None, None

    with open(results_json) as f:
        data = json.load(f)
    results = data.get("results", data)

    if mode not in results:
        print(f"  SKIP {model_name}/{mode}/{split}: mode not in results")
        return None, None

    npz_path = os.path.join(eval_dir, f"predictions_{mode}.npz")
    if not os.path.exists(npz_path):
        print(f"  SKIP {model_name}/{mode}/{split}: no predictions NPZ")
        return None, None

    npz_data = np.load(npz_path)
    labels_key = f"{split}_labels"
    preds_key = f"{split}_preds"

    if labels_key not in npz_data or preds_key not in npz_data:
        print(f"  SKIP {model_name}/{mode}/{split}: missing keys in NPZ")
        return None, None

    true_labels = npz_data[labels_key]
    pred_labels = npz_data[preds_key]

    # Need a fresh pruned tree copy since propagate_label_accuracies mutates it
    pruned_copy = prune_tree(
        load_atlas_from_html.__defaults__ and pruned or pruned,
        set(class_names)
    )
    # Actually just re-prune from the global atlas for safety
    per_class_acc, depth_summary = propagate_label_accuracies(
        pruned, true_labels, pred_labels, class_names, lookup
    )
    return per_class_acc, depth_summary


def load_model_logits(eval_dir, model_name, mode, split):
    """Load logits tensor for one model/mode/split."""
    import torch
    logits_path = os.path.join(eval_dir, f"logits_{mode}_{split}.pt")
    if not os.path.exists(logits_path):
        print(f"  SKIP logits {model_name}/{mode}/{split}: {logits_path} not found")
        return None
    logits = torch.load(logits_path, map_location="cpu", weights_only=False)
    return logits


def load_model_labels(eval_dir, mode, split):
    """Load true labels from predictions NPZ."""
    npz_path = os.path.join(eval_dir, f"predictions_{mode}.npz")
    if not os.path.exists(npz_path):
        return None
    npz_data = np.load(npz_path)
    key = f"{split}_labels"
    return npz_data[key] if key in npz_data else None


# ---------------------------------------------------------------------------
# 1. Grouped bar compare — horizontal, ALL classes
# ---------------------------------------------------------------------------

def plot_bar_compare(all_per_class_accs, model_names, class_names, output_path,
                     title="", lookup=None):
    """Horizontal grouped bar chart: ALL classes, bars grouped by model, sorted by avg recall."""
    import colorsys

    avg_acc = {}
    for cls in class_names:
        vals = [all_per_class_accs[m].get(cls, 0) for m in model_names
                if m in all_per_class_accs and all_per_class_accs[m]]
        avg_acc[cls] = np.mean(vals) if vals else 0

    sorted_classes = sorted(class_names, key=lambda c: -avg_acc[c])
    n_cls = len(sorted_classes)
    active_models = [m for m in model_names if m in all_per_class_accs and all_per_class_accs[m]]
    n_models = len(active_models)

    if n_models == 0:
        print("  No models with data — skipping bar compare")
        return

    fig_height = max(14, n_cls * 0.22 + 3)
    fig, ax = plt.subplots(figsize=(14, fig_height))

    bar_height = 0.8 / n_models
    y_base = np.arange(n_cls)[::-1]

    for mi, name in enumerate(active_models):
        pca = all_per_class_accs[name]
        accs = [pca.get(cls, 0) * 100 for cls in sorted_classes]
        offset = (mi - n_models / 2 + 0.5) * bar_height
        color = MODEL_COLORS.get(name, f"C{mi}")
        display = MODEL_DISPLAY.get(name, name)
        ax.barh(y_base + offset, accs, height=bar_height * 0.9,
                color=color, alpha=0.85, label=display)

    # Class labels on y-axis
    ax.set_yticks(y_base)
    ax.set_yticklabels(sorted_classes, fontsize=5.5, family="monospace")

    # Chance baseline
    random_acc = 100.0 / max(len(class_names), 1)
    ax.axvline(random_acc, color="red", linestyle="--", alpha=0.5, linewidth=1,
               label=f"Chance ({random_acc:.1f}%)")

    ax.set_xlabel("Recall (%)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# 2. Depth accuracy compare (top-1 only, existing)
# ---------------------------------------------------------------------------

def plot_depth_compare(all_depth_summaries, model_names, output_path, title=""):
    """Overlay depth-accuracy curves for multiple models (top-1)."""
    fig, ax = plt.subplots(figsize=(12, 6))

    all_depths = set()
    for ds in all_depth_summaries.values():
        if ds:
            all_depths.update(ds.keys())
    if not all_depths:
        print("  No data to plot")
        plt.close()
        return

    depths = sorted(all_depths)

    ref_ds = next(ds for ds in all_depth_summaries.values() if ds)
    chance = [100.0 / ref_ds[d]["n_classes"] for d in depths if d in ref_ds]
    chance_depths = [d for d in depths if d in ref_ds]
    ax.plot(chance_depths, chance, "k--", linewidth=1.5, alpha=0.4, label="Chance (1/n)")

    for i, name in enumerate(model_names):
        ds = all_depth_summaries.get(name)
        if not ds:
            continue
        d_list = sorted(ds.keys())
        accs = [ds[d].get("true_acc", ds[d]["bal_acc"]) * 100 for d in d_list]
        color = MODEL_COLORS.get(name, f"C{i}")
        display = MODEL_DISPLAY.get(name, name)
        marker = MARKERS[i % len(MARKERS)]
        ax.plot(d_list, accs, f"{marker}-", color=color, linewidth=2.5,
                markersize=9, label=display, zorder=5 + i)

    ax.set_xlabel("Hierarchy Depth", fontsize=13)
    ax.set_ylabel("Accuracy (%)", fontsize=13)
    ax.set_xticks(depths)
    ax.set_xticklabels([f"d{d}" for d in depths], fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=10, loc="upper right")
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# 3. Depth Top-K compare — one plot per K, all models
# ---------------------------------------------------------------------------

def compute_depth_topk_for_model(logits, true_labels, class_names, lookup,
                                 depth_summary, max_k=10):
    """Compute top-K propagated accuracy at each depth for one model.

    At each depth d, maps both the true label and each of the top-k predicted
    leaf labels to their ancestor at depth d.  Correct if the true ancestor
    appears among the top-k predicted ancestors.  For k=1 this is identical to
    depth_acc (wrong fine-grained predictions get credit when they collapse to
    the correct coarse ancestor).

    Returns:
        topk_acc     — {k: [unweighted_acc_at_depth_0, ...]}  (fraction of all samples correct)
        topk_bal_acc — {k: [balanced_acc_at_depth_0, ...]}    (mean per-class recall)
        depths       — sorted depth list
    """
    import torch
    if not torch.is_tensor(logits):
        logits = torch.tensor(logits, dtype=torch.float32)

    ancestor_map, _ = _build_ancestor_map(class_names, lookup)
    depths = sorted(depth_summary.keys())
    n_classes = logits.shape[1]
    max_k_fetch = min(max_k, n_classes)

    # Pre-fetch top-k leaf indices once (N, max_k_fetch)
    topk_leaf_idx = logits.topk(max_k_fetch, dim=1).indices.cpu().numpy()

    topk_acc     = {k: [] for k in range(1, max_k + 1)}
    topk_bal_acc = {k: [] for k in range(1, max_k + 1)}

    for d in depths:
        # Map every leaf index to its ancestor name at depth d (None if missing)
        leaf_to_anc = [ancestor_map.get((idx, d)) for idx in range(n_classes)]

        # True ancestor for each sample
        true_anc = np.array([
            leaf_to_anc[int(l)] if int(l) < n_classes else None
            for l in true_labels
        ])
        valid = np.array([a is not None for a in true_anc])
        if not valid.any():
            for k in range(1, max_k + 1):
                topk_acc[k].append(0.0)
                topk_bal_acc[k].append(0.0)
            continue

        true_anc_v = true_anc[valid]
        topk_leaf_v = topk_leaf_idx[valid]  # (N_valid, max_k_fetch)

        # Ancestor for each of the top-k predicted leaves  (N_valid, max_k_fetch)
        topk_anc = np.array([
            [leaf_to_anc[p] if p < n_classes else None for p in row]
            for row in topk_leaf_v
        ])

        for k in range(1, max_k + 1):
            if k > n_classes:
                topk_acc[k].append(100.0)
                topk_bal_acc[k].append(100.0)
                continue
            k_use = min(k, max_k_fetch)
            correct = np.array([
                true_anc_v[i] in topk_anc[i, :k_use]
                for i in range(len(true_anc_v))
            ])

            # Unweighted accuracy
            topk_acc[k].append(correct.mean() * 100.0)

            # Balanced accuracy: mean per-class recall
            unique_classes = np.unique(true_anc_v)
            per_class_recall = []
            for cls in unique_classes:
                mask = true_anc_v == cls
                per_class_recall.append(correct[mask].mean())
            topk_bal_acc[k].append(np.mean(per_class_recall) * 100.0)

    return topk_acc, topk_bal_acc, depths


def _plot_depth_topk_single(curves_dict, all_depth_summaries, model_names,
                             k, output_path, title, ylabel):
    """Helper: one depth top-k plot for a single accuracy type."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ref_ds = next(ds for ds in all_depth_summaries.values() if ds)
    depths = sorted(ref_ds.keys())
    chance = [min(k * 100.0 / ref_ds[d]["n_classes"], 100.0) for d in depths]
    ax.plot(depths, chance, "k--", linewidth=1.5, alpha=0.4,
            label=f"Chance top-{k} (k/n classes)")
    for i, name in enumerate(model_names):
        curves = curves_dict.get(name)
        if not curves or k not in curves:
            continue
        accs    = curves[k]
        color   = MODEL_COLORS.get(name, f"C{i}")
        display = MODEL_DISPLAY.get(name, name)
        marker  = MARKERS[i % len(MARKERS)]
        ax.plot(depths, accs, f"{marker}-", color=color, linewidth=2.5,
                markersize=8, label=display, zorder=5 + i)
        ax.annotate(f"{accs[-1]:.1f}%", (depths[-1], accs[-1]),
                    textcoords="offset points", xytext=(8, 0),
                    fontsize=7, color=color, fontweight="bold")
    ax.set_xlabel("Hierarchy Depth", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_xticks(depths)
    ax.set_xticklabels([f"d{d}\n({ref_ds[d]['n_classes']}c)" for d in depths], fontsize=9)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_depth_topk_compare(all_topk_acc, all_topk_bal_acc, all_depth_summaries,
                            model_names, k, output_path, title=""):
    """Two separate plots per K: one for balanced accuracy, one for unweighted."""
    base, ext = os.path.splitext(output_path)

    # Plot 1: balanced accuracy
    _plot_depth_topk_single(
        all_topk_bal_acc, all_depth_summaries, model_names, k,
        output_path=f"{base}_balanced{ext}",
        title=f"{title} — Balanced Accuracy" if title else "Balanced Accuracy",
        ylabel=f"Top-{k} Propagated Balanced Accuracy (mean per-class recall, %)",
    )

    # Plot 2: unweighted accuracy
    _plot_depth_topk_single(
        all_topk_acc, all_depth_summaries, model_names, k,
        output_path=f"{base}_overall{ext}",
        title=f"{title} — Overall Accuracy" if title else "Overall Accuracy",
        ylabel=f"Top-{k} Propagated Accuracy (% samples correct)",
    )


# ---------------------------------------------------------------------------
# 4. Distance Top-K compare — one plot per K, all models
# ---------------------------------------------------------------------------

def compute_distance_topk_for_model(logits, true_labels, class_names, centroids,
                                    max_k=10, distance_thresholds=None):
    """Compute combined top-K + distance accuracy for one model.

    Correct only when BOTH conditions hold:
      1. True class appears in the top-k predictions (exact leaf match)
      2. ALL top-k predictions are within distance T of the true centroid

    At T=inf this equals normal top-k accuracy.
    At T=0 it is near zero (all predictions must sit at the true centroid).

    Returns:
        topk_curves — {k: [acc_at_threshold_0, ...]}  (unweighted)
        topk_bal    — {k: [bal_acc_at_threshold_0, ...]}  (mean per-class recall)
        distance_thresholds
    """
    import torch
    if not torch.is_tensor(logits):
        logits = torch.tensor(logits, dtype=torch.float32)

    if distance_thresholds is None:
        distance_thresholds = [0, 100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000]

    n_samples = logits.shape[0]
    n_classes = logits.shape[1]
    max_k = min(max_k, n_classes)

    # Build centroid array
    max_id = max(len(class_names), int(true_labels.max()) + 1, n_classes)
    centroid_arr = np.zeros((max_id, 3))
    for i, name in enumerate(class_names):
        if name in centroids:
            centroid_arr[i] = centroids[name]

    topk_indices = logits.topk(max_k, dim=1).indices.numpy()  # (N, max_k)
    true_centroids = centroid_arr[true_labels]                 # (N, 3)

    # Precompute distances: (N, max_k) — distance from true centroid to each predicted centroid
    pred_dists = np.zeros((n_samples, max_k))
    for j in range(max_k):
        pred_c = centroid_arr[topk_indices[:, j]]
        pred_dists[:, j] = np.linalg.norm(true_centroids - pred_c, axis=1)

    # Precompute class match: (N, max_k) — whether each top-k prediction is the true class
    true_labels_arr = true_labels if isinstance(true_labels, np.ndarray) else np.array(true_labels)
    class_match = (topk_indices == true_labels_arr[:, None])  # (N, max_k)

    unique_classes = np.unique(true_labels_arr)

    topk_curves = {}
    topk_bal    = {}
    for ki in range(max_k):
        k = ki + 1
        accs     = []
        bal_accs = []
        for threshold in distance_thresholds:
            # Condition 1: true class appears in top-k
            has_match = class_match[:, :k].any(axis=1)          # (N,)
            # Condition 2: ALL top-k predictions within T
            all_within = (pred_dists[:, :k] <= threshold).all(axis=1)  # (N,)
            correct = has_match & all_within

            accs.append(correct.mean() * 100.0)

            # Balanced: mean per-class recall
            per_class = [correct[true_labels_arr == cls].mean() for cls in unique_classes]
            bal_accs.append(np.mean(per_class) * 100.0)

        topk_curves[k] = accs
        topk_bal[k]    = bal_accs

    return topk_curves, topk_bal, distance_thresholds


def _plot_distance_topk_single(curves_dict, model_names, k, distance_thresholds,
                                n_classes, output_path, title, ylabel):
    """Helper: one distance top-k plot for a single accuracy type."""
    fig, ax = plt.subplots(figsize=(12, 6))
    chance_acc = min(k * 100.0 / n_classes, 100.0)
    ax.axhline(chance_acc, color="gray", linestyle=":", alpha=0.5, linewidth=1.2,
               label=f"Chance top-{k} ({chance_acc:.1f}%)")
    ax.axvline(x=250,  color="gray", linestyle=":", alpha=0.3, label="250µm")
    ax.axvline(x=1000, color="gray", linestyle="--", alpha=0.3, label="1mm")
    for i, name in enumerate(model_names):
        curves = curves_dict.get(name)
        if not curves or k not in curves:
            continue
        accs    = curves[k]
        color   = MODEL_COLORS.get(name, f"C{i}")
        display = MODEL_DISPLAY.get(name, name)
        marker  = MARKERS[i % len(MARKERS)]
        ax.plot(distance_thresholds, accs, f"{marker}-", color=color,
                linewidth=2.5, markersize=7, label=display, zorder=5 + i)
        ax.annotate(f"{accs[-1]:.1f}%", (distance_thresholds[-1], accs[-1]),
                    textcoords="offset points", xytext=(5, 0),
                    fontsize=7, color=color, fontweight="bold")
    ax.set_xlabel("Max Distance Threshold — all top-k predictions (μm)", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(axis="both", labelsize=11)
    all_vals = [v for c in curves_dict.values() if c and k in c for v in c[k]]
    ax.set_ylim(0, min(105, max(max(all_vals) * 1.15, chance_acc * 2) if all_vals else 105))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_distance_topk_compare(all_dist_curves, all_dist_bal, model_names, k,
                               distance_thresholds, n_classes, output_path,
                               title=""):
    """Two separate plots: balanced accuracy and unweighted accuracy.

    Correct = true class in top-k AND all top-k predictions within T µm.
    """
    base, ext = os.path.splitext(output_path)
    ylabel = (f"Top-{k} Accuracy (%)\n"
              f"[true class in top-k  AND  all predictions within T]")

    _plot_distance_topk_single(
        all_dist_bal, model_names, k, distance_thresholds, n_classes,
        output_path=f"{base}_balanced{ext}",
        title=f"{title} — Balanced Accuracy" if title else "Balanced Accuracy",
        ylabel=f"Balanced {ylabel}",
    )
    _plot_distance_topk_single(
        all_dist_curves, model_names, k, distance_thresholds, n_classes,
        output_path=f"{base}_overall{ext}",
        title=f"{title} — Overall Accuracy" if title else "Overall Accuracy",
        ylabel=f"Overall {ylabel}",
    )


# ---------------------------------------------------------------------------
# 5. Summary bar chart — all models × all modes, vertical bars
# ---------------------------------------------------------------------------

MODE_DISPLAY = {
    "linear": "Linear",
    "mlp": "MLP",
    "finetune": "Finetune",
    "full_finetune": "Full FT",
}

MODE_HATCHES = {
    "linear": "",
    "mlp": "//",
    "finetune": "..",
    "full_finetune": "xx",
}


def plot_summary_bar(summary, model_names, modes, output_path, title="",
                     n_classes=104):
    """Vertical grouped bar chart: x=models, groups=eval modes, y=bal_acc.

    summary: {model_name: {mode: bal_acc_pct}}
    """
    active_models = [m for m in model_names if m in summary and summary[m]]
    active_modes = [m for m in modes if any(
        m in summary.get(mn, {}) for mn in active_models)]
    n_models = len(active_models)
    n_modes = len(active_modes)

    if n_models == 0 or n_modes == 0:
        print("  No data for summary bar — skipping")
        return

    fig, ax = plt.subplots(figsize=(max(10, n_models * 1.8 + 2), 7))

    bar_width = 0.8 / n_modes
    x_base = np.arange(n_models)

    for mi, mode in enumerate(active_modes):
        offset = (mi - n_modes / 2 + 0.5) * bar_width
        vals = [summary.get(m, {}).get(mode, 0) for m in active_models]
        color = plt.cm.Set2(mi / max(n_modes, 1))
        hatch = MODE_HATCHES.get(mode, "")
        display = MODE_DISPLAY.get(mode, mode)
        bars = ax.bar(x_base + offset, vals, width=bar_width * 0.9,
                       color=color, hatch=hatch, edgecolor="white",
                       linewidth=0.5, label=display, alpha=0.9)

        # Value labels on top of each bar
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                        f"{val:.1f}", ha="center", va="bottom", fontsize=7,
                        fontweight="bold", color="#333")

    # Chance baseline
    chance = 100.0 / max(n_classes, 1)
    ax.axhline(chance, color="red", linestyle="--", alpha=0.5, linewidth=1.2,
               label=f"Chance ({chance:.1f}%)")

    # X-axis: model names
    display_names = [MODEL_DISPLAY.get(m, m) for m in active_models]
    ax.set_xticks(x_base)
    ax.set_xticklabels(display_names, fontsize=10, fontweight="bold")
    ax.set_ylabel("Balanced Accuracy (%) [leaf depth]", fontsize=12)
    ax.set_ylim(0, max(
        max(summary.get(m, {}).get(mode, 0)
            for m in active_models for mode in active_modes) * 1.2,
        chance * 3
    ))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=10, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval_dirs", nargs="+", required=True)
    parser.add_argument("--model_names", nargs="+", required=True)
    parser.add_argument("--modes", nargs="+", default=["linear", "mlp"])
    parser.add_argument("--splits", nargs="+", default=["test", "val"])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--atlas_html", default=None)
    parser.add_argument("--scale", default="5K", help="Dataset scale for titles")
    parser.add_argument("--centroids_json", default=None,
                        help="Path to class_centroids.json for distance plots")
    parser.add_argument("--top_ks", nargs="+", type=int, default=[1, 5, 10],
                        help="K values for depth/distance top-K plots (default: 1 5 10)")
    args = parser.parse_args()

    assert len(args.eval_dirs) == len(args.model_names), \
        f"eval_dirs ({len(args.eval_dirs)}) must match model_names ({len(args.model_names)})"

    os.makedirs(args.output_dir, exist_ok=True)

    # Load atlas
    atlas_html = args.atlas_html
    if not atlas_html:
        for candidate in [
            os.path.join(BENCH_ROOT, "allen_atlas_hierarchy.html"),
            os.path.join(ALPHA_ROOT, "allen_atlas_hierarchy.html"),
        ]:
            if os.path.exists(candidate):
                atlas_html = candidate
                break
    if not atlas_html:
        print("ERROR: Cannot find allen_atlas_hierarchy.html")
        sys.exit(1)

    print(f"Loading atlas from {atlas_html}")
    atlas_tree = load_atlas_from_html(atlas_html)
    lookup = build_lookup(atlas_tree)

    # Get class names from first available results.json
    class_names = None
    for eval_dir in args.eval_dirs:
        rj = os.path.join(eval_dir, "results.json")
        if os.path.exists(rj):
            with open(rj) as f:
                data = json.load(f)
            results = data.get("results", data)
            for mode_key in results:
                if isinstance(results[mode_key], dict) and "test_per_class_acc" in results[mode_key]:
                    class_names = list(results[mode_key]["test_per_class_acc"].keys())
                    break
            if class_names:
                break

    if not class_names:
        print("ERROR: Could not find class names in any results.json")
        sys.exit(1)

    n_classes = len(class_names)
    print(f"Found {n_classes} classes")

    # Prune atlas tree
    pruned = prune_tree(atlas_tree, set(class_names))

    # Load centroids
    centroids = None
    if args.centroids_json and os.path.exists(args.centroids_json):
        with open(args.centroids_json) as f:
            raw = json.load(f)
        centroids = {k: np.array(v) for k, v in raw.items()}
        print(f"Loaded centroids: {len(centroids)} classes")
    else:
        # Auto-detect
        for candidate in [
            os.path.join(ALPHA_ROOT, "data", "allen_ccf", "class_centroids_5k.json"),
        ]:
            if os.path.exists(candidate):
                with open(candidate) as f:
                    raw = json.load(f)
                centroids = {k: np.array(v) for k, v in raw.items()}
                print(f"Auto-loaded centroids: {len(centroids)} classes from {candidate}")
                break

    # Generate comparison plots for each mode × split
    for mode in args.modes:
        for split in args.splits:
            print(f"\n{'='*60}")
            print(f"=== {args.scale} / {mode} / {split} ===")
            print(f"{'='*60}")

            # --- Load depth summaries + per-class accuracies ---
            all_depth = {}
            all_pca = {}

            for eval_dir, name in zip(args.eval_dirs, args.model_names):
                # Re-prune for each model to avoid mutation issues
                pruned_fresh = prune_tree(atlas_tree, set(class_names))
                pca, ds = load_model_depth_summary(
                    eval_dir, name, mode, split, class_names, lookup, pruned_fresh
                )
                if ds:
                    all_depth[name] = ds
                    all_pca[name] = pca
                    bal = ds[max(ds.keys())]["bal_acc"] * 100
                    print(f"  {name}: bal_acc={bal:.1f}%")

            if not all_depth:
                print("  No models loaded — skipping")
                continue

            suffix = f"{mode}_{split}"
            title_base = f"{args.scale} — {mode.replace('_', ' ').title()} / {split}"

            # 1) Grouped bar — ALL classes
            plot_bar_compare(
                all_pca, args.model_names, class_names,
                os.path.join(args.output_dir, f"grouped_bar_compare_{suffix}.png"),
                title=f"Region Recall ({n_classes} classes): {title_base}",
                lookup=lookup,
            )

            # 2) Depth accuracy compare (top-1)
            plot_depth_compare(
                all_depth, args.model_names,
                os.path.join(args.output_dir, f"depth_acc_compare_{suffix}.png"),
                title=f"Depth Accuracy: {title_base}",
            )

            # --- Load logits for top-K plots ---
            all_logits = {}
            all_labels = {}
            for eval_dir, name in zip(args.eval_dirs, args.model_names):
                logits = load_model_logits(eval_dir, name, mode, split)
                labels = load_model_labels(eval_dir, mode, split)
                if logits is not None and labels is not None:
                    all_logits[name] = logits
                    all_labels[name] = labels

            # 3) Depth top-K compare — separate plot per K
            if all_logits:
                all_topk_acc     = {}
                all_topk_bal_acc = {}
                for name in args.model_names:
                    if name in all_logits and name in all_depth:
                        acc, bal_acc, depths = compute_depth_topk_for_model(
                            all_logits[name], all_labels[name],
                            class_names, lookup, all_depth[name],
                            max_k=max(args.top_ks),
                        )
                        all_topk_acc[name]     = acc
                        all_topk_bal_acc[name] = bal_acc

                if all_topk_acc:
                    for k in args.top_ks:
                        plot_depth_topk_compare(
                            all_topk_acc, all_topk_bal_acc, all_depth,
                            args.model_names, k,
                            os.path.join(args.output_dir,
                                         f"depth_topk_compare_top{k}_{suffix}.png"),
                            title=f"Depth Top-{k}: {title_base}",
                        )

            # 4) Distance top-K compare — separate plot per K
            if all_logits and centroids is not None:
                all_dist_curves = {}
                all_dist_bal    = {}
                dist_thresholds = None
                for name in args.model_names:
                    if name in all_logits:
                        curves, bal, dist_thresholds = compute_distance_topk_for_model(
                            all_logits[name], all_labels[name],
                            class_names, centroids,
                            max_k=max(args.top_ks),
                        )
                        all_dist_curves[name] = curves
                        all_dist_bal[name]    = bal

                if all_dist_curves and dist_thresholds is not None:
                    for k in args.top_ks:
                        plot_distance_topk_compare(
                            all_dist_curves, all_dist_bal, args.model_names, k,
                            dist_thresholds, n_classes,
                            os.path.join(args.output_dir,
                                         f"distance_topk_compare_top{k}_{suffix}.png"),
                            title=f"Distance Top-{k}: {title_base}",
                        )

    # -----------------------------------------------------------------------
    # 5) Summary bar chart: all models × all modes, leaf-depth bal_acc
    #    One plot per split, vertical bars grouped by model
    # -----------------------------------------------------------------------
    for split in args.splits:
        print(f"\n{'='*60}")
        print(f"=== Summary bar chart: {args.scale} / all modes / {split} ===")
        print(f"{'='*60}")

        # Collect bal_acc for every (model, mode)
        summary = {}  # model_name -> {mode: bal_acc}
        for eval_dir, name in zip(args.eval_dirs, args.model_names):
            rj = os.path.join(eval_dir, "results.json")
            if not os.path.exists(rj):
                continue
            with open(rj) as f:
                data = json.load(f)
            results = data.get("results", data)
            summary[name] = {}
            for mode in args.modes:
                if mode in results:
                    bal = results[mode].get(f"{split}_bal_acc", 0) * 100
                    summary[name][mode] = bal

        if summary:
            plot_summary_bar(
                summary, args.model_names, args.modes,
                os.path.join(args.output_dir,
                             f"summary_all_models_modes_{split}.png"),
                title=f"{args.scale} — All Models × All Modes / {split}",
                n_classes=n_classes,
            )

    print("\n=== ALL DONE ===")


if __name__ == "__main__":
    main()
