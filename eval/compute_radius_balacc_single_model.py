#!/usr/bin/env python3
"""
Radius-ball balanced accuracy for a single model (e.g. HF pretrained baseline).

Reads gaussian_predictions.npz from --model-dir/{finetune_gaussian_frozen,
finetune_gaussian, finetune_gaussian_fullft}/ and computes radius-ball
balanced accuracy for each ft variant, saving results + plots to --output-dir.

Usage:
    python3 compute_radius_balacc_single_model.py \
        --model-dir ${RESULTS_DIR}/Neurips_2026/w2v2_pretrained_hf \
        --model-label "HF pretrained" \
        --output-dir ${RESULTS_DIR}/Neurips_2026/radius_balacc_pretrained_hf
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Reuse core helpers from plot_radius_balacc_w2v2_frozen ───────────────────
sys.path.insert(0, os.path.dirname(__file__))
from plot_radius_balacc_w2v2_frozen import (
    build_sid_to_label,
    build_label_volume,
    build_class_trees,
    evaluate_model,
    RADII,
    VOXEL_SIZE,
)
from plot_depth_xyz_to_class import DepthAtlasLookup, ATLAS_META_PATH

FINETUNE_VARIANTS = {
    "frozen": ("finetune_gaussian_frozen", "frozen (head only)"),
    "fullft": ("finetune_gaussian_fullft", "full finetune"),
}

COLORS = {"frozen": "#1f77b4", "fullft": "#2ca02c"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--model-label", type=str, default="HF pretrained w2v2")
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading atlas + label map ...")
    atlas = DepthAtlasLookup()
    sid_to_label, n_classes = build_sid_to_label(ATLAS_META_PATH)
    print(f"  n_classes = {n_classes}")
    label_volume = build_label_volume(atlas.annotation, atlas, sid_to_label)
    trees = build_class_trees(label_volume, n_classes)
    print(f"  built {len(trees)}/{n_classes} KDTrees")

    results = {}
    for vkey, (subdir, vlabel) in FINETUNE_VARIANTS.items():
        npz = os.path.join(args.model_dir, subdir, "gaussian_predictions.npz")
        if not os.path.exists(npz):
            print(f"[SKIP] {vkey}: {npz} not found")
            continue
        print(f"\n=== {vlabel} ===")
        res = evaluate_model(npz, label_volume, trees, n_classes, RADII, pred_key="preds")
        results[vkey] = {"label": vlabel, **res}
        r100  = res["per_radius"]["100"]["bal_acc"] * 100
        r500  = res["per_radius"]["500"]["bal_acc"] * 100
        r1000 = res["per_radius"]["1000"]["bal_acc"] * 100
        print(f"  mean_err={res['mean_err_um']:.1f}µm  "
              f"@100µm={r100:.2f}%  @500µm={r500:.2f}%  @1000µm={r1000:.2f}%")

    # Save JSON
    out_json = os.path.join(args.output_dir, "radius_balacc_results.json")
    with open(out_json, "w") as f:
        json.dump({"model_dir": args.model_dir, "model_label": args.model_label,
                   "n_classes": n_classes, "radii_um": RADII, "results": results}, f, indent=2)
    print(f"\nSaved: {out_json}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    for vkey, res in results.items():
        ys = [res["per_radius"][str(r)]["bal_acc"] * 100 for r in RADII]
        ax.plot(RADII, ys, color=COLORS[vkey], linewidth=2, label=res["label"])
    ax.set_xlabel("Radius (µm)", fontsize=12)
    ax.set_ylabel("Balanced accuracy (%)", fontsize=12)
    ax.set_title(f"Radius-ball balanced accuracy\n{args.model_label}", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, None)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_png = os.path.join(args.output_dir, "radius_balacc_pretrained_hf.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
