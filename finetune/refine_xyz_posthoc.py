#!/usr/bin/env python3
"""Post-hoc XYZ refinement using probe-level geometric constraints.

NO ground-truth CCF coordinates are used. Only inference-time metadata:
  - Probe ID:  which probe each sample belongs to (from meta_str)
  - Channel ID:  which channel on that probe (from meta_str)
  - probe_vertical_position:  known physical depth on probe (from channels.csv)
  - Predicted XYZ + predicted σ from the model

Refinement strategies:
  1. Channel consensus:  average predictions across time chunks for the
     same (probe, channel), reducing noise by ~sqrt(n_chunks)
  2. Weighted consensus:  same but weighted by inverse predicted variance (σ²)
  3. Probe line projection:  fit line through predicted channel centroids,
     project centroids onto the line
  4. Probe line + known spacing:  after fitting the line direction from
     predictions, enforce the known inter-channel spacing from
     probe_vertical_position (20µm pitch)
  5. Combinations of the above

Usage:
    python refine_xyz_posthoc.py
    python refine_xyz_posthoc.py --model_dir <path>
"""

import argparse
import json
import os
import pickle
import time
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
ALPHABRAIN_ROOT = os.path.dirname(PROJECT_ROOT)

DEFAULT_MODEL_DIR = "${RESULTS_DIR}/Neurips_2026/w2v2_240k_probe_dist_v2_matched"
DATASET_DIR = os.path.join(
    ALPHABRAIN_ROOT, "blind_localization/data/atlas_data/compact_atlas_lp_eval"
)
CHANNELS_CSV = os.path.join(ALPHABRAIN_ROOT, "data/channels.csv")


# ─── Metrics ───────────────────────────────────────────────────────

def compute_metrics(true_xyz, pred_xyz, label=""):
    errors = np.sqrt(((true_xyz - pred_xyz) ** 2).sum(axis=1))
    axis_names = ["AP", "DV", "ML"]
    r2 = {ax: r2_score(true_xyz[:, i], pred_xyz[:, i]) for i, ax in enumerate(axis_names)}
    rho = {}
    for i, ax in enumerate(axis_names):
        r, _ = spearmanr(true_xyz[:, i], pred_xyz[:, i])
        rho[ax] = r
    m = {
        "r2_mean": np.mean(list(r2.values())),
        "rho_mean": np.mean(list(rho.values())),
        "mean_err": float(errors.mean()),
        "median_err": float(np.median(errors)),
        "p95_err": float(np.percentile(errors, 95)),
    }
    if label:
        print(f"  {label}: err={m['mean_err']:.1f}µm  med={m['median_err']:.0f}µm  "
              f"R²={m['r2_mean']:.4f}  ρ={m['rho_mean']:.4f}  p95={m['p95_err']:.0f}µm")
    return m


# ─── Data loading ──────────────────────────────────────────────────

def extract_meta_from_dataset(split_name):
    """Extract (probe_id, channel_id) for every sample in a split."""
    split_dir = os.path.join(DATASET_DIR, split_name)
    files = sorted([f for f in os.listdir(split_dir) if f.startswith("samples_")])
    probe_ids, channel_ids = [], []
    for fname in files:
        with open(os.path.join(split_dir, fname), "rb") as f:
            samples = pickle.load(f)
        for s in samples:
            parts = s[1].split("_")
            probe_ids.append(parts[2])
            channel_ids.append(parts[3])
    return np.array(probe_ids), np.array(channel_ids)


def load_channel_positions(channels_csv):
    """Load channels.csv → dict mapping channel_id (str) → probe_vertical_position (µm)."""
    df = pd.read_csv(channels_csv, usecols=["id", "ecephys_probe_id", "probe_vertical_position"])
    ch_to_depth = {}
    for _, row in df.iterrows():
        ch_to_depth[str(int(row["id"]))] = float(row["probe_vertical_position"])
    return ch_to_depth


def load_predictions(model_dir, gauss_subdir="finetune_gaussian"):
    """Load embeddings, coords, and ft_gauss predictions.

    gauss_subdir selects which ft_gauss row to refine:
      "finetune_gaussian"        (cnn_frozen)
      "finetune_gaussian_fullft" (full fine-tuning)
      "finetune_gaussian_frozen" (head-only)
    Embeddings for the Ridge baseline come from eval_downstream/embeddings/
    regardless of row — they are the same backbone forward pass.
    """
    emb_dir = os.path.join(model_dir, "eval_downstream", "embeddings")

    train = np.load(os.path.join(emb_dir, "train_emb.npz"))
    X_train, C_train = train["embeddings"], train["coords"]

    test_X, test_C, test_L = [], [], []
    for i in range(1, 6):
        d = np.load(os.path.join(emb_dir, f"test_fold{i}_emb.npz"))
        test_X.append(d["embeddings"])
        test_C.append(d["coords"])
        test_L.append(d["labels"])

    C_test = np.concatenate(test_C)
    X_test = np.concatenate(test_X)

    # ft_gauss
    gauss_path = os.path.join(model_dir, gauss_subdir, "gaussian_predictions.npz")
    gauss = np.load(gauss_path)
    pred_gauss = gauss["preds"]
    stds_gauss = gauss["stds"]

    # Ridge
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, C_train)
    pred_ridge = ridge.predict(X_test)

    return {
        "C_test": C_test, "X_test": X_test,
        "pred_gauss": pred_gauss, "pred_ridge": pred_ridge,
        "stds_gauss": stds_gauss,
    }


# ─── Refinement methods (NO ground truth used) ────────────────────

def refine_channel_consensus(pred, probe_ids, channel_ids):
    """Average predictions across time chunks for the same (probe, channel)."""
    key_to_indices = defaultdict(list)
    for i, (p, c) in enumerate(zip(probe_ids, channel_ids)):
        key_to_indices[(p, c)].append(i)

    refined = pred.copy()
    for key, indices in key_to_indices.items():
        mean_pred = pred[indices].mean(axis=0)
        refined[indices] = mean_pred
    return refined


def refine_channel_consensus_weighted(pred, stds, probe_ids, channel_ids):
    """Weighted average using inverse variance from Gaussian NLL."""
    key_to_indices = defaultdict(list)
    for i, (p, c) in enumerate(zip(probe_ids, channel_ids)):
        key_to_indices[(p, c)].append(i)

    refined = pred.copy()
    for key, indices in key_to_indices.items():
        idx = np.array(indices)
        p = pred[idx]
        s = stds[idx]
        w = 1.0 / (s ** 2 + 1e-6)
        w_norm = w / w.sum(axis=0, keepdims=True)
        weighted_mean = (p * w_norm).sum(axis=0)
        refined[idx] = weighted_mean
    return refined


def refine_probe_line_projection(pred, probe_ids, channel_ids):
    """Fit a line to predicted channel centroids per probe, project onto it.
    Uses only predicted XYZ — no ground truth."""
    from sklearn.decomposition import PCA

    key_to_indices = defaultdict(list)
    for i, (p, c) in enumerate(zip(probe_ids, channel_ids)):
        key_to_indices[(p, c)].append(i)

    probe_to_channels = defaultdict(dict)
    for (p, c), indices in key_to_indices.items():
        centroid = pred[indices].mean(axis=0)
        probe_to_channels[p][c] = (centroid, indices)

    refined = pred.copy()
    for probe_id, channels in probe_to_channels.items():
        centroids = np.array([v[0] for v in channels.values()])
        if len(centroids) < 3:
            for ch, (cent, indices) in channels.items():
                refined[indices] = cent
            continue

        pca = PCA(n_components=1)
        pca.fit(centroids)
        center = centroids.mean(axis=0)
        direction = pca.components_[0]

        for ch, (cent, indices) in channels.items():
            t = np.dot(cent - center, direction)
            projected = center + t * direction
            refined[indices] = projected

    return refined


def _gather_probe_data(pred, probe_ids, channel_ids, ch_to_depth):
    """Helper: group predictions by (probe, channel), compute centroids,
    attach known depths. Returns probe_to_channels dict and key_to_indices."""
    key_to_indices = defaultdict(list)
    for i, (p, c) in enumerate(zip(probe_ids, channel_ids)):
        key_to_indices[(p, c)].append(i)

    probe_to_channels = defaultdict(dict)
    for (p, c), indices in key_to_indices.items():
        centroid = pred[indices].mean(axis=0)
        depth = ch_to_depth.get(c, None)
        probe_to_channels[p][c] = (centroid, indices, depth)

    return probe_to_channels, key_to_indices


def _get_valid(channels):
    """Extract centroids and depths for channels that have depth info."""
    ch_list = list(channels.keys())
    valid_depths, valid_centroids, valid_chs = [], [], []
    for c in ch_list:
        cent, indices, d = channels[c]
        if d is not None:
            valid_depths.append(d)
            valid_centroids.append(cent)
            valid_chs.append(c)
    return ch_list, np.array(valid_centroids), np.array(valid_depths), valid_chs


def refine_probe_line_known_spacing(pred, probe_ids, channel_ids, ch_to_depth):
    """PCA line direction + enforce known inter-channel spacing.

    For each probe:
      1. Compute channel centroids from predictions (consensus)
      2. Fit line direction via PCA on centroids
      3. Fit linear mapping: known_depth → position along PCA line
      4. Place each channel at its known depth along the line
    """
    from sklearn.decomposition import PCA

    probe_to_channels, _ = _gather_probe_data(pred, probe_ids, channel_ids, ch_to_depth)
    refined = pred.copy()
    n_success = 0
    n_fallback = 0

    for probe_id, channels in probe_to_channels.items():
        ch_list, valid_centroids, valid_depths, valid_chs = _get_valid(channels)

        if len(valid_centroids) < 3:
            for c in ch_list:
                refined[channels[c][1]] = channels[c][0]
            n_fallback += 1
            continue

        depth_range = valid_depths.max() - valid_depths.min()
        if depth_range < 1e-3:
            for c in ch_list:
                refined[channels[c][1]] = channels[c][0]
            n_fallback += 1
            continue

        # PCA direction
        pca = PCA(n_components=1)
        pca.fit(valid_centroids)
        center = valid_centroids.mean(axis=0)
        direction = pca.components_[0]

        # Project centroids → t, then fit depth → t
        t_pred = (valid_centroids - center) @ direction
        A = np.column_stack([valid_depths, np.ones(len(valid_depths))])
        ab, _, _, _ = np.linalg.lstsq(A, t_pred, rcond=None)
        a, b = ab

        for c in ch_list:
            cent, indices, depth = channels[c]
            if depth is not None:
                new_pos = center + (a * depth + b) * direction
            else:
                new_pos = center + np.dot(cent - center, direction) * direction
            refined[indices] = new_pos
        n_success += 1

    print(f"    PCA + known-spacing: {n_success} probes, {n_fallback} fallback")
    return refined


def refine_depth_regression(pred, probe_ids, channel_ids, ch_to_depth):
    """Regress centroid XYZ against known depth to get line direction.

    Instead of PCA (which finds the direction of max variance in noisy
    predictions), regress:  centroid_xyz = direction * depth + intercept

    This uses the known channel ordering to determine the line direction,
    so the direction estimate is robust even when predictions are noisy.

    For each probe:
      1. Compute channel centroids from predictions (consensus)
      2. Regress centroids against known probe_vertical_position:
            centroid = slope * depth + intercept
         slope IS the line direction (in µm CCF per µm probe depth)
      3. Place each channel at:  intercept + slope * depth
    """
    probe_to_channels, _ = _gather_probe_data(pred, probe_ids, channel_ids, ch_to_depth)
    refined = pred.copy()
    n_success = 0
    n_fallback = 0

    for probe_id, channels in probe_to_channels.items():
        ch_list, valid_centroids, valid_depths, valid_chs = _get_valid(channels)

        if len(valid_centroids) < 3:
            for c in ch_list:
                refined[channels[c][1]] = channels[c][0]
            n_fallback += 1
            continue

        depth_range = valid_depths.max() - valid_depths.min()
        if depth_range < 1e-3:
            for c in ch_list:
                refined[channels[c][1]] = channels[c][0]
            n_fallback += 1
            continue

        # Regress: centroid_xyz = slope * depth + intercept
        # [depth, 1] @ [slope(3), intercept(3)] = centroids(N, 3)
        A = np.column_stack([valid_depths, np.ones(len(valid_depths))])
        params, _, _, _ = np.linalg.lstsq(A, valid_centroids, rcond=None)
        slope = params[0]       # (3,) — direction vector in CCF µm per probe µm
        intercept = params[1]   # (3,) — position at depth=0

        for c in ch_list:
            cent, indices, depth = channels[c]
            if depth is not None:
                new_pos = intercept + slope * depth
            else:
                # No depth — project onto the regression line
                t = np.dot(cent - intercept, slope) / (np.dot(slope, slope) + 1e-9)
                new_pos = intercept + slope * t
            refined[indices] = new_pos
        n_success += 1

    print(f"    Depth-regression: {n_success} probes, {n_fallback} fallback")
    return refined


def refine_probe_line_known_spacing_weighted(pred, stds, probe_ids, channel_ids, ch_to_depth):
    """Weighted consensus → PCA + known-spacing."""
    weighted = refine_channel_consensus_weighted(pred, stds, probe_ids, channel_ids)
    return refine_probe_line_known_spacing(weighted, probe_ids, channel_ids, ch_to_depth)


def refine_depth_regression_weighted(pred, stds, probe_ids, channel_ids, ch_to_depth):
    """Weighted consensus → depth regression line fit."""
    weighted = refine_channel_consensus_weighted(pred, stds, probe_ids, channel_ids)
    return refine_depth_regression(weighted, probe_ids, channel_ids, ch_to_depth)


# ─── Main ──────────────────────────────────────────────────────────

GAUSS_SUBDIR_TO_OUT = {
    "finetune_gaussian":        "refine_posthoc",
    "finetune_gaussian_fullft": "refine_posthoc_fullft",
    "finetune_gaussian_frozen": "refine_posthoc_fullyfrozen",
}


def main():
    parser = argparse.ArgumentParser(description="Post-hoc XYZ refinement (no ground truth)")
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--gauss-subdir", dest="gauss_subdir",
                        default="finetune_gaussian",
                        choices=list(GAUSS_SUBDIR_TO_OUT),
                        help="ft_gauss subdir to refine (selects cnn_frozen / fullft / frozen row)")
    args = parser.parse_args()

    model_dir = args.model_dir
    model_name = os.path.basename(os.path.normpath(model_dir))
    default_out_name = GAUSS_SUBDIR_TO_OUT[args.gauss_subdir]
    output_dir = args.output_dir or os.path.join(model_dir, default_out_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Model: {model_name}")
    print(f"Gauss subdir: {args.gauss_subdir}")
    print(f"Output: {output_dir}")

    # ── Load predictions ──
    print("\nLoading predictions...")
    t0 = time.time()
    data = load_predictions(model_dir, gauss_subdir=args.gauss_subdir)
    print(f"  Loaded in {time.time()-t0:.1f}s")

    true_test = data["C_test"]
    pred_gauss = data["pred_gauss"]
    pred_ridge = data["pred_ridge"]
    stds_gauss = data["stds_gauss"]

    # ── Extract probe metadata ──
    print("\nExtracting probe metadata...")
    t0 = time.time()
    test_probes_list, test_channels_list = [], []
    for fold in range(1, 6):
        p, c = extract_meta_from_dataset(f"test_fold{fold}")
        test_probes_list.append(p)
        test_channels_list.append(c)
    test_probes = np.concatenate(test_probes_list)
    test_channels = np.concatenate(test_channels_list)
    assert len(test_probes) == len(true_test)

    n_probes = len(set(test_probes))
    n_channels = len(set(zip(test_probes, test_channels)))
    print(f"  {len(true_test):,} samples, {n_probes} probes, {n_channels} channels")

    # ── Load known channel positions ──
    print("  Loading channels.csv for known probe depths...")
    ch_to_depth = load_channel_positions(CHANNELS_CSV)
    # Check coverage
    matched = sum(1 for c in set(test_channels) if c in ch_to_depth)
    print(f"  {matched}/{len(set(test_channels))} unique channels found in channels.csv")
    print(f"  Extracted in {time.time()-t0:.1f}s")

    # ══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("BASELINES (no refinement)")
    print("=" * 70)
    m_gauss = compute_metrics(true_test, pred_gauss, "Gaussian NLL (raw)")
    m_ridge = compute_metrics(true_test, pred_ridge, "Ridge (raw)")

    # ══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("REFINEMENTS — Gaussian NLL  (no ground truth used)")
    print("=" * 70)

    # 1. Channel consensus
    g1 = refine_channel_consensus(pred_gauss, test_probes, test_channels)
    compute_metrics(true_test, g1, "1. Channel consensus")

    # 2. Weighted channel consensus
    g2 = refine_channel_consensus_weighted(pred_gauss, stds_gauss, test_probes, test_channels)
    compute_metrics(true_test, g2, "2. Weighted consensus (σ)")

    # 3. Probe line projection (from raw)
    g3 = refine_probe_line_projection(pred_gauss, test_probes, test_channels)
    compute_metrics(true_test, g3, "3. Probe line projection")

    # 4. Consensus + probe line
    g4 = refine_probe_line_projection(g1, test_probes, test_channels)
    compute_metrics(true_test, g4, "4. Consensus + line proj")

    # 5. Weighted consensus + probe line
    g5 = refine_probe_line_projection(g2, test_probes, test_channels)
    compute_metrics(true_test, g5, "5. Wtd consensus + line proj")

    # 6. Probe line with known spacing (from raw)
    print()
    g6 = refine_probe_line_known_spacing(pred_gauss, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, g6, "6. Known-spacing line (raw)")

    # 7. Consensus + known-spacing line
    g7 = refine_probe_line_known_spacing(g1, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, g7, "7. Consensus + known-spacing")

    # 8. Weighted consensus + known-spacing line (PCA direction)
    g8 = refine_probe_line_known_spacing_weighted(
        pred_gauss, stds_gauss, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, g8, "8. Wtd cons + PCA known-spacing")

    # 9. Depth regression (direction from known depth, raw predictions)
    print()
    g9 = refine_depth_regression(pred_gauss, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, g9, "9. Depth regression (raw)")

    # 10. Consensus + depth regression
    g10 = refine_depth_regression(g1, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, g10, "10. Consensus + depth regr")

    # 11. Weighted consensus + depth regression
    g11 = refine_depth_regression_weighted(
        pred_gauss, stds_gauss, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, g11, "11. Wtd cons + depth regr")

    # ══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("REFINEMENTS — Ridge  (no ground truth used)")
    print("=" * 70)

    r1 = refine_channel_consensus(pred_ridge, test_probes, test_channels)
    compute_metrics(true_test, r1, "1. Channel consensus")

    r3 = refine_probe_line_projection(pred_ridge, test_probes, test_channels)
    compute_metrics(true_test, r3, "3. Probe line projection")

    r4 = refine_probe_line_projection(r1, test_probes, test_channels)
    compute_metrics(true_test, r4, "4. Consensus + line proj")

    r6 = refine_probe_line_known_spacing(pred_ridge, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, r6, "6. Known-spacing line (raw)")

    r7 = refine_probe_line_known_spacing(r1, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, r7, "7. Consensus + PCA known-spacing")

    r9 = refine_depth_regression(pred_ridge, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, r9, "9. Depth regression (raw)")

    r10 = refine_depth_regression(r1, test_probes, test_channels, ch_to_depth)
    compute_metrics(true_test, r10, "10. Consensus + depth regr")

    # ══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)

    all_methods = {
        "gauss_raw": pred_gauss,
        "gauss_consensus": g1,
        "gauss_weighted": g2,
        "gauss_line": g3,
        "gauss_cons_line": g4,
        "gauss_wcons_line": g5,
        "gauss_known_spacing": g6,
        "gauss_cons_known": g7,
        "gauss_wcons_known": g8,
        "ridge_raw": pred_ridge,
        "ridge_consensus": r1,
        "ridge_line": r3,
        "ridge_cons_line": r4,
        "ridge_known_spacing": r6,
        "ridge_cons_known": r7,
        "gauss_depth_regr": g9,
        "gauss_cons_depth_regr": g10,
        "gauss_wcons_depth_regr": g11,
        "ridge_depth_regr": r9,
        "ridge_cons_depth_regr": r10,
    }

    results = {}
    best_err = float("inf")
    best_name = None
    for name, preds in all_methods.items():
        errors = np.sqrt(((true_test - preds) ** 2).sum(axis=1))
        err = float(errors.mean())
        results[name] = err
        if err < best_err:
            best_err = err
            best_name = name

    print(f"\n  Best method: {best_name} ({best_err:.1f}µm)")

    save_dict = {
        "true": true_test,
        "pred_best": all_methods[best_name],
        "best_method": np.array(best_name),
        "probe_ids": test_probes,
        "channel_ids": test_channels,
    }
    for k, v in all_methods.items():
        save_dict[k] = v
    np.savez(os.path.join(output_dir, "refined_predictions.npz"), **save_dict)

    with open(os.path.join(output_dir, "refinement_results.json"), "w") as f:
        json.dump({"results_mean_err_um": results, "best": best_name}, f, indent=2)

    print(f"  Saved to {output_dir}")
    print("\nRanking (mean Euclidean error):")
    for name, err in sorted(results.items(), key=lambda x: x[1]):
        delta = err - results["gauss_raw"]
        print(f"  {err:7.1f}µm  ({delta:+.1f})  {name}")


if __name__ == "__main__":
    main()
