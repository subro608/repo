#!/usr/bin/env python3
"""
k-NN classifier on SSL embeddings for 116-class brain region classification
and XYZ coordinate regression.

No training required — uses pre-extracted embeddings from eval_valloss.

Reports:
  - Classification: accuracy, balanced accuracy (116 classes)
  - XYZ regression: mean/median L2 error in µm, R², Spearman ρ

Usage:
    python3 eval_knn.py --model-dir w2v2_240k_probe_dist_v2_matched --k 5,10,20,50
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from scipy.stats import spearmanr

RESULTS_BASE = Path(os.path.expandvars("${RESULTS_DIR}/Neurips_2026"))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_embeddings(model_dir):
    """Load train/test embeddings, labels, and coordinates."""
    emb_dir = RESULTS_BASE / model_dir / "eval_valloss" / "embeddings"

    train = np.load(emb_dir / "train_emb.npz", allow_pickle=True)
    train_z = train["embeddings"]
    train_y = train["coords"]
    train_labels = train["labels"]

    test_data = {}
    for fold in range(1, 6):
        f = emb_dir / f"test_test_fold{fold}_emb.npz"
        if f.exists():
            d = np.load(f, allow_pickle=True)
            test_data[f"fold{fold}"] = {
                "z": d["embeddings"],
                "y": d["coords"],
                "labels": d["labels"],
            }

    return train_z, train_y, train_labels, test_data


def eval_classification(train_z, train_labels, test_z, test_labels, k):
    """k-NN classification."""
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn.fit(train_z, train_labels)
    preds = knn.predict(test_z)

    acc = accuracy_score(test_labels, preds)
    bal_acc = balanced_accuracy_score(test_labels, preds)
    return acc, bal_acc, preds


def eval_xyz(train_z, train_y, test_z, test_y, k):
    """k-NN XYZ regression (average neighbor coordinates)."""
    # Use cosine distance via sklearn internals
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
    # Fit with dummy labels, we just need the neighbor indices
    knn.fit(train_z, np.zeros(len(train_z)))
    distances, indices = knn.kneighbors(test_z)

    # Distance-weighted average of neighbor coordinates
    # cosine distance ∈ [0, 2], convert to similarity weights
    weights = 1.0 / (distances + 1e-8)
    weights = weights / weights.sum(axis=1, keepdims=True)

    pred_y = np.zeros_like(test_y)
    for i in range(3):
        neighbor_coords = train_y[indices, i]  # (N_test, k)
        pred_y[:, i] = (neighbor_coords * weights).sum(axis=1)

    # Metrics
    errors = np.sqrt(((pred_y - test_y) ** 2).sum(axis=1))
    mean_err = errors.mean()
    median_err = np.median(errors)
    p95_err = np.percentile(errors, 95)

    r2_per_axis = []
    rho_per_axis = []
    for dim in range(3):
        ss_res = ((pred_y[:, dim] - test_y[:, dim]) ** 2).sum()
        ss_tot = ((test_y[:, dim] - test_y[:, dim].mean()) ** 2).sum()
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        r2_per_axis.append(float(r2))

        r, _ = spearmanr(pred_y[:, dim], test_y[:, dim])
        rho_per_axis.append(float(r))

    return {
        "mean_error_um": float(mean_err),
        "median_error_um": float(median_err),
        "p95_error_um": float(p95_err),
        "r2_mean": float(np.mean(r2_per_axis)),
        "r2_per_axis": r2_per_axis,
        "rho_mean": float(np.mean(rho_per_axis)),
        "rho_per_axis": rho_per_axis,
    }


def main():
    parser = argparse.ArgumentParser(description="k-NN eval on SSL embeddings")
    parser.add_argument("--model-dir", type=str, required=True,
                        help="Model directory name under RESULTS_BASE")
    parser.add_argument("--k", type=str, default="1,5,10,20,50",
                        help="Comma-separated list of k values (default: 1,5,10,20,50)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: <model_dir>/eval_knn)")
    args = parser.parse_args()

    k_values = [int(x) for x in args.k.split(",")]

    output_dir = Path(args.output_dir) if args.output_dir else \
        RESULTS_BASE / args.model_dir / "eval_knn"
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    log(f"Loading embeddings from {args.model_dir}...")
    train_z, train_y, train_labels, test_data = load_embeddings(args.model_dir)
    log(f"  Train: {train_z.shape}, {len(np.unique(train_labels))} classes")
    for name, td in test_data.items():
        log(f"  {name}: {td['z'].shape}")

    all_results = {}

    for k in k_values:
        log(f"\n{'='*60}")
        log(f"  k = {k}")
        log(f"{'='*60}")

        fold_accs, fold_bal_accs = [], []
        fold_xyz = []

        for fold_name, td in test_data.items():
            t0 = time.time()

            # Classification
            acc, bal_acc, preds = eval_classification(
                train_z, train_labels, td["z"], td["labels"], k)
            fold_accs.append(acc)
            fold_bal_accs.append(bal_acc)

            # XYZ regression
            xyz_results = eval_xyz(train_z, train_y, td["z"], td["y"], k)
            fold_xyz.append(xyz_results)

            elapsed = time.time() - t0
            log(f"  {fold_name}: acc={acc:.4f}  bal_acc={bal_acc:.4f}  "
                f"xyz_err={xyz_results['mean_error_um']:.0f}µm  "
                f"R²={xyz_results['r2_mean']:.4f}  ({elapsed:.1f}s)")

        # Aggregate
        mean_acc = np.mean(fold_accs)
        std_acc = np.std(fold_accs)
        mean_bal_acc = np.mean(fold_bal_accs)
        std_bal_acc = np.std(fold_bal_accs)
        mean_xyz_err = np.mean([r["mean_error_um"] for r in fold_xyz])
        mean_med_err = np.mean([r["median_error_um"] for r in fold_xyz])
        mean_r2 = np.mean([r["r2_mean"] for r in fold_xyz])
        mean_rho = np.mean([r["rho_mean"] for r in fold_xyz])

        log(f"\n  MEAN (k={k}):")
        log(f"    Classification: acc={mean_acc:.4f}±{std_acc:.4f}  "
            f"bal_acc={mean_bal_acc:.4f}±{std_bal_acc:.4f}")
        log(f"    XYZ regression: err={mean_xyz_err:.0f}µm  med={mean_med_err:.0f}µm  "
            f"R²={mean_r2:.4f}  ρ={mean_rho:.4f}")

        all_results[f"k={k}"] = {
            "k": k,
            "classification": {
                "acc_mean": float(mean_acc),
                "acc_std": float(std_acc),
                "bal_acc_mean": float(mean_bal_acc),
                "bal_acc_std": float(std_bal_acc),
                "per_fold_acc": [float(a) for a in fold_accs],
                "per_fold_bal_acc": [float(a) for a in fold_bal_accs],
            },
            "xyz_regression": {
                "mean_error_um": float(mean_xyz_err),
                "median_error_um": float(mean_med_err),
                "r2_mean": float(mean_r2),
                "rho_mean": float(mean_rho),
                "per_fold": fold_xyz,
            },
        }

    # Summary table
    log(f"\n{'='*70}")
    log(f"  SUMMARY — {args.model_dir}")
    log(f"{'='*70}")
    log(f"  {'k':>4}  {'acc':>8}  {'bal_acc':>8}  {'xyz_err':>9}  {'med_err':>9}  {'R²':>6}  {'ρ':>6}")
    log(f"  {'-'*62}")
    for k in k_values:
        r = all_results[f"k={k}"]
        c = r["classification"]
        x = r["xyz_regression"]
        log(f"  {k:>4}  {c['acc_mean']:>8.4f}  {c['bal_acc_mean']:>8.4f}  "
            f"{x['mean_error_um']:>8.0f}µ  {x['median_error_um']:>8.0f}µ  "
            f"{x['r2_mean']:>6.4f}  {x['rho_mean']:>6.4f}")

    # Save
    results_path = output_dir / "knn_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log(f"\nResults saved: {results_path}")


if __name__ == "__main__":
    main()
