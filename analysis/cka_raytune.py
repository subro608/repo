#!/usr/bin/env python3
"""
CKA (Centered Kernel Alignment) analysis between wav2vec2 Ray Tune trials.

Covers 6 w2v2 modes (+ ws5k if available):
  ssl_v2, ssl_v3, distc, distc_vl, distpred, distpred_vl

Per-mode plots:
  - Best trial: epoch × epoch self-CKA
  - Top-k trial × trial CKA (last epoch each)

Cross-mode plots:
  - ssl_v3 vs distc / distpred (top-k and epoch grid)
  - distc vs distc_vl (top-k and epoch grid) — spatial_corr vs val_loss tuning comparison
  - distpred vs distpred_vl (top-k and epoch grid)
  - N-mode pairwise CKA (best trial, last epoch each)

Usage:
    singularity exec ${CONTAINER_DIR}/w2v2_cuda_cu128_ray.sif \\
        python3 cka_raytune.py [--output_dir DIR] [--n_sub 1000] [--top_k 10]
"""

import argparse
import os
import re
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── CKA ─────────────────────────────────────────────────────────────────────

def linear_cka(X: np.ndarray, Y: np.ndarray, n_sub: int = 1000) -> float:
    """
    Kornblith et al. 2019 linear CKA.
    X: (N, D1)  Y: (N, D2)  — same N rows (same samples, same order).
    Returns scalar in [0, 1].
    """
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"linear_cka: row mismatch X={X.shape[0]} vs Y={Y.shape[0]}")
    n = min(n_sub, X.shape[0])
    if n < 2:
        return 0.0
    rng = np.random.default_rng(42)
    idx = rng.choice(X.shape[0], n, replace=False)
    Xs = X[idx].astype(np.float64)
    Ys = Y[idx].astype(np.float64)
    Xs -= Xs.mean(0)
    Ys -= Ys.mean(0)
    XtY = Xs.T @ Ys           # D1 × D2
    XtX = Xs.T @ Xs           # D1 × D1
    YtY = Ys.T @ Ys           # D2 × D2
    hsic_xy = np.sum(XtY ** 2)
    hsic_xx = np.sum(XtX ** 2)
    hsic_yy = np.sum(YtY ** 2)
    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom < 1e-12:
        return 0.0
    return float(hsic_xy / denom)


# ── Data loading ─────────────────────────────────────────────────────────────

def load_trial_embeddings(trial_dir: Path) -> dict:
    """
    Returns dict: epoch_int -> {"z": ndarray (N, 768), "labels": ndarray (N,)}.
    Empty dict if no embeddings/ subdir.
    """
    emb_dir = trial_dir / "embeddings"
    if not emb_dir.exists():
        return {}
    out = {}
    for npz_path in sorted(emb_dir.glob("embeddings_ep*.npz")):
        m = re.search(r"embeddings_ep(\d+)\.npz$", npz_path.name)
        if not m:
            continue
        ep = int(m.group(1))
        try:
            arr = np.load(str(npz_path), allow_pickle=True)
            z = arr["embeddings"].astype(np.float32)
        except Exception as e:
            print(f"  [WARN] Skipping corrupted npz {npz_path.name}: {e}")
            continue
        if z.shape[0] == 0:
            continue
        labels = arr["labels"].astype(np.int32) if "labels" in arr else None
        out[ep] = {"z": z, "labels": labels}
    return out


def get_top_trials(job_dir: Path, metric: str, top_k: int, ascending: bool):
    """
    Scan all trial subdirs, read progress.csv, return top_k sorted by metric.
    Returns list of (trial_id, trial_dir, best_metric_val, epoch_embs_dict).
    """
    # Find the benchmark subdir regardless of backbone name
    bench_candidates = [d for d in job_dir.iterdir() if d.is_dir() and d.name.startswith("benchmark_")]
    bench = bench_candidates[0] if bench_candidates else job_dir

    rows = []
    for td in sorted(bench.iterdir()):
        if not td.is_dir():
            continue
        m = re.search(r"ssl_trial_trainable_([a-f0-9]+)_", td.name)
        if not m:
            continue
        tid = m.group(1)
        csv_path = td / "progress.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(str(csv_path))
        if metric not in df.columns:
            continue
        best = df[metric].min() if ascending else df[metric].max()
        embs = load_trial_embeddings(td)
        if not embs:
            continue
        rows.append((tid, td, best, embs))

    rows.sort(key=lambda r: r[2], reverse=(not ascending))
    return rows[:top_k]


# ── Plotting helpers ──────────────────────────────────────────────────────────

def _heatmap(ax, matrix: np.ndarray, xlabels, ylabels, title: str,
             vmin=0.0, vmax=1.0, cmap="viridis", annot=True, fmt=".2f"):
    im = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(xlabels)))
    ax.set_yticks(range(len(ylabels)))
    ax.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.set_title(title, fontsize=9, fontweight="bold")
    if annot and matrix.size <= 200:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v = matrix[i, j]
                ax.text(j, i, f"{v:{fmt}}", ha="center", va="center",
                        fontsize=6, color="white" if v < 0.6 else "black")
    return im


# ── Main analysis ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_base",
                        default="${RESULTS_DIR}/Neurips_2026")
    parser.add_argument("--output_dir",
                        default="${RESULTS_DIR}/Neurips_2026/embedding_analysis")
    parser.add_argument("--n_sub", type=int, default=1000,
                        help="Samples to subsample per CKA call (speed vs accuracy)")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--pretrained_emb_dir",
                        default="${RESULTS_DIR}/benchmarks/wav2vec2_pretrained_hf",
                        help="Dir containing embeddings/embeddings_ep0000.npz for frozen pretrained baseline")
    args = parser.parse_args()

    results_base = Path(args.results_base)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_sub = args.n_sub
    top_k = args.top_k

    # All modes: (dir_name, metric, ascending, display_label)
    ALL_MODES_CFG = [
        ("w2v2_5k_ssl_v2_hebo",          "val_loss",     True,  "w2v2_ssl_v2"),
        ("w2v2_5k_ssl_v3_hebo",          "val_loss",     True,  "w2v2_ssl_v3"),
        ("w2v2_5k_ssl_tune",             "val_loss",     True,  "w2v2_ssl_tune"),
        ("w2v2_5k_distc_hebo",           "spatial_corr", False, "w2v2_distc"),
        ("w2v2_5k_distc_valloss_hebo",   "val_loss",     True,  "w2v2_distc_vl"),
        ("w2v2_5k_distpred_hebo",        "spatial_corr", False, "w2v2_distpred"),
        ("w2v2_5k_distpred_valloss_hebo","val_loss",     True,  "w2v2_distpred_vl"),
        ("ws5k_ssl_hebo",                "val_loss",     True,  "ws5k_ssl"),
        ("ws5k_distc_hebo",              "spatial_corr", False, "ws5k_distc"),
        ("ws5k_distpred_hebo",           "spatial_corr", False, "ws5k_distpred"),
    ]

    # ── Load trials ──────────────────────────────────────────────────────────
    # Keep backward-compatible names for existing plots 1-6
    all_mode_trials = {}   # label -> trials list
    for dir_name, metric, ascending, label in ALL_MODES_CFG:
        job_dir = results_base / dir_name
        if not job_dir.exists():
            print(f"[SKIP] {label}: directory not found")
            all_mode_trials[label] = []
            continue
        print(f"\nLoading {label} top-{top_k} trials ({metric} {'min' if ascending else 'max'}) ...")
        trials = get_top_trials(job_dir, metric, top_k, ascending=ascending)
        all_mode_trials[label] = trials
        print(f"  Found {len(trials)} trials with embeddings")
        for tid, _, best, embs in trials:
            print(f"    {tid[:8]}  {metric}={best:.4f}  epochs={sorted(embs.keys())}")

    # ── Load frozen pretrained baseline ──────────────────────────────────────
    pretrained_emb_dir = Path(args.pretrained_emb_dir)
    pretrained_trials = []
    if pretrained_emb_dir.exists():
        print(f"\nLoading frozen pretrained baseline from {pretrained_emb_dir} ...")
        pt_embs = load_trial_embeddings(pretrained_emb_dir)
        if pt_embs:
            pretrained_trials = [("pretrained", pretrained_emb_dir, float("nan"), pt_embs)]
            all_mode_trials["w2v2_pretrained"] = pretrained_trials
            print(f"  Loaded pretrained baseline: epochs={sorted(pt_embs.keys())}, "
                  f"shape={pt_embs[0]['z'].shape}")
        else:
            print("  [WARN] No embeddings found in pretrained_emb_dir — skipping baseline.")
    else:
        print(f"\n[SKIP] pretrained_emb_dir not found: {pretrained_emb_dir}")

    # Aliases
    ssl_trials        = all_mode_trials["w2v2_ssl_v2"]
    sslv3_trials      = all_mode_trials["w2v2_ssl_v3"]
    distc_trials      = all_mode_trials["w2v2_distc"]
    distc_vl_trials   = all_mode_trials["w2v2_distc_vl"]
    distpred_trials   = all_mode_trials["w2v2_distpred"]
    distpred_vl_trials = all_mode_trials["w2v2_distpred_vl"]

    if not ssl_trials or not distc_trials:
        print("ERROR: no trial data found for w2v2_ssl_v2 or w2v2_distc.")
        return

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _get_z(embs: dict, ep: int) -> np.ndarray:
        """Extract embedding array from epoch dict."""
        return embs[ep]["z"]

    def _get_z_aligned(embs_a: dict, ep_a: int, embs_b: dict, ep_b: int,
                       label_a: str = "A", label_b: str = "B"):
        """
        Return (z_a, z_b) after asserting label alignment.
        Both use shuffle=False val loaders over the same split, so labels must match.
        Raises ValueError on mismatch; warns on size difference (truncates to min).
        """
        za = embs_a[ep_a]["z"]
        zb = embs_b[ep_b]["z"]
        la = embs_a[ep_a]["labels"]
        lb = embs_b[ep_b]["labels"]
        if la is not None and lb is not None:
            n = min(len(la), len(lb))
            if not np.array_equal(la[:n], lb[:n]):
                raise ValueError(
                    f"Label mismatch between {label_a} ep{ep_a} and {label_b} ep{ep_b}. "
                    "Val sets are not aligned — CKA would be invalid."
                )
        if za.shape[0] != zb.shape[0]:
            print(f"  [WARN] N mismatch {label_a}({za.shape[0]}) vs {label_b}({zb.shape[0]}), truncating.")
            n = min(za.shape[0], zb.shape[0])
            za, zb = za[:n], zb[:n]
        return za, zb

    # ── Reusable helpers for per-backbone analysis blocks ────────────────────

    def _plot_within_trial(trials, label, metric_name, metric_fmt, tag):
        """Plot N: within-mode top-k trial × trial CKA."""
        if not trials:
            return
        n = len(trials)
        mat = np.zeros((n, n))
        t_labels = [f"{t[0][:8]}\n{metric_fmt.format(t[2])}" for t in trials]
        for i, (_, _, _, embs_i) in enumerate(trials):
            zi = _get_z(embs_i, max(embs_i.keys()))
            for j, (_, _, _, embs_j) in enumerate(trials):
                if i <= j:
                    zj = _get_z(embs_j, max(embs_j.keys()))
                    nn = min(zi.shape[0], zj.shape[0])
                    v = linear_cka(zi[:nn], zj[:nn], n_sub)
                    mat[i, j] = v
                    mat[j, i] = v
        fig, ax = plt.subplots(figsize=(8, 7))
        im = _heatmap(ax, mat, t_labels, t_labels,
                      f"Within {label} — top-{n} trial × trial CKA (last saved epoch)", annot=True)
        fig.colorbar(im, ax=ax, label="linear CKA")
        plt.tight_layout()
        out = output_dir / f"cka_{tag}_trial_grid.png"
        fig.savefig(str(out), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")

    def _plot_cross_top10(trials_a, label_a, trials_b, label_b, tag):
        """Plot N: cross-mode top-k × top-k CKA (last epoch each)."""
        if not trials_a or not trials_b:
            return
        na, nb = len(trials_a), len(trials_b)
        mat = np.zeros((na, nb))
        row_labels = [f"{t[0][:8]}" for t in trials_a]
        col_labels = [f"{t[0][:8]}" for t in trials_b]
        for i, (tid_a, _, _, embs_a) in enumerate(trials_a):
            ep_a = max(embs_a.keys())
            for j, (tid_b, _, _, embs_b) in enumerate(trials_b):
                ep_b = max(embs_b.keys())
                try:
                    za, zb = _get_z_aligned(embs_a, ep_a, embs_b, ep_b,
                                            label_a=f"{label_a}_{tid_a[:8]}",
                                            label_b=f"{label_b}_{tid_b[:8]}")
                    mat[i, j] = linear_cka(za, zb, n_sub)
                except ValueError as e:
                    print(f"  [WARN] {e}")
                    mat[i, j] = float("nan")
            print(f"  {label_a} trial {i+1}/{na} done")
        fig, ax = plt.subplots(figsize=(max(8, nb * 0.9 + 2), max(6, na * 0.8 + 2)))
        im = _heatmap(ax, mat, col_labels, row_labels,
                      f"Cross-mode CKA: {label_a} (rows) × {label_b} (cols)\n(last saved epoch per trial)",
                      annot=True)
        ax.set_xlabel(label_b, fontsize=9)
        ax.set_ylabel(label_a, fontsize=9)
        fig.colorbar(im, ax=ax, label="linear CKA")
        plt.tight_layout()
        out = output_dir / f"cka_{tag}_top10.png"
        fig.savefig(str(out), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")

    def _plot_epoch_grid(trials_a, label_a, trials_b, label_b, tag):
        """Plot N: best trial each mode — all epochs × all epochs."""
        if not trials_a or not trials_b:
            return
        tid_a, _, m_a, embs_a = trials_a[0]
        tid_b, _, m_b, embs_b = trials_b[0]
        eps_a = sorted(embs_a.keys())
        eps_b = sorted(embs_b.keys())
        mat = np.zeros((len(eps_a), len(eps_b)))
        for i, ep_a in enumerate(eps_a):
            for j, ep_b in enumerate(eps_b):
                try:
                    za, zb = _get_z_aligned(embs_a, ep_a, embs_b, ep_b,
                                            label_a=f"{label_a}_{tid_a[:8]}",
                                            label_b=f"{label_b}_{tid_b[:8]}")
                    mat[i, j] = linear_cka(za, zb, n_sub)
                except ValueError as e:
                    print(f"  [WARN] {e}")
                    mat[i, j] = float("nan")
        xl = [f"ep{e}" for e in eps_b]
        yl = [f"ep{e}" for e in eps_a]
        fig, ax = plt.subplots(figsize=(max(7, len(eps_b) * 0.9 + 2), max(5, len(eps_a) * 0.8 + 2)))
        im = _heatmap(ax, mat, xl, yl,
                      f"Epoch CKA: {label_a} best ({tid_a[:8]}) rows × {label_b} best ({tid_b[:8]}) cols",
                      annot=True)
        ax.set_xlabel(f"{label_b} epochs", fontsize=9)
        ax.set_ylabel(f"{label_a} epochs", fontsize=9)
        fig.colorbar(im, ax=ax, label="linear CKA")
        plt.tight_layout()
        out = output_dir / f"cka_{tag}_epoch_grid.png"
        fig.savefig(str(out), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")

    def _plot_self_epoch(trials, label, metric_name, tag):
        """Plot N: best trial — epoch × epoch self-CKA."""
        if not trials:
            return
        tid, _, metric, embs = trials[0]
        eps = sorted(embs.keys())
        n_ep = len(eps)
        mat = np.zeros((n_ep, n_ep))
        for i, ep_i in enumerate(eps):
            for j, ep_j in enumerate(eps):
                if i <= j:
                    zi = _get_z(embs, ep_i)
                    zj = _get_z(embs, ep_j)
                    v = linear_cka(zi, zj, n_sub)
                    mat[i, j] = v
                    mat[j, i] = v
        el = [f"ep{e}" for e in eps]
        fig, ax = plt.subplots(figsize=(6, 5))
        im = _heatmap(ax, mat, el, el,
                      f"{label} best trial ({tid[:8]})\n{metric_name}={metric:.4f} — epoch × epoch CKA")
        fig.colorbar(im, ax=ax, label="linear CKA")
        plt.tight_layout()
        out = output_dir / f"cka_{tag}_best_epoch_grid.png"
        fig.savefig(str(out), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")

    # ── Plot 1: ssl_v2 best trial — epoch × epoch self-CKA ──────────────────
    print("\n[Plot 1] SSL v2 best trial — epoch × epoch CKA ...")
    best_ssl_tid, _, best_ssl_metric, best_ssl_embs = ssl_trials[0]
    ssl_epochs = sorted(best_ssl_embs.keys())
    n_ssl_ep = len(ssl_epochs)
    ssl_epoch_cka = np.zeros((n_ssl_ep, n_ssl_ep))
    for i, ep_i in enumerate(ssl_epochs):
        for j, ep_j in enumerate(ssl_epochs):
            if i <= j:
                # Within same trial — labels trivially aligned
                zi = _get_z(best_ssl_embs, ep_i)
                zj = _get_z(best_ssl_embs, ep_j)
                v = linear_cka(zi, zj, n_sub)
                ssl_epoch_cka[i, j] = v
                ssl_epoch_cka[j, i] = v

    fig, ax = plt.subplots(figsize=(6, 5))
    ep_labels = [f"ep{e}" for e in ssl_epochs]
    im = _heatmap(ax, ssl_epoch_cka, ep_labels, ep_labels,
                  f"SSL v2 best trial ({best_ssl_tid[:8]})\nval_loss={best_ssl_metric:.2f} — epoch × epoch CKA")
    fig.colorbar(im, ax=ax, label="linear CKA")
    plt.tight_layout()
    out = output_dir / "cka_ssl_v2_best_epoch_grid.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")

    # ── Plot 2: distc best trial — epoch × epoch self-CKA ───────────────────
    print("[Plot 2] distc best trial — epoch × epoch CKA ...")
    best_dc_tid, _, best_dc_metric, best_dc_embs = distc_trials[0]
    dc_epochs = sorted(best_dc_embs.keys())
    n_dc_ep = len(dc_epochs)
    dc_epoch_cka = np.zeros((n_dc_ep, n_dc_ep))
    for i, ep_i in enumerate(dc_epochs):
        for j, ep_j in enumerate(dc_epochs):
            if i <= j:
                zi = _get_z(best_dc_embs, ep_i)
                zj = _get_z(best_dc_embs, ep_j)
                v = linear_cka(zi, zj, n_sub)
                dc_epoch_cka[i, j] = v
                dc_epoch_cka[j, i] = v

    fig, ax = plt.subplots(figsize=(7, 6))
    ep_labels_dc = [f"ep{e}" for e in dc_epochs]
    im = _heatmap(ax, dc_epoch_cka, ep_labels_dc, ep_labels_dc,
                  f"distc best trial ({best_dc_tid[:8]})\nspatial_corr={best_dc_metric:.4f} — epoch × epoch CKA")
    fig.colorbar(im, ax=ax, label="linear CKA")
    plt.tight_layout()
    out = output_dir / "cka_distc_best_epoch_grid.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")

    # ── Plot 3: Cross-mode top-10 × top-10 CKA (last saved epoch each) ───────
    print("[Plot 3] Cross-mode — top-10 ssl_v2 × top-10 distc (last saved epoch each) ...")
    n_ssl = len(ssl_trials)
    n_dc  = len(distc_trials)
    cross_cka = np.zeros((n_ssl, n_dc))
    ssl_row_labels  = []
    dc_col_labels   = []

    for tid, _, metric, embs in ssl_trials:
        last_ep = max(embs.keys())
        ssl_row_labels.append(f"{tid[:8]}\nvl={metric:.1f}\nep{last_ep}")

    for tid, _, metric, embs in distc_trials:
        last_ep = max(embs.keys())
        dc_col_labels.append(f"{tid[:8]}\nsc={metric:.3f}\nep{last_ep}")

    for i, (tid_s, _, ms, embs_s) in enumerate(ssl_trials):
        last_ep_s = max(embs_s.keys())
        for j, (tid_d, _, md, embs_d) in enumerate(distc_trials):
            last_ep_d = max(embs_d.keys())
            Xs, Xd = _get_z_aligned(embs_s, last_ep_s, embs_d, last_ep_d,
                                    label_a=f"ssl_v2_{tid_s[:8]}",
                                    label_b=f"distc_{tid_d[:8]}")
            cross_cka[i, j] = linear_cka(Xs, Xd, n_sub)
        print(f"  ssl_v2 trial {i+1}/{n_ssl} done")

    fig, ax = plt.subplots(figsize=(max(8, n_dc * 0.9 + 2), max(6, n_ssl * 0.8 + 2)))
    im = _heatmap(ax, cross_cka, dc_col_labels, ssl_row_labels,
                  "Cross-mode CKA: ssl_v2 top-10 (rows) × distc top-10 (cols)\n(last saved epoch per trial)",
                  annot=True)
    ax.set_xlabel("distc trials", fontsize=9)
    ax.set_ylabel("ssl_v2 trials", fontsize=9)
    fig.colorbar(im, ax=ax, label="linear CKA")
    plt.tight_layout()
    out = output_dir / "cka_cross_mode_top10.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")

    # ── Plot 4: Best trial each mode — all epochs × all epochs ──────────────
    print("[Plot 4] Cross-mode epoch grid — ssl_v2 best × distc best (all epochs) ...")
    # Rows: ssl_v2 epochs, Cols: distc epochs
    cross_ep_cka = np.zeros((n_ssl_ep, n_dc_ep))
    for i, ep_s in enumerate(ssl_epochs):
        for j, ep_d in enumerate(dc_epochs):
            Xs, Xd = _get_z_aligned(best_ssl_embs, ep_s, best_dc_embs, ep_d,
                                    label_a=f"ssl_v2_{best_ssl_tid[:8]}",
                                    label_b=f"distc_{best_dc_tid[:8]}")
            cross_ep_cka[i, j] = linear_cka(Xs, Xd, n_sub)

    fig, ax = plt.subplots(figsize=(max(7, n_dc_ep * 0.9 + 2), max(5, n_ssl_ep * 0.8 + 2)))
    im = _heatmap(ax, cross_ep_cka, ep_labels_dc, ep_labels,
                  f"Cross-mode epoch CKA\n"
                  f"ssl_v2 best ({best_ssl_tid[:8]}) rows × distc best ({best_dc_tid[:8]}) cols",
                  annot=True)
    ax.set_xlabel("distc epochs", fontsize=9)
    ax.set_ylabel("ssl_v2 epochs", fontsize=9)
    fig.colorbar(im, ax=ax, label="linear CKA")
    plt.tight_layout()
    out = output_dir / "cka_cross_mode_epoch_grid.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")

    # ── Plot 5: Within ssl_v2 ────────────────────────────────────────────────
    print("[Plot 5] Within ssl_v2 — top-10 trial × trial CKA ...")
    _plot_within_trial(ssl_trials,  "ssl_v2", "val_loss",   "vl={:.1f}", "w2v2_ssl_v2")

    # ── Plot 6: Within distc ─────────────────────────────────────────────────
    print("[Plot 6] Within distc — top-10 trial × trial CKA ...")
    _plot_within_trial(distc_trials, "distc", "spatial_corr", "sc={:.3f}", "w2v2_distc")

    # ── Plot 7: ssl_v3 best trial — epoch × epoch self-CKA ──────────────────
    if sslv3_trials:
        print("\n[Plot 7] SSL v3 best trial — epoch × epoch CKA ...")
        best_v3_tid, _, best_v3_metric, best_v3_embs = sslv3_trials[0]
        v3_epochs = sorted(best_v3_embs.keys())
        n_v3_ep = len(v3_epochs)
        v3_epoch_cka = np.zeros((n_v3_ep, n_v3_ep))
        for i, ep_i in enumerate(v3_epochs):
            for j, ep_j in enumerate(v3_epochs):
                if i <= j:
                    zi = _get_z(best_v3_embs, ep_i)
                    zj = _get_z(best_v3_embs, ep_j)
                    v = linear_cka(zi, zj, n_sub)
                    v3_epoch_cka[i, j] = v
                    v3_epoch_cka[j, i] = v
        fig, ax = plt.subplots(figsize=(6, 5))
        ep_labels_v3 = [f"ep{e}" for e in v3_epochs]
        im = _heatmap(ax, v3_epoch_cka, ep_labels_v3, ep_labels_v3,
                      f"SSL v3 best trial ({best_v3_tid[:8]})\nval_loss={best_v3_metric:.2f} — epoch × epoch CKA")
        fig.colorbar(im, ax=ax, label="linear CKA")
        plt.tight_layout()
        out = output_dir / "cka_ssl_v3_best_epoch_grid.png"
        fig.savefig(str(out), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")

    # ── w2v2 ssl_v3 block ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("w2v2 ssl_v3 analysis block")
    print("="*60)
    _plot_within_trial(sslv3_trials,   "ssl_v3",   "val_loss",   "vl={:.2f}",   "w2v2_ssl_v3")
    _plot_cross_top10 (sslv3_trials,   "w2v2_ssl_v3", distc_trials,    "w2v2_distc",    "w2v2_sslv3_vs_distc")
    _plot_cross_top10 (sslv3_trials,   "w2v2_ssl_v3", distpred_trials, "w2v2_distpred", "w2v2_sslv3_vs_distpred")
    _plot_epoch_grid  (sslv3_trials,   "w2v2_ssl_v3", distc_trials,    "w2v2_distc",    "w2v2_sslv3_vs_distc")
    _plot_epoch_grid  (sslv3_trials,   "w2v2_ssl_v3", distpred_trials, "w2v2_distpred", "w2v2_sslv3_vs_distpred")

    # ── Pretrained baseline block ─────────────────────────────────────────────
    if pretrained_trials:
        print("\n" + "="*60)
        print("Frozen pretrained wav2vec2-base baseline CKA")
        print("="*60)
        _plot_epoch_grid(pretrained_trials, "w2v2_pretrained", ssl_trials,      "w2v2_ssl_v2",   "pretrained_vs_sslv2")
        _plot_epoch_grid(pretrained_trials, "w2v2_pretrained", sslv3_trials,    "w2v2_ssl_v3",   "pretrained_vs_sslv3")
        _plot_epoch_grid(pretrained_trials, "w2v2_pretrained", distc_trials,    "w2v2_distc",    "pretrained_vs_distc")
        _plot_epoch_grid(pretrained_trials, "w2v2_pretrained", distpred_trials, "w2v2_distpred", "pretrained_vs_distpred")

    # ── distc_vl block: spatial_corr-tuned vs val_loss-tuned comparison ─────
    if distc_vl_trials or distc_trials:
        print("\n" + "="*60)
        print("w2v2 distc_vl analysis block")
        print("="*60)
        _plot_self_epoch  (distc_vl_trials,  "distc_vl",  "val_loss",     "w2v2_distc_vl")
        _plot_within_trial(distc_vl_trials,  "distc_vl",  "val_loss",     "vl={:.4f}",   "w2v2_distc_vl")
        _plot_cross_top10 (distc_trials,     "w2v2_distc",    distc_vl_trials, "w2v2_distc_vl", "w2v2_distc_vs_distc_vl")
        _plot_epoch_grid  (distc_trials,     "w2v2_distc",    distc_vl_trials, "w2v2_distc_vl", "w2v2_distc_vs_distc_vl")

    # ── distpred_vl block: spatial_corr-tuned vs val_loss-tuned comparison ───
    if distpred_vl_trials or distpred_trials:
        print("\n" + "="*60)
        print("w2v2 distpred_vl analysis block")
        print("="*60)
        _plot_self_epoch  (distpred_vl_trials,  "distpred_vl",  "val_loss",     "w2v2_distpred_vl")
        _plot_within_trial(distpred_vl_trials,  "distpred_vl",  "val_loss",     "vl={:.4f}",   "w2v2_distpred_vl")
        _plot_cross_top10 (distpred_trials,     "w2v2_distpred",    distpred_vl_trials, "w2v2_distpred_vl", "w2v2_distpred_vs_distpred_vl")
        _plot_epoch_grid  (distpred_trials,     "w2v2_distpred",    distpred_vl_trials, "w2v2_distpred_vl", "w2v2_distpred_vs_distpred_vl")

    # ── ws5k block (only runs if embeddings were saved) ──────────────────────
    ws5k_ssl_trials     = all_mode_trials.get("ws5k_ssl", [])
    ws5k_distc_trials   = all_mode_trials.get("ws5k_distc", [])
    ws5k_distpred_trials = all_mode_trials.get("ws5k_distpred", [])

    if ws5k_ssl_trials or ws5k_distc_trials or ws5k_distpred_trials:
        print("\n" + "="*60)
        print("ws5k analysis block")
        print("="*60)
        _plot_self_epoch  (ws5k_ssl_trials,     "ws5k_ssl",     "val_loss",     "ws5k_ssl")
        _plot_within_trial(ws5k_ssl_trials,     "ws5k_ssl",     "val_loss",     "vl={:.2f}",   "ws5k_ssl")
        _plot_within_trial(ws5k_distc_trials,   "ws5k_distc",   "spatial_corr", "sc={:.4f}",   "ws5k_distc")
        _plot_within_trial(ws5k_distpred_trials,"ws5k_distpred","spatial_corr", "sc={:.4f}",   "ws5k_distpred")
        _plot_cross_top10 (ws5k_ssl_trials,     "ws5k_ssl",     ws5k_distc_trials,    "ws5k_distc",    "ws5k_ssl_vs_distc")
        _plot_cross_top10 (ws5k_ssl_trials,     "ws5k_ssl",     ws5k_distpred_trials, "ws5k_distpred", "ws5k_ssl_vs_distpred")
        _plot_epoch_grid  (ws5k_ssl_trials,     "ws5k_ssl",     ws5k_distc_trials,    "ws5k_distc",    "ws5k_ssl_vs_distc")
        _plot_epoch_grid  (ws5k_ssl_trials,     "ws5k_ssl",     ws5k_distpred_trials, "ws5k_distpred", "ws5k_ssl_vs_distpred")
    else:
        print("\n[ws5k] No embeddings found — skipping ws5k analysis block.")
        print("       Run embedding extraction for ws5k top-10 trials to enable these plots.")

    # ── Plot 8: All-mode pairwise CKA (best trial, last epoch each) ──────────
    print(f"\n[Plot 8] {len(ALL_MODES_CFG)}-mode pairwise CKA (best trial, last epoch each) ...")
    # Store (name, tid, metric, embs_dict, epoch) so we can use _get_z_aligned
    # for cross-mode pairs (different trial files may have different sample order).
    modes = []
    for label, trials in all_mode_trials.items():
        if not trials:
            continue
        tid, _, m, embs = trials[0]
        ep = max(embs.keys())
        modes.append((label, tid, m, embs, ep))

    n_modes = len(modes)
    pairwise_cka = np.zeros((n_modes, n_modes))
    mode_labels = [f"{name}\n{tid[:8]}" for name, tid, _, _, _ in modes]
    for i, (name_i, tid_i, _, embs_i, ep_i) in enumerate(modes):
        for j, (name_j, tid_j, _, embs_j, ep_j) in enumerate(modes):
            if i <= j:
                if i == j:
                    # Diagonal: self-similarity is always 1.0
                    pairwise_cka[i, j] = 1.0
                else:
                    # Cross-mode: use label-aligned helper to catch ordering issues
                    try:
                        zi, zj = _get_z_aligned(
                            embs_i, ep_i, embs_j, ep_j,
                            label_a=f"{name_i}_{tid_i[:8]}",
                            label_b=f"{name_j}_{tid_j[:8]}")
                        v = linear_cka(zi, zj, n_sub)
                    except ValueError as e:
                        print(f"  [WARN] Skipping ({name_i},{name_j}): {e}")
                        v = float("nan")
                    pairwise_cka[i, j] = v
                pairwise_cka[j, i] = pairwise_cka[i, j]

    sz = max(7, n_modes * 0.9 + 1)
    fig, ax = plt.subplots(figsize=(sz, sz * 0.85))
    im = _heatmap(ax, pairwise_cka, mode_labels, mode_labels,
                  f"{n_modes}-mode pairwise CKA\n(best trial, last epoch each)", annot=True)
    fig.colorbar(im, ax=ax, label="linear CKA")
    plt.tight_layout()
    out = output_dir / f"cka_{n_modes}mode_pairwise.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    print(f"\n{n_modes}-mode pairwise CKA matrix:")
    for i, (name_i, _, _, _, _) in enumerate(modes):
        row = "  " + name_i.ljust(10) + " | " + "  ".join(f"{pairwise_cka[i,j]:.3f}" for j in range(n_modes))
        print(row)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\nAll CKA plots saved to:", output_dir)
    print("\nSummary of cross-mode CKA (ssl_v2 last epoch vs distc last epoch):")
    print(f"  Mean  : {cross_cka.mean():.4f}")
    print(f"  Std   : {cross_cka.std():.4f}")
    print(f"  Min   : {cross_cka.min():.4f}")
    print(f"  Max   : {cross_cka.max():.4f}")
    print(f"\nCross-epoch CKA (ssl_v2 all epochs vs distc all epochs, best trial each):")
    print(f"  Mean  : {cross_ep_cka.mean():.4f}")
    print(f"  Max   : {cross_ep_cka.max():.4f}")
    print(f"  (matrix row=ssl_v2 epoch, col=distc epoch):")
    header = "         " + "  ".join([f"dc_ep{e}" for e in dc_epochs])
    print(header)
    for i, ep_s in enumerate(ssl_epochs):
        row_str = "  ".join([f"{cross_ep_cka[i,j]:.4f}" for j in range(len(dc_epochs))])
        print(f"  ssl_ep{ep_s}  {row_str}")


if __name__ == "__main__":
    main()
