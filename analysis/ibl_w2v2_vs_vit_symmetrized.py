"""IBL eval_v2_100k — two "symmetrized" views of w2v2 vs ViT per-sample errors.

Same input pipeline as plot_scatter_w2v2_vs_vit_by_region_ibl_v2.py.

A. Bland-Altman rotation — `x = (w2v2 + ViT)/2`, `y = ViT − w2v2`.
   Standard symmetric view of paired errors: a tied/unbiased pair has cloud
   centered on y=0; a model-biased pair has cloud centered above (or below)
   y=0. We overlay y=0, median-Δ line, and ±1.96σ Bland-Altman "limits of
   agreement", plus a binned centroid curve in (mean-error → bias) space.

B. Mirror-symmetrized scatter — for every sample plot BOTH (w2v2, ViT) and
   (ViT, w2v2). The cloud is forced symmetric across y=x. Drawn behind the
   original cloud as a "what no bias would look like" reference; the
   surviving asymmetry between the two clouds is the bias signal.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _numpy_shim():
    if not hasattr(np, "_core"):
        import numpy.core as _nc
        sys.modules["numpy._core"] = _nc
        sys.modules["numpy._core.multiarray"] = getattr(_nc, "multiarray", _nc)
    elif not hasattr(np, "core"):
        import numpy._core as _nc
        sys.modules["numpy.core"] = _nc
        sys.modules["numpy.core.multiarray"] = getattr(_nc, "multiarray", _nc)


_numpy_shim()


SSL_DIR = (os.path.expandvars("${IBL_DIR}/ray_results/eval_v2/models/"
           "crossneg_75k_cd_s500_perchannel/predictions"))
VIT_NPZ = (os.path.expandvars("${RIVAL_DIR}/ray_results/atlas_experiments/"
           "<run_id>/vit_rival_xyz_hp_ibl/refine_posthoc_5fold/"
           "refined_predictions.npz"))
STRICT_309_JSON = (os.path.expandvars("${IBL_DIR}/ray_results/eval_v2/comparison/"
                   "regression/strict_309_fine_ids.json"))
VSP_POSTHOC_KEY = "gauss_cons_depth_regr"

W2V2_COLOR = "#882255"
VIT_COLOR  = "#1F78B4"


def parse_pid_channel(meta_str):
    parts = str(meta_str).split("_")
    if len(parts) < 4 or "-ch" not in parts[3]:
        return None, None
    try:
        ch = int(parts[3].split("-ch")[1])
    except (ValueError, IndexError):
        return None, None
    return f"{parts[0]}_{parts[2]}", ch


def channel_depth(ch, row_pitch_um=20.0, channels_per_row=2):
    return (ch // channels_per_row) * row_pitch_um


def channel_consensus(pred_xyz, pids, channels):
    key_to_idx = defaultdict(list)
    for i, (p, c) in enumerate(zip(pids, channels)):
        if p is None or c is None:
            continue
        key_to_idx[(p, c)].append(i)
    refined = pred_xyz.copy()
    for _, idxs in key_to_idx.items():
        idxs_arr = np.array(idxs, dtype=np.int64)
        refined[idxs_arr] = pred_xyz[idxs_arr].mean(axis=0)
    return refined


def depth_regression(pred_xyz, pids, channels):
    key_to_idx = defaultdict(list)
    for i, (p, c) in enumerate(zip(pids, channels)):
        if p is None or c is None:
            continue
        key_to_idx[(p, c)].append(i)
    probe_to_entries = defaultdict(list)
    for (pid, ch), idxs in key_to_idx.items():
        cent = pred_xyz[idxs[0]]
        d = channel_depth(ch)
        probe_to_entries[pid].append((ch, cent, d, np.array(idxs, dtype=np.int64)))
    refined = pred_xyz.copy()
    for pid, entries in probe_to_entries.items():
        if len(entries) < 3:
            continue
        depths = np.array([e[2] for e in entries], dtype=np.float64)
        cents = np.array([e[1] for e in entries], dtype=np.float64)
        if depths.max() - depths.min() < 1.0:
            continue
        A = np.column_stack([depths, np.ones(len(depths))])
        params, _, _, _ = np.linalg.lstsq(A, cents, rcond=None)
        slope, intercept = params[0], params[1]
        for _, _, d, idxs_arr in entries:
            refined[idxs_arr] = intercept + slope * d
    return refined


def apply_posthoc(pred_xyz, meta_strs):
    pids, channels = [], []
    for m in meta_strs:
        p, c = parse_pid_channel(m)
        pids.append(p)
        channels.append(c)
    return depth_regression(channel_consensus(pred_xyz, pids, channels),
                            pids, channels)


def load_ssl():
    folds = [np.load(os.path.join(SSL_DIR, f"test_fold_{f}_predictions.npz"),
                     allow_pickle=True) for f in range(5)]
    pred = np.concatenate([d["pred_xyz"] for d in folds]).astype(np.float32)
    true = np.concatenate([d["true_xyz"] for d in folds]).astype(np.float32)
    meta = np.concatenate([d["meta_str"] for d in folds])
    fid  = np.concatenate([d["fine_id"]  for d in folds]).astype(np.int64)
    return pred, true, meta, fid


def load_vit(ssl_true):
    d = np.load(VIT_NPZ, allow_pickle=True)
    pred = d[VSP_POSTHOC_KEY].astype(np.float32)
    true = d["true"].astype(np.float32)
    if not np.array_equal(true, ssl_true):
        raise SystemExit("ViT true_xyz row order differs from SSL")
    return pred, true


# ── Plot A: Bland-Altman rotation ─────────────────────────────────────────
def plot_bland_altman(out_dir, suffix, err_w2v2, err_vit, rgb_per_sample,
                      sel, n_bins=40, min_per_bin=50):
    mean_err = 0.5 * (err_w2v2 + err_vit)
    delta = err_vit - err_w2v2  # >0 = ViT worse
    n = len(delta)
    median_d = float(np.median(delta))
    mean_d   = float(np.mean(delta))
    std_d    = float(np.std(delta))

    x_max = float(np.percentile(mean_err, 99.5))
    y_lim = max(np.percentile(np.abs(delta), 99.5),
                abs(median_d) + 2 * std_d) * 1.05

    fig, ax = plt.subplots(1, 1, figsize=(11, 7))

    # Subsampled colored cloud
    ax.scatter(mean_err[sel], delta[sel], c=rgb_per_sample,
               s=3.0, alpha=0.30, edgecolor="none",
               rasterized=True, zorder=3)

    # y = 0 (no bias) reference
    ax.axhline(0, color="black", linewidth=1.2, alpha=0.85, zorder=4,
               label="y = 0  (unbiased — would be true if w2v2 = ViT in distribution)")
    # Median Δ line
    ax.axhline(median_d, color="black", linestyle="--", linewidth=1.4,
               zorder=5, label=f"median Δ = {median_d:+.0f} µm")
    ax.axhline(mean_d, color="black", linestyle=":", linewidth=1.4,
               zorder=5, label=f"mean Δ   = {mean_d:+.0f} µm")
    # Bland-Altman limits of agreement  (mean ± 1.96 σ)
    loa_hi = mean_d + 1.96 * std_d
    loa_lo = mean_d - 1.96 * std_d
    ax.axhline(loa_hi, color="0.55", linestyle="-.", linewidth=1.0,
               zorder=4, label=f"95% limits of agreement  (±{1.96*std_d:.0f} µm)")
    ax.axhline(loa_lo, color="0.55", linestyle="-.", linewidth=1.0, zorder=4)

    # Binned centroid (mean Δ per mean-err bin)
    edges = np.linspace(0, x_max, n_bins + 1)
    bin_idx = np.clip(np.digitize(mean_err, edges) - 1, 0, n_bins - 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    centroid_mean = np.full(n_bins, np.nan)
    centroid_q25  = np.full(n_bins, np.nan)
    centroid_q75  = np.full(n_bins, np.nan)
    centroid_n    = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        m = (bin_idx == b)
        c = int(m.sum())
        centroid_n[b] = c
        if c >= min_per_bin:
            centroid_mean[b] = float(delta[m].mean())
            centroid_q25[b]  = float(np.quantile(delta[m], 0.25))
            centroid_q75[b]  = float(np.quantile(delta[m], 0.75))
    valid = ~np.isnan(centroid_mean)
    if valid.any():
        ax.fill_between(bin_centers[valid],
                        centroid_q25[valid], centroid_q75[valid],
                        color="black", alpha=0.10, zorder=4,
                        label="Δ IQR per bin")
        ax.plot(bin_centers[valid], centroid_mean[valid],
                color="black", linewidth=2.4, zorder=6,
                label="mean Δ per bin")

    # Win-region tinting (ViT worse above 0, w2v2 worse below 0)
    ax.fill_between([0, x_max], 0, y_lim, facecolor=W2V2_COLOR,
                    alpha=0.04, zorder=1)
    ax.fill_between([0, x_max], -y_lim, 0, facecolor=VIT_COLOR,
                    alpha=0.04, zorder=1)
    ax.text(x_max * 0.985, y_lim * 0.92, "w2v2 wins  (ViT err > w2v2 err)",
            ha="right", va="top", color=W2V2_COLOR,
            fontweight="bold", fontsize=10,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.3))
    ax.text(x_max * 0.985, -y_lim * 0.92, "ViT wins  (w2v2 err > ViT err)",
            ha="right", va="bottom", color=VIT_COLOR,
            fontweight="bold", fontsize=10,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.3))

    ax.set_xlim(0, x_max)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel("mean per-sample 3D error  (w2v2 + ViT) / 2  (µm)",
                  fontsize=11)
    ax.set_ylabel("Δ = ViT err − w2v2 err  (µm, signed)", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92, ncol=1)
    ax.set_title(
        "Bland-Altman view (45°-rotated y=x scatter): bias vs sample difficulty",
        fontsize=11)
    fig.tight_layout()
    out = os.path.join(out_dir,
                       f"bland_altman_w2v2_vs_vit_75k_ibl_{suffix}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}")


# ── Plot B: mirror-symmetrized scatter ───────────────────────────────────
def plot_mirror_symmetrize(out_dir, suffix, err_w2v2, err_vit, rgb_per_sample,
                           sel, err_max=None):
    if err_max is None:
        err_max = float(np.percentile(
            np.concatenate([err_w2v2, err_vit]), 99.5))
    fig, ax = plt.subplots(1, 1, figsize=(10, 9))
    # Mirror cloud: swap (x, y). Drawn first so it sits behind in alpha
    ax.scatter(err_vit[sel], err_w2v2[sel], c=rgb_per_sample,
               s=3.0, alpha=0.18, edgecolor="none",
               rasterized=True, zorder=2,
               label="mirrored cloud  (ViT, w2v2)  — what no bias would look like")
    # Original cloud on top
    ax.scatter(err_w2v2[sel], err_vit[sel], c=rgb_per_sample,
               s=3.0, alpha=0.55, edgecolor="none",
               rasterized=True, zorder=3,
               label="original cloud  (w2v2, ViT)")
    ax.plot([0, err_max], [0, err_max], color="black", linestyle="--",
            linewidth=1.0, alpha=0.7, zorder=5, label="y = x")
    # Centroid: mean ViT err per w2v2-err bin (just like the v2 scatter)
    n_bins = 30
    edges = np.linspace(0, err_max, n_bins + 1)
    bin_idx = np.clip(np.digitize(err_w2v2, edges) - 1, 0, n_bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cy = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = (bin_idx == b)
        if int(m.sum()) >= 50:
            cy[b] = float(err_vit[m].mean())
    cyv = ~np.isnan(cy)
    if cyv.any():
        ax.plot(centers[cyv], cy[cyv], color="black", linewidth=2.3,
                zorder=6, label="mean ViT err | w2v2 bin (original)")
        # Mirror centroid: reflect (x,y) → (y,x)
        ax.plot(cy[cyv], centers[cyv], color="0.5", linewidth=2.0,
                linestyle="--", zorder=6,
                label="mean w2v2 err | ViT bin (mirrored)")
    ax.set_xlim(0, err_max)
    ax.set_ylim(0, err_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("first-axis error (µm)", fontsize=11)
    ax.set_ylabel("second-axis error (µm)", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
    ax.set_title(
        "Mirror-symmetrized scatter — original vs swapped (x↔y) cloud",
        fontsize=11)
    fig.tight_layout()
    out = os.path.join(out_dir,
                       f"mirror_symmetrize_w2v2_vs_vit_75k_ibl_{suffix}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "per_region_rmse_scatter"))
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--max_samples", type=int, default=120000)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("[*] Loading iblatlas + strict 309…", flush=True)
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(res_um=25)
    with open(STRICT_309_JSON) as f:
        strict_sids = sorted(int(s) for s in json.load(f)["fine_ids"])
    strict_arr = np.array(strict_sids, dtype=np.int64)

    ids_arr = np.asarray(ba.regions.id)
    rgb_arr = np.asarray(ba.regions.rgb)
    sid_to_rgb = {}
    for sid in strict_sids:
        ix = np.where(ids_arr == sid)[0]
        sid_to_rgb[sid] = (rgb_arr[ix[0]].astype(np.uint8) if len(ix)
                           else np.array([200, 200, 200], dtype=np.uint8))

    print("[*] Loading SSL + ViT…", flush=True)
    t0 = time.time()
    ssl_pred, ssl_true, ssl_meta, ssl_fid = load_ssl()
    vit_pred, _ = load_vit(ssl_true)
    print(f"    {len(ssl_pred):,} samples in {time.time()-t0:.1f}s", flush=True)

    print("[*] SSL posthoc…", flush=True)
    ssl_post = apply_posthoc(ssl_pred, ssl_meta)

    keep = np.isin(ssl_fid, strict_arr)
    err_w2v2 = np.linalg.norm(ssl_post[keep] - ssl_true[keep], axis=1).astype(
        np.float64)
    err_vit  = np.linalg.norm(vit_pred[keep] - ssl_true[keep], axis=1).astype(
        np.float64)
    fid_keep = ssl_fid[keep]
    n_total = len(err_w2v2)
    print(f"[*] strict-309 kept = {n_total:,}", flush=True)

    if args.max_samples and n_total > args.max_samples:
        rng = np.random.default_rng(0)
        sel = rng.choice(n_total, size=args.max_samples, replace=False)
    else:
        sel = np.arange(n_total)
    rgb_per_sample = np.zeros((len(sel), 3), dtype=np.float32)
    for i, idx in enumerate(sel):
        rgb_per_sample[i] = sid_to_rgb[int(fid_keep[idx])].astype(
            np.float32) / 255.0

    plot_bland_altman(args.out_dir, args.out_suffix,
                      err_w2v2, err_vit, rgb_per_sample, sel)
    plot_mirror_symmetrize(args.out_dir, args.out_suffix,
                           err_w2v2, err_vit, rgb_per_sample, sel)


if __name__ == "__main__":
    main()
