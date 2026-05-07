"""IBL eval_v2_100k — per-sample scatter: ViT error vs w2v2 SSL error.

For every sample (after strict-309 filter):
  • x = w2v2 IBL 75k cd σ=500 per-sample 3D error ‖pred − true‖ (µm)
  • y = ViT rival per-sample 3D error (µm)
  • dot color = the sample's true brain region (Allen `color_hex_triplet`,
    fetched via iblatlas regions table — same colors as the CCF atlas)

Single panel; y=x diagonal so above-diagonal samples are where w2v2 wins.
Posthoc is consistent with rest of the v2 plot family
(channel-avg + depth-line for SSL; precomputed `gauss_cons_depth_regr`
for ViT). Row order is identical between SSL and ViT (verified via
true_xyz element equality), so per-sample pairing is well defined.
"""
import argparse
import os
import pickle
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "per_region_rmse_scatter"))
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--err_max", type=float, default=None,
                    help="axis cap (µm); default = global 99.5th pct")
    ap.add_argument("--max_samples", type=int, default=120000,
                    help="random subsample for plotting (cap on dot count)")
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--legend_top_n", type=int, default=15,
                    help="show top-N regions by sample count in the legend")
    ap.add_argument("--n_bins", type=int, default=40,
                    help="# x-bins for the y-centroid (mean ViT err) curve")
    ap.add_argument("--min_per_bin", type=int, default=50,
                    help="min samples per bin to draw the centroid point")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("[*] Loading iblatlas + strict 309…", flush=True)
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(res_um=25)
    import json
    with open(STRICT_309_JSON) as f:
        strict_sids = sorted(int(s) for s in json.load(f)["fine_ids"])
    strict_arr = np.array(strict_sids, dtype=np.int64)

    # sid → Allen RGB (already 0..255 from structure_tree color_hex_triplet)
    ids_arr = np.asarray(ba.regions.id)
    rgb_arr = np.asarray(ba.regions.rgb)  # shape (N, 3) uint8
    acr_arr = np.asarray(ba.regions.acronym)
    sid_to_rgb = {}
    sid_to_acr = {}
    for sid in strict_sids:
        ix = np.where(ids_arr == sid)[0]
        if len(ix) == 0:
            sid_to_rgb[sid] = np.array([200, 200, 200], dtype=np.uint8)
            sid_to_acr[sid] = f"sid{sid}"
            continue
        sid_to_rgb[sid] = rgb_arr[ix[0]].astype(np.uint8)
        sid_to_acr[sid] = str(acr_arr[ix[0]])

    print("[*] Loading SSL + ViT predictions…", flush=True)
    t0 = time.time()
    ssl_pred, ssl_true, ssl_meta, ssl_fid = load_ssl()
    vit_pred, _vit_true = load_vit(ssl_true)
    print(f"    loaded {len(ssl_pred):,} samples in {time.time()-t0:.1f}s",
          flush=True)

    # SSL posthoc (channel_consensus + depth_regression). ViT already posthoc'd.
    print("[*] Applying SSL posthoc…", flush=True)
    t0 = time.time()
    ssl_post = apply_posthoc(ssl_pred, ssl_meta)
    print(f"    {time.time()-t0:.1f}s", flush=True)

    keep = np.isin(ssl_fid, strict_arr)
    err_w2v2 = np.linalg.norm(ssl_post[keep] - ssl_true[keep], axis=1).astype(
        np.float64)
    err_vit  = np.linalg.norm(vit_pred[keep] - ssl_true[keep], axis=1).astype(
        np.float64)
    fid_keep = ssl_fid[keep]
    n_total = len(err_w2v2)
    print(f"[*] strict-309 kept = {n_total:,}", flush=True)

    # Subsample for plotting
    if args.max_samples is not None and n_total > args.max_samples:
        rng = np.random.default_rng(0)
        sel = rng.choice(n_total, size=args.max_samples, replace=False)
    else:
        sel = np.arange(n_total)
    print(f"    plotting {len(sel):,} dots", flush=True)

    # Build per-sample RGB array
    rgb_per_sample = np.zeros((len(sel), 3), dtype=np.float32)
    for i, idx in enumerate(sel):
        rgb_per_sample[i] = sid_to_rgb[int(fid_keep[idx])].astype(np.float32) / 255.0

    err_w2v2_p = err_w2v2[sel]
    err_vit_p  = err_vit[sel]

    pooled = np.concatenate([err_w2v2, err_vit])
    err_max = (args.err_max if args.err_max is not None
               else float(np.percentile(pooled, 99.5)))

    fig, ax = plt.subplots(1, 1, figsize=(10, 9))

    # Diagonal y = x
    ax.plot([0, err_max], [0, err_max], color="black", linestyle="--",
            linewidth=1.0, alpha=0.7, zorder=4, label="y = x")

    ax.scatter(err_w2v2_p, err_vit_p, c=rgb_per_sample,
               s=3.5, alpha=args.alpha, edgecolor="none",
               rasterized=True, zorder=3)

    # ── Binned y-centroid curve over the FULL data (not subsample) ──
    edges = np.linspace(0, err_max, args.n_bins + 1)
    # Light vertical bin highlighting — alternating bands for readability
    for i in range(args.n_bins):
        if i % 2 == 0:
            ax.axvspan(edges[i], edges[i + 1],
                       color=(0.0, 0.0, 0.0, 0.025), zorder=1)
    # Thin tick lines at every bin edge
    for e in edges:
        ax.axvline(e, color=(0.0, 0.0, 0.0, 0.08),
                   linewidth=0.4, zorder=1)
    bin_idx = np.digitize(err_w2v2, edges) - 1
    bin_idx = np.clip(bin_idx, 0, args.n_bins - 1)
    centroid_mean = np.full(args.n_bins, np.nan)
    centroid_med  = np.full(args.n_bins, np.nan)
    centroid_q25  = np.full(args.n_bins, np.nan)
    centroid_q75  = np.full(args.n_bins, np.nan)
    centroid_n    = np.zeros(args.n_bins, dtype=np.int64)
    for b in range(args.n_bins):
        m = (bin_idx == b)
        n = int(m.sum())
        centroid_n[b] = n
        if n >= args.min_per_bin:
            ys = err_vit[m]
            centroid_mean[b] = float(ys.mean())
            centroid_med[b]  = float(np.median(ys))
            centroid_q25[b]  = float(np.quantile(ys, 0.25))
            centroid_q75[b]  = float(np.quantile(ys, 0.75))
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    valid = ~np.isnan(centroid_mean)
    if valid.any():
        # IQR band (25–75th percentile of ViT err per w2v2-err bin)
        ax.fill_between(bin_centers[valid],
                        centroid_q25[valid], centroid_q75[valid],
                        color="black", alpha=0.10, zorder=4,
                        label="ViT err  IQR (25–75%) per w2v2-err bin")
        # Mean centroid line
        ax.plot(bin_centers[valid], centroid_mean[valid],
                color="black", linewidth=2.4, zorder=6,
                label="ViT err  mean per w2v2-err bin")
        # Median centroid line (dotted)
        ax.plot(bin_centers[valid], centroid_med[valid],
                color="black", linewidth=1.4, linestyle=":", zorder=6,
                label="ViT err  median per w2v2-err bin")
        # Mean dots scaled by sqrt(n) for "evidence weight"
        sizes = 6 + 30 * np.sqrt(centroid_n[valid] / max(centroid_n.max(), 1))
        ax.scatter(bin_centers[valid], centroid_mean[valid],
                   s=sizes, color="white", edgecolor="black",
                   linewidth=0.8, zorder=7)

    ax.set_xlim(0, err_max)
    ax.set_ylim(0, err_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("w2v2 IBL 75k cd σ=500  per-sample 3D error (µm)",
                  fontsize=11)
    ax.set_ylabel("ViT rival  per-sample 3D error (µm)", fontsize=11)
    ax.grid(True, alpha=0.25)

    # Win-rate annotations
    n_w2v2_better = int(np.sum(err_w2v2 < err_vit))
    pct_w2v2 = 100.0 * n_w2v2_better / n_total
    ax.text(0.02, 0.98,
            f"N = {n_total:,} samples (309 canonical fids)\n"
            f"w2v2 < ViT on {pct_w2v2:.1f}%  "
            f"(median: w2v2={np.median(err_w2v2):.0f}µm, "
            f"ViT={np.median(err_vit):.0f}µm)\n"
            f"each dot = one sample, colored by Allen region "
            f"(structure_tree color_hex_triplet)",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=9,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.6",
                      pad=0.4))

    # Legend: top-N regions by sample count, one swatch per region
    sids_kept, counts = np.unique(fid_keep, return_counts=True)
    order = np.argsort(-counts)[:args.legend_top_n]
    handles = []
    labels = []
    for idx in order:
        sid = int(sids_kept[idx])
        rgb = sid_to_rgb[sid].astype(np.float32) / 255.0
        handles.append(plt.Line2D([0], [0], marker='s', color='none',
                                  markerfacecolor=rgb, markeredgecolor='black',
                                  markeredgewidth=0.4, markersize=8))
        labels.append(f"{sid_to_acr[sid]}  ({counts[idx]:,})")
    region_legend = ax.legend(
        handles, labels,
        loc="lower right", fontsize=8, framealpha=0.92,
        title=f"top {args.legend_top_n} regions by # samples",
        title_fontsize=9, ncol=1)
    ax.add_artist(region_legend)
    # Curve legend (y=x diagonal, IQR band, mean / median centroid lines)
    curve_handles = [
        plt.Line2D([0], [0], color="black", linestyle="--",
                   linewidth=1.2, label="y = x"),
        plt.Rectangle((0, 0), 1, 1, facecolor="black", alpha=0.10,
                      edgecolor="none",
                      label="ViT err  IQR (25–75%) | bin"),
        plt.Line2D([0], [0], color="black", linewidth=2.4,
                   label="ViT err  mean | bin"),
        plt.Line2D([0], [0], color="black", linewidth=1.4, linestyle=":",
                   label="ViT err  median | bin"),
    ]
    ax.legend(handles=curve_handles, loc="upper right",
              fontsize=8, framealpha=0.92)

    ax.set_title(
        "IBL eval_v2_100k — per-sample 3D error: ViT vs w2v2  "
        "(channel-avg + depth-line posthoc)",
        fontsize=11)

    fig.tight_layout()
    out_png = os.path.join(args.out_dir,
                           f"scatter_w2v2_vs_vit_by_region_75k_ibl_{args.out_suffix}.png")
    fig.savefig(out_png, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out_png}")


if __name__ == "__main__":
    main()
