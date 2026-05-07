"""IBL eval_v2_100k — per-region mean error scatter: ViT vs w2v2.

Same input pipeline as plot_scatter_w2v2_vs_vit_by_region_ibl_v2.py
(SSL crossneg 75k cd σ=500 + ViT rival, strict-309 fid filter,
channel-avg + depth-line posthoc on SSL, precomputed
gauss_cons_depth_regr on ViT). Same per-sample errors are computed,
but here we aggregate to ONE dot per brain region (309) instead of
one dot per sample (~430k).

Each dot:
  • x = mean per-sample 3D error of that region's samples for w2v2
  • y = mean per-sample 3D error of that region's samples for ViT
  • color = Allen `color_hex_triplet` (via iblatlas.regions.rgb)
  • size  = scales with sqrt(sample count in that region)

The y=x diagonal partitions: above ⇒ ViT worse on that region.
We label the regions with the biggest |Δ| in either direction.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "per_region_rmse_scatter"))
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--agg", choices=["mean", "rmse", "median"],
                    default="mean",
                    help="how to aggregate per-sample errors → per-region")
    ap.add_argument("--label_top_n", type=int, default=10,
                    help="label N biggest |ViT-w2v2| outlier regions in each direction")
    ap.add_argument("--label_all", action="store_true",
                    help="label every region (small font, may overlap)")
    ap.add_argument("--err_max", type=float, default=None)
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
    acr_arr = np.asarray(ba.regions.acronym)
    sid_to_rgb = {}; sid_to_acr = {}
    for sid in strict_sids:
        ix = np.where(ids_arr == sid)[0]
        if len(ix) == 0:
            sid_to_rgb[sid] = np.array([200, 200, 200], dtype=np.uint8)
            sid_to_acr[sid] = f"sid{sid}"
            continue
        sid_to_rgb[sid] = rgb_arr[ix[0]].astype(np.uint8)
        sid_to_acr[sid] = str(acr_arr[ix[0]])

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

    # Per-region aggregation
    print(f"[*] Aggregating per-region (agg = {args.agg})…", flush=True)
    n_regions = len(strict_sids)
    w_agg = np.full(n_regions, np.nan)
    v_agg = np.full(n_regions, np.nan)
    counts = np.zeros(n_regions, dtype=np.int64)
    rgb_per_region = np.zeros((n_regions, 3), dtype=np.float32)
    acr_per_region = []
    for i, sid in enumerate(strict_sids):
        m = (fid_keep == sid)
        n = int(m.sum())
        counts[i] = n
        if n >= 1:
            ws, vs = err_w2v2[m], err_vit[m]
            if args.agg == "mean":
                w_agg[i] = ws.mean(); v_agg[i] = vs.mean()
            elif args.agg == "rmse":
                w_agg[i] = float(np.sqrt(np.mean(ws ** 2)))
                v_agg[i] = float(np.sqrt(np.mean(vs ** 2)))
            else:  # median
                w_agg[i] = float(np.median(ws))
                v_agg[i] = float(np.median(vs))
        rgb_per_region[i] = sid_to_rgb[sid].astype(np.float32) / 255.0
        acr_per_region.append(sid_to_acr[sid])

    valid = np.isfinite(w_agg) & np.isfinite(v_agg) & (counts > 0)
    n_valid = int(valid.sum())
    print(f"    {n_valid}/{n_regions} regions have ≥1 sample", flush=True)

    pooled = np.concatenate([w_agg[valid], v_agg[valid]])
    err_max = (args.err_max if args.err_max is not None
               else float(np.percentile(pooled, 99)) * 1.05)

    # Wins
    n_w_better = int((w_agg[valid] < v_agg[valid]).sum())
    pct_w = 100.0 * n_w_better / n_valid
    delta = v_agg - w_agg

    # Sizes ~ sqrt(count)
    sizes = 12 + 200 * np.sqrt(counts.astype(np.float64) /
                                max(counts.max(), 1))

    fig_size = (14, 13) if args.label_all else (10, 9)
    fig, ax = plt.subplots(1, 1, figsize=fig_size)

    # y = x diagonal
    ax.plot([0, err_max], [0, err_max], color="black", linestyle="--",
            linewidth=1.0, alpha=0.7, zorder=4, label="y = x")

    # Region dots
    ax.scatter(w_agg[valid], v_agg[valid],
               s=sizes[valid], c=rgb_per_region[valid],
               edgecolor="black", linewidth=0.4, alpha=0.92,
               zorder=5)

    # Reference: where the global means sit
    g_w = float(np.nanmean(err_w2v2))
    g_v = float(np.nanmean(err_vit))
    ax.scatter([g_w], [g_v], marker="*", s=220, color="black",
               edgecolor="white", linewidth=1.4, zorder=8,
               label=f"all-sample mean  ({g_w:.0f}, {g_v:.0f}) µm")

    # Robust regression-style fit via per-region weighted mean (Δ)
    med_d = float(np.nanmedian(delta[valid]))
    mean_d = float(np.nanmean(delta[valid]))
    # Show "y = x + median Δ" line as a soft guide
    ax.plot([0, err_max], [0 + med_d, err_max + med_d],
            color="black", linestyle=":", linewidth=1.2, alpha=0.8,
            zorder=4,
            label=f"y = x + median Δ  ({med_d:+.0f} µm)")

    # Label regions
    valid_idx = np.where(valid)[0]
    if args.label_all:
        # Every region: small font, no bbox, text colored to match the
        # region's Allen swatch (with luminance clamp so very light colors
        # are still readable)
        for i in valid_idx:
            rgb = rgb_per_region[i]
            # Darken if too light (luminance > 0.65)
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            txt_rgb = rgb if lum < 0.65 else rgb * 0.55
            ax.annotate(acr_per_region[i],
                        xy=(w_agg[i], v_agg[i]),
                        xytext=(3, 2), textcoords="offset points",
                        fontsize=4.8, color=tuple(txt_rgb),
                        alpha=0.95, zorder=9, fontweight="bold")
    else:
        # Just biggest outliers in each direction
        delta_v = delta[valid_idx]
        order = np.argsort(delta_v)
        pick_top = order[-args.label_top_n:][::-1]    # ViT much worse
        pick_bot = order[: args.label_top_n]          # w2v2 much worse
        label_set = set(valid_idx[pick_top].tolist() +
                         valid_idx[pick_bot].tolist())
        for i in label_set:
            ax.annotate(acr_per_region[i],
                        xy=(w_agg[i], v_agg[i]),
                        xytext=(5, 5), textcoords="offset points",
                        fontsize=7.5, color="black",
                        bbox=dict(facecolor="white", alpha=0.65,
                                  edgecolor="none", pad=0.25),
                        zorder=9)

    # Tinted "wins" regions
    ax.fill_between([0, err_max], [0, err_max], [err_max, err_max],
                    facecolor=W2V2_COLOR, alpha=0.04, zorder=1)
    ax.fill_between([0, err_max], [0, 0], [0, err_max],
                    facecolor=VIT_COLOR, alpha=0.04, zorder=1)
    ax.text(err_max * 0.98, err_max * 0.10,
            "w2v2 better\n(below diagonal\n— wait, see legend)",
            color=W2V2_COLOR, fontsize=9, alpha=0.0)  # hidden

    # Win-rate annotation, top-left
    txt = (f"N = {n_valid} regions (of {n_regions} strict canonical fids)\n"
           f"agg per region = {args.agg}\n"
           f"w2v2 < ViT on {pct_w:.1f}% of regions  "
           f"({n_w_better}/{n_valid})\n"
           f"median Δ across regions = {med_d:+.0f} µm  "
           f"(mean {mean_d:+.0f})\n"
           f"dot size ∝ √(samples in region)")
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=9.5,
            bbox=dict(facecolor="white", alpha=0.92, edgecolor="0.6",
                      pad=0.4))

    ax.set_xlim(0, err_max)
    ax.set_ylim(0, err_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"w2v2 IBL 75k cd σ=500 — per-region {args.agg} error (µm)",
                  fontsize=11)
    ax.set_ylabel(f"ViT rival — per-region {args.agg} error (µm)",
                  fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)
    ax.set_title(
        f"IBL eval_v2_100k — per-region {args.agg} 3D error: ViT vs w2v2 "
        f"(309 strict canonical fids, Allen-colored)",
        fontsize=11)

    fig.tight_layout()
    extra = "_labeled" if args.label_all else ""
    out = os.path.join(args.out_dir,
                       f"scatter_per_region_{args.agg}_w2v2_vs_vit_75k_ibl_{args.out_suffix}{extra}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}")


if __name__ == "__main__":
    main()
