"""IBL eval_v2_100k — single figure, 5 per-region scatter subpanels:
w2v2 vs each of {ViT, AnyNet, HistGBM/band, kNN-5/band, kNN-5/PCA(50)PSD}.

Shares x/y limits across panels for fair comparison; sixth cell holds a
compact summary table. Same per-region MAE aggregation, Allen-colored
dots, dot size ∝ √(samples in region) as the single-pair script.
"""
import argparse
import json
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


SSL_DIR_DEFAULT = (os.path.expandvars("${IBL_DIR}/ray_results/eval_v2/models/"
                   "crossneg_75k_cd_s500_perchannel/predictions"))
BASE_DIR = os.path.expandvars("${RESULTS_DIR}/Neurips_2026/baseline_ibl")
VIT_NPZ = (os.path.expandvars("${RIVAL_DIR}/ray_results/atlas_experiments/"
           "<run_id>/vit_rival_xyz_hp_ibl/refine_posthoc_5fold/"
           "refined_predictions.npz"))
ANY_NPZ = (os.path.expandvars("${RIVAL_DIR}/ray_results/atlas_experiments/"
           "<run_id>/anynet_rival_xyz_hp_ibl/refine_posthoc_5fold/"
           "refined_predictions.npz"))
STRICT_309_JSON = (os.path.expandvars("${IBL_DIR}/ray_results/eval_v2/comparison/"
                   "regression/strict_309_fine_ids.json"))
IBL_META = (os.path.expandvars("${IBL_DIR}/data/ibl/"
            "atlas_index_ibl_v2/metadata.pkl"))
RIVAL_POSTHOC_KEY = "gauss_cons_depth_regr"

OTHER_MODELS = [
    {"key": "vit",          "label": "ViT rival",
     "color": "#1F78B4", "source": "rival", "npz": VIT_NPZ},
    {"key": "anynet",       "label": "AnyNet rival",
     "color": "#33A02C", "source": "rival", "npz": ANY_NPZ},
    {"key": "histgbm_band", "label": "HistGBM / band power",
     "color": "#FB5607", "source": "baseline"},
    {"key": "knn_band",     "label": "kNN-5 / band power",
     "color": "#8338EC", "source": "baseline"},
    {"key": "knn_pca_psd",  "label": "kNN-5 / PCA(50) PSD",
     "color": "#FFBE0B", "source": "baseline"},
]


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


def load_ssl(ssl_dir):
    folds = [np.load(os.path.join(ssl_dir, f"test_fold_{f}_predictions.npz"),
                     allow_pickle=True) for f in range(5)]
    pred = np.concatenate([d["pred_xyz"] for d in folds]).astype(np.float32)
    true = np.concatenate([d["true_xyz"] for d in folds]).astype(np.float32)
    meta = np.concatenate([d["meta_str"] for d in folds])
    fid  = np.concatenate([d["fine_id"]  for d in folds]).astype(np.int64)
    return pred, true, meta, fid


def load_baseline(name, acr_to_sid):
    p = os.path.join(BASE_DIR, f"preds_{name}_ibl.npz")
    d = np.load(p, allow_pickle=True)
    pred = d["preds"].astype(np.float32)
    true = d["true"].astype(np.float32)
    meta = d["meta_str"]
    fid = np.array([acr_to_sid.get(str(m).rsplit("_", 1)[-1], 0) for m in meta],
                   dtype=np.int64)
    return pred, true, meta, fid


def load_rival(npz_path, ssl_true):
    d = np.load(npz_path, allow_pickle=True)
    pred = d[RIVAL_POSTHOC_KEY].astype(np.float32)
    true = d["true"].astype(np.float32)
    if not np.array_equal(true, ssl_true):
        raise SystemExit(f"rival true_xyz row order differs from SSL: {npz_path}")
    return pred, true


def build_acr_to_sid_via_ibl(ba):
    m = pickle.load(open(IBL_META, "rb"))
    sids_universe = sorted(int(s) for s in m["fine_id_map"].keys())
    out = {}
    ids_arr = np.asarray(ba.regions.id)
    acr_arr = np.asarray(ba.regions.acronym)
    for sid in sids_universe:
        ix = np.where(ids_arr == sid)[0]
        if len(ix) == 0:
            continue
        a = str(acr_arr[ix[0]])
        if a not in out:
            out[a] = sid
    return out


def aggregate_per_region(err, fid_keep, strict_sids, agg):
    n = len(strict_sids)
    out = np.full(n, np.nan)
    for i, sid in enumerate(strict_sids):
        m = (fid_keep == sid)
        if not m.any():
            continue
        e = err[m]
        if agg == "mean":
            out[i] = float(e.mean())
        elif agg == "rmse":
            out[i] = float(np.sqrt(np.mean(e ** 2)))
        else:
            out[i] = float(np.median(e))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "per_region_rmse_scatter"))
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--agg", choices=["mean", "rmse", "median"],
                    default="mean")
    ap.add_argument("--label_top_n", type=int, default=5,
                    help="per panel, label top-N |Δ| outliers in each direction")
    ap.add_argument("--label_all", action="store_true",
                    help="label every region (small font, expect overlap)")
    ap.add_argument("--ssl_dir", default=SSL_DIR_DEFAULT,
                    help="SSL prediction folder (test_fold_*_predictions.npz)")
    ap.add_argument("--scale_label", default="75k",
                    help="appears in titles + filename suffix")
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
        sid_to_rgb[sid] = (rgb_arr[ix[0]].astype(np.uint8) if len(ix)
                           else np.array([200, 200, 200], dtype=np.uint8))
        sid_to_acr[sid] = (str(acr_arr[ix[0]]) if len(ix) else f"sid{sid}")
    rgb_per_region = np.zeros((len(strict_sids), 3), dtype=np.float32)
    for i, sid in enumerate(strict_sids):
        rgb_per_region[i] = sid_to_rgb[sid].astype(np.float32) / 255.0
    acr_per_region = [sid_to_acr[s] for s in strict_sids]

    acr_to_sid = build_acr_to_sid_via_ibl(ba)

    print(f"[*] Loading SSL ({args.scale_label}) + posthoc…", flush=True)
    t0 = time.time()
    ssl_pred, ssl_true, ssl_meta, ssl_fid = load_ssl(args.ssl_dir)
    ssl_post = apply_posthoc(ssl_pred, ssl_meta)
    keep = np.isin(ssl_fid, strict_arr)
    err_w2v2 = np.linalg.norm(ssl_post[keep] - ssl_true[keep], axis=1).astype(
        np.float64)
    fid_keep = ssl_fid[keep]
    counts = np.zeros(len(strict_sids), dtype=np.int64)
    for i, sid in enumerate(strict_sids):
        counts[i] = int((fid_keep == sid).sum())
    w_agg = aggregate_per_region(err_w2v2, fid_keep, strict_sids, args.agg)
    print(f"    {time.time()-t0:.1f}s", flush=True)

    # Compute o_agg + per-sample err for each "other" model
    panels = []
    for m in OTHER_MODELS:
        t0 = time.time()
        if m["source"] == "rival":
            o_pred, _ = load_rival(m["npz"], ssl_true)
            err_o = np.linalg.norm(o_pred[keep] - ssl_true[keep],
                                   axis=1).astype(np.float64)
            fid_o = fid_keep
        else:
            pred, true, meta, fid = load_baseline(m["key"], acr_to_sid)
            pred_post = apply_posthoc(pred, meta)
            keep_o = np.isin(fid, strict_arr)
            err_o = np.linalg.norm(pred_post[keep_o] - true[keep_o],
                                   axis=1).astype(np.float64)
            fid_o = fid[keep_o]
        o_agg = aggregate_per_region(err_o, fid_o, strict_sids, args.agg)
        panels.append({
            "key": m["key"], "label": m["label"], "color": m["color"],
            "o_agg": o_agg, "err_all": err_o,
        })
        print(f"[*] {m['key']}  done ({time.time()-t0:.1f}s)", flush=True)

    # ── Shared axis limits (99th pct over all panels) ────────────────────
    pooled = [w_agg]
    for p in panels:
        pooled.append(p["o_agg"])
    pooled_flat = np.concatenate([np.asarray(a)[np.isfinite(a)] for a in pooled])
    err_max = float(np.percentile(pooled_flat, 99)) * 1.05

    # ── Figure: 2×3, 5 panels + summary table ────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(20, 13.5))
    axes = axes.flatten()

    # IBL eval set is class-balanced (≤ 1.3× count spread across 309
    # regions), so size encoding has nothing to convey. Use a uniform,
    # smaller dot size for less visual clutter.
    sizes = np.full(len(counts), 22.0, dtype=np.float64)
    valid_global = (counts > 0) & np.isfinite(w_agg)

    summary_rows = []
    for ax, p in zip(axes[:5], panels):
        valid = valid_global & np.isfinite(p["o_agg"])
        n_valid = int(valid.sum())
        delta = p["o_agg"] - w_agg
        n_w_better = int((w_agg[valid] < p["o_agg"][valid]).sum())
        pct_w = 100.0 * n_w_better / n_valid
        med_d = float(np.nanmedian(delta[valid]))
        mean_d = float(np.nanmean(delta[valid]))

        ax.plot([0, err_max], [0, err_max], color="black", linestyle="--",
                linewidth=1.0, alpha=0.7, zorder=4)
        ax.plot([0, err_max], [0 + med_d, err_max + med_d],
                color="black", linestyle=":", linewidth=1.0, alpha=0.8,
                zorder=4)

        ax.scatter(w_agg[valid], p["o_agg"][valid],
                   s=sizes[valid],
                   c=rgb_per_region[valid],
                   edgecolor="black", linewidth=0.3, alpha=0.92, zorder=5)

        # All-sample mean star
        g_w = float(np.nanmean(err_w2v2))
        g_o = float(np.nanmean(p["err_all"]))
        ax.scatter([g_w], [g_o], marker="*", s=160, color="black",
                   edgecolor="white", linewidth=1.2, zorder=8)

        # Outlier labels
        valid_idx = np.where(valid)[0]
        if args.label_all:
            for i in valid_idx:
                rgb = rgb_per_region[i]
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                txt_rgb = rgb if lum < 0.65 else rgb * 0.55
                ax.annotate(acr_per_region[i],
                            xy=(w_agg[i], p["o_agg"][i]),
                            xytext=(2, 1), textcoords="offset points",
                            fontsize=4.0, color=tuple(txt_rgb),
                            alpha=0.9, zorder=9, fontweight="bold")
        else:
            delta_v = delta[valid_idx]
            order = np.argsort(delta_v)
            top = order[-args.label_top_n:][::-1]
            bot = order[: args.label_top_n]
            for i in set(valid_idx[top].tolist() + valid_idx[bot].tolist()):
                ax.annotate(acr_per_region[i],
                            xy=(w_agg[i], p["o_agg"][i]),
                            xytext=(4, 4), textcoords="offset points",
                            fontsize=6.5, color="black",
                            bbox=dict(facecolor="white", alpha=0.6,
                                      edgecolor="none", pad=0.2),
                            zorder=9)

        # Per-panel stats
        ax.text(0.025, 0.975,
                f"w2v2 < other: {pct_w:.1f}%  ({n_w_better}/{n_valid})\n"
                f"median Δ = {med_d:+.0f} µm  (mean {mean_d:+.0f})",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=8.5,
                bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.6",
                          pad=0.3))

        ax.set_xlim(0, err_max)
        ax.set_ylim(0, err_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"w2v2 {args.scale_label} — per-region {args.agg} (µm)",
                      fontsize=9)
        ax.set_ylabel(f"{p['label']} — per-region {args.agg} (µm)",
                      fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.25)
        ax.set_title(f"w2v2  vs  {p['label']}", fontsize=10,
                     color=p["color"], fontweight="bold")

        summary_rows.append({
            "label": p["label"], "color": p["color"],
            "pct_w": pct_w, "med_d": med_d, "mean_d": mean_d,
            "global_w2v2": g_w, "global_other": g_o,
        })

    # Drop the dot-size legend hint from the previous run since size is now
    # uniform — handled inline.

    # ── 6th panel: summary table ────────────────────────────────────────
    ax_sum = axes[5]
    ax_sum.axis("off")
    table_rows = [["model", "% regions w2v2 wins", "median Δ (µm)",
                    "mean Δ (µm)", "all-sample mean (w2v2 / other)"]]
    for r in summary_rows:
        table_rows.append([
            r["label"],
            f"{r['pct_w']:.1f}%",
            f"{r['med_d']:+.0f}",
            f"{r['mean_d']:+.0f}",
            f"{r['global_w2v2']:.0f} / {r['global_other']:.0f}",
        ])
    tbl = ax_sum.table(cellText=table_rows, loc="center",
                        cellLoc="center", colWidths=[0.30, 0.18, 0.13, 0.13, 0.26])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.55)
    # Color-code header row + first column to match each model's color
    for c in range(len(table_rows[0])):
        cell = tbl[0, c]
        cell.set_facecolor("#222222")
        cell.set_text_props(color="white", fontweight="bold")
    for ri, r in enumerate(summary_rows, start=1):
        cell = tbl[ri, 0]
        cell.set_facecolor(r["color"])
        # White text on saturated backgrounds, otherwise black
        rgb_int = tuple(int(r["color"][i:i+2], 16) for i in (1, 3, 5))
        lum = 0.299 * rgb_int[0] + 0.587 * rgb_int[1] + 0.114 * rgb_int[2]
        cell.set_text_props(
            color="white" if lum < 130 else "black",
            fontweight="bold")
    ax_sum.set_title("Summary across all 5 pairings", fontsize=10,
                     fontweight="bold", pad=10)

    fig.suptitle(
        f"IBL eval_v2_100k — per-region {args.agg} 3D error  "
        f"(w2v2 IBL {args.scale_label} cd σ=500 vs each rival, 309 strict canonical fids)",
        fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    extra = "_labeled" if args.label_all else ""
    out = os.path.join(args.out_dir,
                       f"panel_per_region_{args.agg}_w2v2_vs_all_{args.scale_label}_ibl_{args.out_suffix}{extra}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}")


if __name__ == "__main__":
    main()
