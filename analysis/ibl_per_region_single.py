"""IBL eval_v2_100k — per-region mean error scatter: w2v2 vs each of the
other 5 models (5 PNGs).

Same posthoc + strict-309 filter as plot_per_region_avg_w2v2_vs_vit_ibl_v2.py.
For each "other" model:
  • compute per-sample 3D errors (channel_consensus + depth_regression for
    SSL/baselines; precomputed gauss_cons_depth_regr for rival ViT/AnyNet)
  • aggregate per region (mean / rmse / median, default mean)
  • plot 309 dots, x = w2v2 per-region agg, y = other-model per-region agg
  • Allen-color dots; size ∝ √(samples in region)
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

W2V2_COLOR = "#882255"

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


def load_ssl():
    folds = [np.load(os.path.join(SSL_DIR, f"test_fold_{f}_predictions.npz"),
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
    import pickle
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


def plot_one(out_dir, suffix, agg, w_agg, o_agg, counts, rgb_per_region,
             acr_per_region, label_all,
             other_label, other_color, err_w2v2_all, err_other_all,
             label_top_n=10):
    valid = np.isfinite(w_agg) & np.isfinite(o_agg) & (counts > 0)
    n_valid = int(valid.sum())
    pooled = np.concatenate([w_agg[valid], o_agg[valid]])
    err_max = float(np.percentile(pooled, 99)) * 1.05

    n_w_better = int((w_agg[valid] < o_agg[valid]).sum())
    pct_w = 100.0 * n_w_better / n_valid
    delta = o_agg - w_agg
    med_d = float(np.nanmedian(delta[valid]))
    mean_d = float(np.nanmean(delta[valid]))

    sizes = 12 + 200 * np.sqrt(counts.astype(np.float64) /
                                max(counts.max(), 1))

    fig_size = (14, 13) if label_all else (10, 9)
    fig, ax = plt.subplots(1, 1, figsize=fig_size)

    ax.plot([0, err_max], [0, err_max], color="black", linestyle="--",
            linewidth=1.0, alpha=0.7, zorder=4, label="y = x")

    ax.scatter(w_agg[valid], o_agg[valid],
               s=sizes[valid], c=rgb_per_region[valid],
               edgecolor="black", linewidth=0.4, alpha=0.92, zorder=5)

    g_w = float(np.nanmean(err_w2v2_all))
    g_o = float(np.nanmean(err_other_all))
    ax.scatter([g_w], [g_o], marker="*", s=220, color="black",
               edgecolor="white", linewidth=1.4, zorder=8,
               label=f"all-sample mean  ({g_w:.0f}, {g_o:.0f}) µm")

    ax.plot([0, err_max], [0 + med_d, err_max + med_d],
            color="black", linestyle=":", linewidth=1.2, alpha=0.8,
            zorder=4,
            label=f"y = x + median Δ  ({med_d:+.0f} µm)")

    valid_idx = np.where(valid)[0]
    if label_all:
        for i in valid_idx:
            rgb = rgb_per_region[i]
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            txt_rgb = rgb if lum < 0.65 else rgb * 0.55
            ax.annotate(acr_per_region[i],
                        xy=(w_agg[i], o_agg[i]),
                        xytext=(3, 2), textcoords="offset points",
                        fontsize=4.8, color=tuple(txt_rgb),
                        alpha=0.95, zorder=9, fontweight="bold")
    else:
        delta_v = delta[valid_idx]
        order = np.argsort(delta_v)
        pick_top = order[-label_top_n:][::-1]
        pick_bot = order[: label_top_n]
        label_set = set(valid_idx[pick_top].tolist() +
                         valid_idx[pick_bot].tolist())
        for i in label_set:
            ax.annotate(acr_per_region[i],
                        xy=(w_agg[i], o_agg[i]),
                        xytext=(5, 5), textcoords="offset points",
                        fontsize=7.5, color="black",
                        bbox=dict(facecolor="white", alpha=0.65,
                                  edgecolor="none", pad=0.25),
                        zorder=9)

    txt = (f"N = {n_valid} regions (of 309 strict canonical fids)\n"
           f"agg per region = {agg}\n"
           f"w2v2 < {other_label} on {pct_w:.1f}% of regions  "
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
    ax.set_xlabel(f"w2v2 IBL 75k cd σ=500 — per-region {agg} error (µm)",
                  fontsize=11)
    ax.set_ylabel(f"{other_label} — per-region {agg} error (µm)",
                  fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)
    ax.set_title(
        f"IBL eval_v2_100k — per-region {agg} 3D error: {other_label} vs w2v2 "
        "(309 strict canonical fids, Allen-colored)",
        fontsize=11)

    fig.tight_layout()
    extra = "_labeled" if label_all else ""
    out = os.path.join(out_dir,
                       f"scatter_per_region_{agg}_w2v2_vs_<KEY>_75k_ibl_{suffix}{extra}.png")
    return fig, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "per_region_rmse_scatter"))
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--agg", choices=["mean", "rmse", "median"],
                    default="mean")
    ap.add_argument("--label_all", action="store_true")
    ap.add_argument("--label_top_n", type=int, default=10)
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
    rgb_per_region = np.zeros((len(strict_sids), 3), dtype=np.float32)
    for i, sid in enumerate(strict_sids):
        rgb_per_region[i] = sid_to_rgb[sid].astype(np.float32) / 255.0
    acr_per_region = [sid_to_acr[s] for s in strict_sids]

    acr_to_sid = build_acr_to_sid_via_ibl(ba)

    print("[*] Loading SSL + applying posthoc once…", flush=True)
    t0 = time.time()
    ssl_pred, ssl_true, ssl_meta, ssl_fid = load_ssl()
    ssl_post = apply_posthoc(ssl_pred, ssl_meta)
    keep = np.isin(ssl_fid, strict_arr)
    err_w2v2 = np.linalg.norm(ssl_post[keep] - ssl_true[keep], axis=1).astype(
        np.float64)
    fid_keep = ssl_fid[keep]
    counts = np.zeros(len(strict_sids), dtype=np.int64)
    for i, sid in enumerate(strict_sids):
        counts[i] = int((fid_keep == sid).sum())
    w_agg = aggregate_per_region(err_w2v2, fid_keep, strict_sids, args.agg)
    print(f"    ssl loaded + posthoc + agg in {time.time()-t0:.1f}s",
          flush=True)

    for m in OTHER_MODELS:
        t0 = time.time()
        print(f"[*] {m['key']}  …", end=" ", flush=True)
        if m["source"] == "rival":
            o_pred, _ = load_rival(m["npz"], ssl_true)
            err_o = np.linalg.norm(o_pred[keep] - ssl_true[keep],
                                   axis=1).astype(np.float64)
        elif m["source"] == "baseline":
            pred, true, meta, fid = load_baseline(m["key"], acr_to_sid)
            pred_post = apply_posthoc(pred, meta)
            keep_o = np.isin(fid, strict_arr)
            # Cross-check: same n_kept as SSL
            if int(keep_o.sum()) != int(keep.sum()):
                print(f"\n    [warn] n_kept mismatch: ssl={int(keep.sum())}, "
                      f"{m['key']}={int(keep_o.sum())}")
            err_o = np.linalg.norm(pred_post[keep_o] - true[keep_o],
                                   axis=1).astype(np.float64)
            # Reorder by fid to match SSL strict-309 fid ordering: aggregate
            # uses fid alignment, not row alignment, so use fid[keep_o]
            fid_o = fid[keep_o]
            o_agg = aggregate_per_region(err_o, fid_o, strict_sids, args.agg)
        else:
            raise SystemExit(f"unknown source: {m['source']!r}")

        if m["source"] == "rival":
            o_agg = aggregate_per_region(err_o, fid_keep, strict_sids,
                                          args.agg)
            err_o_all = err_o
        else:
            err_o_all = err_o

        fig, out_template = plot_one(
            args.out_dir, args.out_suffix, args.agg,
            w_agg, o_agg, counts, rgb_per_region, acr_per_region,
            args.label_all, m["label"], m["color"],
            err_w2v2, err_o_all, args.label_top_n)
        out = out_template.replace("<KEY>", m["key"])
        fig.savefig(out, dpi=240, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close(fig)
        print(f"({time.time()-t0:.1f}s)  → {out}", flush=True)


if __name__ == "__main__":
    main()
