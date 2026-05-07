"""IBL eval_v2_100k — single-panel KDE of per-sample 3D errors + region rug.

Same as plot_count_vs_error_ibl_v2.py (KDE × N samples per µm, all 6
models on one axes), but with an extra strip at the bottom of the same
panel (no faceting): six rug rows, one per model, each row carrying 309
dots — one per strict-canonical brain region — placed at that region's
median per-sample error and colored by Allen division. This lets you
read both (a) cross-model error distributions and (b) which Allen
divisions sit on the long tail per model, in the same panel.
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
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde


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

MODELS = [
    {"key": "ssl_cd_s500_75k",
     "label": "w2v2 IBL 75k cd σ=500",
     "color": "#882255", "source": "ssl_ibl"},
    {"key": "anynet",
     "label": "AnyNet rival",
     "color": "#33A02C", "source": "rival", "npz": ANY_NPZ},
    {"key": "vit",
     "label": "ViT rival",
     "color": "#1F78B4", "source": "rival", "npz": VIT_NPZ},
    {"key": "histgbm_band",
     "label": "HistGBM / band power",
     "color": "#FB5607", "source": "baseline"},
    {"key": "knn_pca_psd",
     "label": "kNN-5 / PCA(50) PSD",
     "color": "#FFBE0B", "source": "baseline"},
    {"key": "knn_band",
     "label": "kNN-5 / band power",
     "color": "#8338EC", "source": "baseline"},
]
PLOT_ORDER_KDE = ["vit", "anynet", "histgbm_band", "knn_band", "knn_pca_psd",
                  "ssl_cd_s500_75k"]
RUG_ORDER = ["ssl_cd_s500_75k", "anynet", "vit",
             "histgbm_band", "knn_pca_psd", "knn_band"]

DIVISIONS = [
    ("Isocortex", "#70FF71"),
    ("OLF",       "#9AD2BD"),
    ("HPF",       "#7ED04B"),
    ("CTXsp",     "#8ADA87"),
    ("CNU",       "#98D6F9"),
    ("TH",        "#FF7080"),
    ("HY",        "#E64438"),
    ("MB",        "#FF64FF"),
    ("HB",        "#FF9B88"),
    ("CB",        "#F0F080"),
    ("OTHER",     "#CCCCCC"),
]
DIVISION_COLOR = dict(DIVISIONS)
DIVISION_ACRS = [d[0] for d in DIVISIONS]


# ── Posthoc + loaders (mirrors plot_count_vs_error_ibl_v2.py) ────────────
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


def load_ssl_ibl():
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


def load_rival(npz_path, ssl_fid, ssl_true, posthoc_key=RIVAL_POSTHOC_KEY):
    d = np.load(npz_path, allow_pickle=True)
    pred = d[posthoc_key].astype(np.float32)
    true = d["true"].astype(np.float32)
    if not np.array_equal(true, ssl_true):
        raise SystemExit("rival true_xyz row order differs from SSL")
    return pred, true, ssl_fid.copy()


def build_acr_to_sid(meta_path=IBL_META):
    m = pickle.load(open(meta_path, "rb"))
    return sorted(int(s) for s in m["fine_id_map"].keys())


def build_acr_to_sid_via_ibl(ba, sids_universe):
    out = {}
    ids_arr = np.asarray(ba.regions.id)
    acr_arr = np.asarray(ba.regions.acronym)
    for sid in sorted(int(s) for s in sids_universe):
        idxs = np.where(ids_arr == sid)[0]
        if len(idxs) == 0:
            continue
        a = str(acr_arr[idxs[0]])
        if a not in out:
            out[a] = sid
    return out


def division_for_sids(sids, ba):
    ba_acr = np.asarray(ba.regions.acronym)
    ba_ids = np.asarray(ba.regions.id)
    ba_par = np.asarray(ba.regions.parent)
    div_set = set(DIVISION_ACRS) | {"P", "MY"}

    def walk(start_idx):
        cur = start_idx
        for _ in range(30):
            ca = str(ba_acr[cur])
            if ca in div_set:
                return ca if ca in DIVISION_ACRS else "HB"
            p = ba_par[cur]
            if p is None or (isinstance(p, float) and np.isnan(p)) or p == 0:
                return "OTHER"
            nx = np.where(ba_ids == int(p))[0]
            if len(nx) == 0:
                return "OTHER"
            cur = nx[0]
        return "OTHER"

    out = {}
    for s in sids:
        idxs = np.where(ba_ids == int(s))[0]
        if len(idxs) == 0:
            out[int(s)] = "OTHER"
            continue
        out[int(s)] = walk(idxs[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "per_region_rmse_scatter"))
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--bw", type=float, default=0.20)
    ap.add_argument("--err_max", type=float, default=None)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("[*] Loading iblatlas + strict 309 canonical fids…", flush=True)
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(res_um=25)

    with open(STRICT_309_JSON) as f:
        payload = json.load(f)
    strict_sids = sorted(int(s) for s in payload["fine_ids"])
    strict_arr = np.array(strict_sids, dtype=np.int64)

    ibl_universe = build_acr_to_sid(IBL_META)
    acr_to_sid = build_acr_to_sid_via_ibl(ba, ibl_universe)
    sid_to_div = division_for_sids(strict_sids, ba)

    print("[*] Loading SSL …", flush=True)
    ssl_pred, ssl_true, ssl_meta, ssl_fid = load_ssl_ibl()

    per_model_err = {}      # full error array, strict-309 filtered
    per_model_fid = {}      # matching fid array
    overall_rmse = {}
    n_kept_dict = {}
    for m in MODELS:
        t0 = time.time()
        print(f"[*] {m['key']} …", end=" ", flush=True)
        if m["source"] == "ssl_ibl":
            pred, true, meta, fid = ssl_pred, ssl_true, ssl_meta, ssl_fid
            pred_post = apply_posthoc(pred, meta)
        elif m["source"] == "baseline":
            pred, true, meta, fid = load_baseline(m["key"], acr_to_sid)
            pred_post = apply_posthoc(pred, meta)
        elif m["source"] == "rival":
            pred_post, true, fid = load_rival(m["npz"], ssl_fid, ssl_true)
        else:
            raise SystemExit(f"unknown source: {m['source']!r}")

        keep = np.isin(fid, strict_arr)
        err = np.linalg.norm(pred_post[keep] - true[keep], axis=1).astype(
            np.float64)
        per_model_err[m["key"]] = err
        per_model_fid[m["key"]] = fid[keep]
        overall_rmse[m["key"]] = float(np.sqrt((err ** 2).mean()))
        n_kept_dict[m["key"]] = int(keep.sum())
        print(f"n_kept={int(keep.sum()):,}  median={np.median(err):.0f}  "
              f"RMSE={overall_rmse[m['key']]:.0f}  ({time.time()-t0:.1f}s)",
              flush=True)

    n_samples = max(n_kept_dict.values())

    # Per-region median per-sample error, per model
    per_model_region_median = {}
    for key, err in per_model_err.items():
        fid = per_model_fid[key]
        region_median = {}
        for sid in strict_sids:
            mask = (fid == sid)
            region_median[sid] = float(np.median(err[mask])) if mask.any() else np.nan
        per_model_region_median[key] = region_median

    pooled = np.concatenate([per_model_err[k] for k in PLOT_ORDER_KDE])
    err_max = (args.err_max if args.err_max is not None
               else float(np.percentile(pooled, 99)))
    grid = np.linspace(0, err_max, 800)

    # ── Figure: KDE on top, region rug on bottom — single panel feel ────
    fig = plt.figure(figsize=(12, 8.5))
    gs = gridspec.GridSpec(2, 1, height_ratios=[2.6, 1.0], hspace=0.05,
                           figure=fig)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    # KDE curves
    label_map = {m["key"]: m["label"] for m in MODELS}
    color_map = {m["key"]: m["color"] for m in MODELS}
    y_max = 0.0
    for key in PLOT_ORDER_KDE:
        err = per_model_err[key]
        kde = gaussian_kde(err, bw_method=args.bw)
        density = kde(grid) * len(err)
        med = float(np.median(err))
        is_ssl = (key == "ssl_cd_s500_75k")
        ax_top.fill_between(grid, density, color=color_map[key],
                            alpha=0.18 if not is_ssl else 0.28,
                            zorder=2 if not is_ssl else 4)
        ax_top.plot(grid, density, color=color_map[key],
                    linewidth=2.6 if is_ssl else 1.8,
                    alpha=0.95 if is_ssl else 0.85,
                    zorder=3 if not is_ssl else 5,
                    label=(f'{label_map[key]}  '
                           f'(median={med:.0f}, '
                           f'RMSE={overall_rmse[key]:.0f} µm)'))
        h_at_med = float(kde(np.array([med]))[0] * len(err))
        ax_top.plot([med, med], [0, h_at_med], color=color_map[key],
                    linestyle="--", linewidth=1.0, alpha=0.55, zorder=3)
        y_max = max(y_max, float(density.max()))

    ax_top.set_xlim(0, err_max)
    ax_top.set_ylim(0, y_max * 1.10)
    ax_top.set_ylabel(f"# samples per µm (KDE × N={n_samples:,})", fontsize=11)
    ax_top.grid(True, alpha=0.25)
    ax_top.legend(loc="upper right", fontsize=9, framealpha=0.92,
                  title="model curves")
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.set_title(
        "IBL eval_v2_100k — per-sample 3D error KDEs + per-region rug "
        "(colored by Allen division)", fontsize=11)

    # ── Bottom: 6 rug rows, one per model, dots at per-region median err ──
    n_models = len(RUG_ORDER)
    rng = np.random.default_rng(0)
    for i, key in enumerate(RUG_ORDER):
        y_center = (n_models - 1 - i)  # SSL on top
        meds = np.array([per_model_region_median[key][s] for s in strict_sids],
                        dtype=np.float64)
        cols = [DIVISION_COLOR.get(sid_to_div[s], "#CCCCCC")
                for s in strict_sids]
        # tiny vertical jitter so overlapping points are visible
        jitter = rng.uniform(-0.32, 0.32, size=len(strict_sids))
        ax_bot.scatter(meds, np.full_like(meds, y_center) + jitter,
                       s=10, c=cols, edgecolor="black", linewidth=0.15,
                       alpha=0.85, zorder=3)
        # row label on left
        ax_bot.text(-0.005, y_center, label_map[key],
                    transform=ax_bot.get_yaxis_transform(),
                    ha="right", va="center", fontsize=9,
                    color=color_map[key], fontweight="bold")

    ax_bot.set_xlim(0, err_max)
    ax_bot.set_ylim(-0.6, n_models - 0.4)
    ax_bot.set_yticks([])
    ax_bot.set_xlabel("per-sample 3D error ‖pred − true‖ (µm) — channel-avg + "
                      "depth-line posthoc", fontsize=11)
    ax_bot.grid(axis="x", alpha=0.20)

    # Allen division legend (top-right of bottom axes)
    handles = [plt.Line2D([0], [0], marker='o', color='none',
                          markerfacecolor=DIVISION_COLOR[d],
                          markeredgecolor='black', markeredgewidth=0.3,
                          markersize=7, label=d)
               for d in DIVISION_ACRS]
    ax_bot.legend(handles=handles, loc="upper right", fontsize=8,
                  ncol=11, frameon=False, bbox_to_anchor=(1.0, 1.18),
                  handletextpad=0.3, columnspacing=0.8)

    fig.tight_layout()
    out_png = os.path.join(args.out_dir,
                           f"count_vs_error_with_region_rug_75k_ibl_{args.out_suffix}.png")
    fig.savefig(out_png, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out_png}")


if __name__ == "__main__":
    main()
