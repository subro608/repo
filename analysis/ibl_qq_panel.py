"""IBL eval_v2_100k — single figure, 5 Q-Q subpanels:
w2v2 vs each of {ViT, AnyNet, HistGBM/band, kNN-5/band, kNN-5/PCA(50)PSD}.

Each panel: x = w2v2 error quantile, y = other-model error quantile, at
400 quantiles. y=x diagonal reference. Dots above the diagonal ⇒ other
model is worse at that quantile. Decile points labeled. Cross-model
shared axis range so panels are directly comparable.

Sixth cell holds a summary table (% of quantiles where w2v2 wins,
median quantile gap).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "per_region_rmse_scatter"))
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--ssl_dir", default=SSL_DIR_DEFAULT)
    ap.add_argument("--scale_label", default="75k")
    ap.add_argument("--n_quantiles", type=int, default=400)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("[*] Loading iblatlas + strict 309…", flush=True)
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(res_um=25)
    with open(STRICT_309_JSON) as f:
        strict_sids = sorted(int(s) for s in json.load(f)["fine_ids"])
    strict_arr = np.array(strict_sids, dtype=np.int64)
    acr_to_sid = build_acr_to_sid_via_ibl(ba)

    print(f"[*] Loading SSL ({args.scale_label}) + posthoc…", flush=True)
    t0 = time.time()
    ssl_pred, ssl_true, ssl_meta, ssl_fid = load_ssl(args.ssl_dir)
    ssl_post = apply_posthoc(ssl_pred, ssl_meta)
    keep = np.isin(ssl_fid, strict_arr)
    err_w2v2 = np.linalg.norm(ssl_post[keep] - ssl_true[keep], axis=1).astype(
        np.float64)
    print(f"    {time.time()-t0:.1f}s", flush=True)

    qs = np.linspace(0, 1, args.n_quantiles + 2)[1:-1]
    qw = np.quantile(err_w2v2, qs)

    panels = []
    for m in OTHER_MODELS:
        t0 = time.time()
        if m["source"] == "rival":
            o_pred, _ = load_rival(m["npz"], ssl_true)
            err_o = np.linalg.norm(o_pred[keep] - ssl_true[keep],
                                   axis=1).astype(np.float64)
        else:
            pred, true, meta, fid = load_baseline(m["key"], acr_to_sid)
            pred_post = apply_posthoc(pred, meta)
            keep_o = np.isin(fid, strict_arr)
            err_o = np.linalg.norm(pred_post[keep_o] - true[keep_o],
                                   axis=1).astype(np.float64)
        qo = np.quantile(err_o, qs)
        panels.append({
            "key": m["key"], "label": m["label"], "color": m["color"],
            "qo": qo, "err_all": err_o,
            "median_w2v2": float(np.median(err_w2v2)),
            "median_other": float(np.median(err_o)),
            "rmse_w2v2": float(np.sqrt(np.mean(err_w2v2 ** 2))),
            "rmse_other": float(np.sqrt(np.mean(err_o ** 2))),
        })
        print(f"[*] {m['key']}  done ({time.time()-t0:.1f}s)", flush=True)

    pooled = np.concatenate([qw] + [p["qo"] for p in panels])
    err_max = float(np.max(pooled)) * 1.02

    fig, axes = plt.subplots(2, 3, figsize=(18, 12.5))
    axes = axes.flatten()
    summary_rows = []

    for ax, p in zip(axes[:5], panels):
        qo = p["qo"]
        above = qo > qw  # other worse
        n_above = int(above.sum())
        n_total = len(qs)
        pct_w = 100.0 * n_above / n_total
        gaps = qo - qw
        med_gap = float(np.median(gaps))

        ax.plot([0, err_max], [0, err_max], color="black",
                linestyle="--", linewidth=1.0, alpha=0.7,
                zorder=2, label="y = x")
        # Soft fill between curve and y=x — colored to indicate winner
        ax.fill_between(qw, qw, qo, where=above,
                        facecolor=W2V2_COLOR, alpha=0.18, zorder=2,
                        label="w2v2 better here")
        ax.fill_between(qw, qw, qo, where=~above,
                        facecolor=p["color"], alpha=0.18, zorder=2,
                        label=f"{p['label']} better here")
        ax.plot(qw, qo, color="0.4", linewidth=1.4, zorder=3,
                label="Q-Q curve")
        # Decile dots
        for q_mark in (0.10, 0.25, 0.50, 0.75, 0.90, 0.95):
            idx = int(np.argmin(np.abs(qs - q_mark)))
            color = W2V2_COLOR if above[idx] else p["color"]
            ax.scatter([qw[idx]], [qo[idx]], s=18, color=color,
                       edgecolor="white", linewidth=0.5, zorder=5)
            ax.annotate(f"q={q_mark:.2f}", xy=(qw[idx], qo[idx]),
                        xytext=(6, -8), textcoords="offset points",
                        fontsize=7, color="0.25",
                        bbox=dict(facecolor="white", alpha=0.7,
                                  edgecolor="none", pad=0.15),
                        zorder=6)

        ax.text(0.025, 0.975,
                f"w2v2 better at {pct_w:.1f}% of quantiles\n"
                f"median quantile gap = {med_gap:+.0f} µm\n"
                f"medians  w2v2={p['median_w2v2']:.0f}  "
                f"other={p['median_other']:.0f}\n"
                f"RMSE     w2v2={p['rmse_w2v2']:.0f}  "
                f"other={p['rmse_other']:.0f}",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=8.5,
                bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.6",
                          pad=0.3))

        ax.set_xlim(0, err_max)
        ax.set_ylim(0, err_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"w2v2 {args.scale_label}  error quantile (µm)",
                      fontsize=9)
        ax.set_ylabel(f"{p['label']}  error quantile (µm)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.25)
        ax.set_title(f"Q-Q  w2v2  vs  {p['label']}",
                     fontsize=10, color=p["color"], fontweight="bold")
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

        summary_rows.append({
            "label": p["label"], "color": p["color"],
            "pct_w": pct_w, "med_gap": med_gap,
            "median_w2v2": p["median_w2v2"], "median_other": p["median_other"],
            "rmse_w2v2": p["rmse_w2v2"], "rmse_other": p["rmse_other"],
        })

    ax_sum = axes[5]
    ax_sum.axis("off")
    table_rows = [["model",
                    "% quantiles\nw2v2 wins",
                    "median quantile\ngap (µm)",
                    "median  err\nw2v2 / other",
                    "RMSE\nw2v2 / other"]]
    for r in summary_rows:
        table_rows.append([
            r["label"],
            f"{r['pct_w']:.1f}%",
            f"{r['med_gap']:+.0f}",
            f"{r['median_w2v2']:.0f} / {r['median_other']:.0f}",
            f"{r['rmse_w2v2']:.0f} / {r['rmse_other']:.0f}",
        ])
    tbl = ax_sum.table(cellText=table_rows, loc="center",
                       cellLoc="center",
                       colWidths=[0.30, 0.16, 0.18, 0.18, 0.18])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.7)
    for c in range(len(table_rows[0])):
        cell = tbl[0, c]
        cell.set_facecolor("#222222")
        cell.set_text_props(color="white", fontweight="bold")
    for ri, r in enumerate(summary_rows, start=1):
        cell = tbl[ri, 0]
        cell.set_facecolor(r["color"])
        rgb_int = tuple(int(r["color"][i:i+2], 16) for i in (1, 3, 5))
        lum = 0.299 * rgb_int[0] + 0.587 * rgb_int[1] + 0.114 * rgb_int[2]
        cell.set_text_props(color="white" if lum < 130 else "black",
                            fontweight="bold")
    ax_sum.set_title("Summary across all 5 Q-Q pairings",
                     fontsize=10, fontweight="bold", pad=10)

    fig.suptitle(
        f"IBL eval_v2_100k — Q-Q plots  "
        f"(w2v2 IBL {args.scale_label} cd σ=500 vs each rival, "
        f"strict 309 canonical fids, channel-avg + depth-line posthoc)",
        fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    out = os.path.join(args.out_dir,
                       f"panel_qq_w2v2_vs_all_{args.scale_label}_ibl_{args.out_suffix}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}")


if __name__ == "__main__":
    main()
