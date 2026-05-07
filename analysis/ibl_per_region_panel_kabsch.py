"""IBL eval_v2 — paired per-region scatter (anchor SSL vs rivals), Kabsch posthoc.

Mirrors plot_per_region_avg_w2v2_vs_all_panel_ibl_v2.py but swaps the posthoc
pipeline from `channel_consensus + depth_regression` to ibl's
`kabsch_per_probe_raw` (anatomy-aware SVD with NP1.0 channel template + DV-sign
correction).

For EACH anchor scale (75k, 240k) of `crossneg_<scale>_cd_s500_perchannel`,
emit one 2×3 figure: anchor SSL on x, 5 rivals on y (ViT, AnyNet, HistGBM/band,
kNN-5/band, kNN-5/PCA(50)PSD), 6th cell = summary table. Same Allen-RGB region
dots, parity diagonal, median-shifted dotted line, all-sample mean star, top-N
|Δ| labels.

Anchor preds: SSL Gaussian μ from `pred_xyz_gauss` per fold → apply Kabsch
posthoc fresh.
Rival preds: load pre-computed Kabsch-refined preds from
    ${RESULTS_DIR}/Neurips_2026/kabsch_refined_ibl/<key>_kabsch.npz
(built by apply_kabsch_posthoc_ibl.py, row-aligned with SSL via meta_str).

Strict canonical 309 fids loaded from ibl/eval_v2/comparison/regression.

Container: ${CONTAINER} (needs iblatlas).
"""
from __future__ import annotations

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

# ── ibl primitives (kabsch + parse) ───────────────────────────────────
PL_ROOT = os.path.expandvars("${IBL_DIR}")
sys.path.insert(0, os.path.join(PL_ROOT, "scripts"))
from recompute_refined_3d_metrics import (   # noqa: E402
    parse_pid_channel,
    channel_xy_onprobe,
    kabsch_rigid,
)


# ── Paths ─────────────────────────────────────────────────────────────────
SSL_DIRS = {
    "75k":  os.path.expandvars("${IBL_DIR}/ray_results/eval_v2/models/"
            "crossneg_75k_cd_s500_perchannel/predictions"),
    "240k": os.path.expandvars("${IBL_DIR}/ray_results/eval_v2/models/"
            "crossneg_240k_cd_s500_perchannel/predictions"),
}
KAB_DIR = os.path.expandvars("${RESULTS_DIR}/Neurips_2026/kabsch_refined_ibl")
STRICT_309_JSON = (os.path.expandvars("${IBL_DIR}/ray_results/eval_v2/comparison/"
                   "regression/strict_309_fine_ids.json"))
DEFAULT_OUT = (os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
               "per_region_rmse_scatter"))

# 5 rivals (matches existing IBL panel layout: 5 panels + summary cell)
RIVALS = [
    {"key": "vit",          "label": "ViT rival",
     "color": "#1F78B4"},
    {"key": "anynet",       "label": "AnyNet rival",
     "color": "#33A02C"},
    {"key": "histgbm_band", "label": "HistGBM / band power",
     "color": "#FB5607"},
    {"key": "knn_band",     "label": "kNN-5 / band power",
     "color": "#8338EC"},
    {"key": "knn_pca_psd",  "label": "kNN-5 / PCA(50) PSD",
     "color": "#FFBE0B"},
]


# ── Kabsch posthoc (lifted from apply_kabsch_posthoc_ibl.py) ─────────────
def kabsch_per_probe_raw(pred_raw, pids, channels):
    Rx180 = np.diag([1.0, -1.0, -1.0])
    key_to_idx = defaultdict(list)
    for i in range(len(pids)):
        if pids[i] is None or channels[i] is None or channels[i] < 0:
            continue
        key_to_idx[(pids[i], int(channels[i]))].append(i)
    probe_to_samples = defaultdict(list)
    for (pid, ch), idxs in key_to_idx.items():
        x_col, depth = channel_xy_onprobe(int(ch))
        probe_to_samples[pid].append(
            (ch, float(x_col), float(depth),
             np.asarray(idxs, dtype=np.int64)))
    refined = pred_raw.copy()
    n_ok = n_flipped = 0
    for pid, entries in probe_to_samples.items():
        if len(entries) < 4:
            continue
        P_list, Q_list = [], []
        for _, x_col, depth, idxs in entries:
            n_s = len(idxs)
            P_list.append(np.tile(np.array([[x_col, 0.0, depth]]), (n_s, 1)))
            Q_list.append(pred_raw[idxs])
        P, Q = np.vstack(P_list), np.vstack(Q_list)
        try:
            R, t = kabsch_rigid(P, Q)
        except Exception:
            continue
        if (R @ np.array([0.0, 0.0, 1.0]))[1] > 0:
            R = R @ Rx180
            t = Q.mean(axis=0) - R @ P.mean(axis=0)
            n_flipped += 1
        for ch, x_col, depth, idxs in entries:
            refined[idxs] = R @ np.array([x_col, 0.0, depth]) + t
        n_ok += 1
    return refined, n_ok, n_flipped


# ── Loaders ──────────────────────────────────────────────────────────────
def load_ssl_5fold(ssl_dir):
    raws, trues, metas, fids = [], [], [], []
    for f in range(5):
        d = np.load(os.path.join(ssl_dir, f"test_fold_{f}_predictions.npz"),
                    allow_pickle=True)
        raws.append(np.asarray(d["pred_xyz_gauss"], dtype=np.float64))
        trues.append(np.asarray(d["true_xyz"],     dtype=np.float64))
        metas.append(np.asarray(d["meta_str"]))
        fids.append(np.asarray(d["fine_id"], dtype=np.int64))
    return (np.concatenate(raws),
            np.concatenate(trues),
            np.concatenate(metas),
            np.concatenate(fids))


def load_rival_kabsch(key):
    d = np.load(os.path.join(KAB_DIR, f"{key}_kabsch.npz"))
    return (np.asarray(d["preds_kabsch"], dtype=np.float64),
            np.asarray(d["true"],         dtype=np.float64))


# ── Aggregation ─────────────────────────────────────────────────────────
def aggregate_per_region(err, fid_keep, sids, agg):
    out = np.full(len(sids), np.nan)
    for i, sid in enumerate(sids):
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


# ── Driver ───────────────────────────────────────────────────────────────
def render_one_anchor(scale, args, ba, sid_to_rgb, sid_to_acr,
                      strict_sids, strict_arr,
                      rgb_per_region, acr_per_region):
    print(f"\n=== anchor: w2v2 {scale} cd_s500 (perchannel) ===", flush=True)
    t0 = time.time()
    ssl_dir = SSL_DIRS[scale]
    ssl_raw, ssl_true, ssl_meta, ssl_fid = load_ssl_5fold(ssl_dir)
    print(f"  SSL n={len(ssl_raw):,}", flush=True)

    pids = np.empty(len(ssl_meta), dtype=object)
    chs  = np.full(len(ssl_meta), -1, dtype=np.int32)
    for i, m in enumerate(ssl_meta):
        p, c = parse_pid_channel(m)
        if p is not None:
            pids[i] = p
            chs[i] = int(c)

    print(f"  applying Kabsch posthoc to anchor…", flush=True)
    ssl_kab, n_ok, n_flip = kabsch_per_probe_raw(ssl_raw, pids, chs)
    print(f"    {n_ok} probes refined ({n_flip} sign-flipped) "
          f"({time.time()-t0:.1f}s)", flush=True)

    keep = np.isin(ssl_fid, strict_arr)
    fid_keep = ssl_fid[keep]
    err_anchor = np.linalg.norm(ssl_kab[keep] - ssl_true[keep],
                                axis=1).astype(np.float64)
    a_agg = aggregate_per_region(err_anchor, fid_keep, strict_sids, args.agg)
    counts = np.zeros(len(strict_sids), dtype=np.int64)
    for i, sid in enumerate(strict_sids):
        counts[i] = int((fid_keep == sid).sum())
    print(f"  anchor RMSE (strict, kab):"
          f" {float(np.sqrt((err_anchor**2).mean())):.0f} µm; "
          f"per-region {args.agg} computed.", flush=True)

    panels = []
    for r in RIVALS:
        t0 = time.time()
        pred_o, true_o = load_rival_kabsch(r["key"])
        if not np.allclose(true_o, ssl_true, atol=1e-3):
            raise SystemExit(f"{r['key']}: true_xyz drift vs SSL")
        err_o = np.linalg.norm(pred_o[keep] - ssl_true[keep],
                               axis=1).astype(np.float64)
        o_agg = aggregate_per_region(err_o, fid_keep, strict_sids, args.agg)
        panels.append({**r, "o_agg": o_agg, "err_all": err_o})
        print(f"  {r['key']}: per-sample mean={err_o.mean():.0f} µm "
              f"({time.time()-t0:.1f}s)", flush=True)

    pooled = [a_agg] + [p["o_agg"] for p in panels]
    pooled_flat = np.concatenate(
        [np.asarray(a)[np.isfinite(a)] for a in pooled])
    err_max = float(np.percentile(pooled_flat, 99)) * 1.05

    fig, axes = plt.subplots(2, 3, figsize=(20, 13.5))
    axes = axes.flatten()
    sizes = np.full(len(counts), 22.0, dtype=np.float64)
    valid_global = (counts > 0) & np.isfinite(a_agg)

    summary_rows = []
    for ax, p in zip(axes[:5], panels):
        valid = valid_global & np.isfinite(p["o_agg"])
        n_valid = int(valid.sum())
        delta = p["o_agg"] - a_agg
        n_a_better = int((a_agg[valid] < p["o_agg"][valid]).sum())
        pct_a = 100.0 * n_a_better / n_valid
        med_d = float(np.nanmedian(delta[valid]))
        mean_d = float(np.nanmean(delta[valid]))

        ax.plot([0, err_max], [0, err_max], color="black", linestyle="--",
                linewidth=1.0, alpha=0.7, zorder=4)
        ax.plot([0, err_max], [0 + med_d, err_max + med_d],
                color="black", linestyle=":", linewidth=1.0, alpha=0.8, zorder=4)
        ax.scatter(a_agg[valid], p["o_agg"][valid],
                   s=sizes[valid], c=rgb_per_region[valid],
                   edgecolor="black", linewidth=0.3, alpha=0.92, zorder=5)

        g_a = float(np.mean(err_anchor))
        g_o = float(np.mean(p["err_all"]))
        ax.scatter([g_a], [g_o], marker="*", s=160, color="black",
                   edgecolor="white", linewidth=1.2, zorder=8)

        valid_idx = np.where(valid)[0]
        if args.label_all:
            for i in valid_idx:
                rgb = rgb_per_region[i]
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                txt_rgb = rgb if lum < 0.65 else rgb * 0.55
                ax.annotate(acr_per_region[i],
                            xy=(a_agg[i], p["o_agg"][i]),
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
                            xy=(a_agg[i], p["o_agg"][i]),
                            xytext=(4, 4), textcoords="offset points",
                            fontsize=6.5, color="black",
                            bbox=dict(facecolor="white", alpha=0.6,
                                      edgecolor="none", pad=0.2),
                            zorder=9)

        ax.text(0.025, 0.975,
                f"w2v2 < other: {pct_a:.1f}%  ({n_a_better}/{n_valid})\n"
                f"median Δ = {med_d:+.0f} µm  (mean {mean_d:+.0f})",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=8.5,
                bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.6",
                          pad=0.3))

        ax.set_xlim(0, err_max)
        ax.set_ylim(0, err_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"w2v2 {scale} (Kabsch) — per-region {args.agg} (µm)",
                      fontsize=9)
        ax.set_ylabel(f"{p['label']} (Kabsch) — per-region {args.agg} (µm)",
                      fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.25)
        ax.set_title(f"w2v2  vs  {p['label']}",
                     fontsize=10, color=p["color"], fontweight="bold")

        summary_rows.append({
            "label": p["label"], "color": p["color"],
            "pct_a": pct_a, "med_d": med_d, "mean_d": mean_d,
            "global_a": g_a, "global_o": g_o,
        })

    # Summary cell
    ax_sum = axes[5]
    ax_sum.axis("off")
    table_rows = [["model", "% regions w2v2 wins", "median Δ (µm)",
                    "mean Δ (µm)", "all-sample mean (w2v2 / other)"]]
    for r in summary_rows:
        table_rows.append([
            r["label"],
            f"{r['pct_a']:.1f}%",
            f"{r['med_d']:+.0f}",
            f"{r['mean_d']:+.0f}",
            f"{r['global_a']:.0f} / {r['global_o']:.0f}",
        ])
    tbl = ax_sum.table(cellText=table_rows, loc="center", cellLoc="center",
                        colWidths=[0.30, 0.18, 0.13, 0.13, 0.26])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.55)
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
    ax_sum.set_title("Summary across all 5 pairings (Kabsch posthoc)",
                     fontsize=10, fontweight="bold", pad=10)

    fig.suptitle(
        f"IBL eval_v2_100k — per-region {args.agg} 3D error  "
        f"(w2v2 IBL {scale} cd σ=500 vs each rival, Kabsch posthoc, "
        f"309 strict canonical fids)",
        fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    extra = "_labeled" if args.label_all else ""
    out = os.path.join(args.out_dir,
                       f"panel_per_region_{args.agg}_w2v2_vs_all_"
                       f"{scale}_ibl_kabsch{extra}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=DEFAULT_OUT)
    ap.add_argument("--scales", default="75k,240k",
                    help="comma-separated subset of {75k, 240k}")
    ap.add_argument("--agg", choices=["mean", "rmse", "median"], default="mean")
    ap.add_argument("--label_top_n", type=int, default=5)
    ap.add_argument("--label_all", action="store_true")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("[*] iblatlas + strict-309…", flush=True)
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
    rgb_per_region = np.stack(
        [sid_to_rgb[s].astype(np.float32) / 255.0 for s in strict_sids])
    acr_per_region = [sid_to_acr[s] for s in strict_sids]

    for scale in args.scales.split(","):
        scale = scale.strip()
        if scale not in SSL_DIRS:
            raise SystemExit(f"unknown scale: {scale!r}")
        render_one_anchor(scale, args, ba, sid_to_rgb, sid_to_acr,
                           strict_sids, strict_arr,
                           rgb_per_region, acr_per_region)


if __name__ == "__main__":
    main()
