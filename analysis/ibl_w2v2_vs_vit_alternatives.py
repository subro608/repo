"""IBL eval_v2_100k — five alternative views of w2v2 vs ViT per-sample errors.

Same input pipeline as plot_scatter_w2v2_vs_vit_by_region_ibl_v2.py
(SSL crossneg 75k cd σ=500 + ViT rival, strict-309 fid filter,
channel-avg + depth-line posthoc on SSL, precomputed
gauss_cons_depth_regr on ViT, row-aligned per-sample errors).

Emits five separate PNGs, each tuned to make the
"is ViT worse than w2v2" question easy to read:

  1. delta_hist        — histogram of (vit_err − w2v2_err); 0 = tie, >0 = w2v2 wins
  2. cdf_overlay       — empirical CDFs of per-sample 3D error per model
  3. qq                — quantile–quantile plot (sorted w2v2 err vs sorted ViT err)
  4. hexbin_delta      — original (w2v2, ViT) scatter geometry, hexes colored by
                         mean(vit_err − w2v2_err) inside each cell (diverging)
  5. paired_bar_region — top-N regions by sample count, paired bars
                         (per-region RMSE: w2v2 vs ViT), Allen-colored region acronyms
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


SSL_DIR = (os.path.expandvars("${IBL_DIR}/ray_results/eval_v2/models/"
           "crossneg_75k_cd_s500_perchannel/predictions"))
VIT_NPZ = (os.path.expandvars("${RIVAL_DIR}/ray_results/atlas_experiments/"
           "<run_id>/vit_rival_xyz_hp_ibl/refine_posthoc_5fold/"
           "refined_predictions.npz"))
STRICT_309_JSON = (os.path.expandvars("${IBL_DIR}/ray_results/eval_v2/comparison/"
                   "regression/strict_309_fine_ids.json"))
VSP_POSTHOC_KEY = "gauss_cons_depth_regr"

W2V2_COLOR = "#882255"  # maroon (canonical SSL)
VIT_COLOR  = "#1F78B4"  # blue   (canonical ViT)


# ── Posthoc + loaders (mirrors scatter script) ───────────────────────────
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


# ── Plot 1: Δ-error histogram ────────────────────────────────────────────
def plot_delta_hist(out_dir, suffix, err_w2v2, err_vit):
    delta = err_vit - err_w2v2
    n = len(delta)
    win_w2v2 = float((delta > 0).mean())
    win_vit  = float((delta < 0).mean())
    med_d = float(np.median(delta))
    mean_d = float(np.mean(delta))
    lo, hi = np.quantile(delta, [0.005, 0.995])
    rng = max(abs(lo), abs(hi))
    edges = np.linspace(-rng, rng, 121)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    counts, edges_used, patches = ax.hist(delta, bins=edges,
                                           color="#999999",
                                           edgecolor="white", linewidth=0.3)
    centers = 0.5 * (edges_used[:-1] + edges_used[1:])
    for c, p in zip(centers, patches):
        if c > 0:
            p.set_facecolor(W2V2_COLOR)
        elif c < 0:
            p.set_facecolor(VIT_COLOR)
    ax.axvline(0, color="black", linewidth=1.0, alpha=0.8)
    ax.axvline(med_d, color="black", linestyle="--", linewidth=1.4,
               label=f"median Δ = {med_d:+.0f} µm  ({'w2v2 wins' if med_d>0 else 'ViT wins'})")
    ax.axvline(mean_d, color="black", linestyle=":", linewidth=1.4,
               label=f"mean Δ   = {mean_d:+.0f} µm")
    ax.set_xlim(-rng, rng)
    ax.set_xlabel("Δ = ViT err − w2v2 err  (µm)", fontsize=11)
    ax.set_ylabel("# samples", fontsize=11)
    ax.grid(True, alpha=0.25)
    txt = (f"N = {n:,} samples (309 canonical fids)\n"
           f"w2v2 wins (Δ > 0):  {100*win_w2v2:.1f}%\n"
           f"ViT  wins (Δ < 0):  {100*win_vit:.1f}%")
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.6", pad=0.4))
    # Color-coded "wins" label inline near each side
    ax.annotate("w2v2 wins", xy=(rng * 0.7, ax.get_ylim()[1] * 0.92),
                ha="center", color=W2V2_COLOR, fontweight="bold", fontsize=11)
    ax.annotate("ViT wins", xy=(-rng * 0.7, ax.get_ylim()[1] * 0.92),
                ha="center", color=VIT_COLOR, fontweight="bold", fontsize=11)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax.set_title("Δ-error per-sample histogram (ViT − w2v2)", fontsize=11)
    fig.tight_layout()
    out = os.path.join(out_dir,
                       f"delta_hist_w2v2_vs_vit_75k_ibl_{suffix}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}")


# ── Plot 2: CDF overlay ──────────────────────────────────────────────────
def plot_cdf_overlay(out_dir, suffix, err_w2v2, err_vit):
    n = len(err_w2v2)
    err_max = float(np.percentile(np.concatenate([err_w2v2, err_vit]), 99.5))
    grid = np.linspace(0, err_max, 1200)
    cdf_w = np.searchsorted(np.sort(err_w2v2), grid, side="right") / n
    cdf_v = np.searchsorted(np.sort(err_vit),  grid, side="right") / n
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(grid, cdf_w, color=W2V2_COLOR, linewidth=2.4,
            label=f"w2v2 IBL 75k cd σ=500  (median {np.median(err_w2v2):.0f}µm)")
    ax.plot(grid, cdf_v, color=VIT_COLOR,  linewidth=2.4,
            label=f"ViT rival  (median {np.median(err_vit):.0f}µm)")
    # Fill the region where w2v2 dominates (CDF_w > CDF_v)
    dom_w = cdf_w > cdf_v
    ax.fill_between(grid, cdf_w, cdf_v, where=dom_w,
                    facecolor=W2V2_COLOR, alpha=0.18, zorder=2,
                    label="w2v2 stochastically better here")
    dom_v = cdf_v > cdf_w
    ax.fill_between(grid, cdf_v, cdf_w, where=dom_v,
                    facecolor=VIT_COLOR, alpha=0.18, zorder=2,
                    label="ViT stochastically better here")
    # Reference horizontals at 25/50/75/90 percent
    for q in (0.25, 0.50, 0.75, 0.90):
        ax.axhline(q, color="0.7", linewidth=0.6, alpha=0.6, zorder=1)
        # x where each model first reaches q
        x_w = float(np.quantile(err_w2v2, q))
        x_v = float(np.quantile(err_vit,  q))
        ax.plot([x_w], [q], marker="o", color=W2V2_COLOR, markersize=5,
                markeredgecolor="white", zorder=5)
        ax.plot([x_v], [q], marker="o", color=VIT_COLOR, markersize=5,
                markeredgecolor="white", zorder=5)
        ax.text(err_max * 0.99, q + 0.012, f"q={q:.2f}", ha="right",
                va="bottom", fontsize=8, color="0.4")
    ax.set_xlim(0, err_max)
    ax.set_ylim(0, 1)
    ax.set_xlabel("per-sample 3D error ‖pred − true‖ (µm)", fontsize=11)
    ax.set_ylabel("P(error ≤ x)", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)
    ax.set_title("Empirical CDF overlay — left/up = better", fontsize=11)
    fig.tight_layout()
    out = os.path.join(out_dir,
                       f"cdf_overlay_w2v2_vs_vit_75k_ibl_{suffix}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}")


# ── Plot 3: Q-Q plot ─────────────────────────────────────────────────────
def plot_qq(out_dir, suffix, err_w2v2, err_vit):
    qs = np.linspace(0, 1, 401)[1:-1]  # avoid 0 and 1
    qw = np.quantile(err_w2v2, qs)
    qv = np.quantile(err_vit,  qs)
    err_max = float(max(qw.max(), qv.max())) * 1.02
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 8.5))
    ax.plot([0, err_max], [0, err_max], color="black", linestyle="--",
            linewidth=1.0, alpha=0.7, zorder=2, label="y = x")
    # Color the segments by which model wins at that quantile
    above = qv > qw  # ViT worse
    ax.plot(qw, qv, color="0.5", linewidth=1.3, zorder=3,
            label="Q-Q curve")
    ax.scatter(qw[above], qv[above], s=12, color=W2V2_COLOR,
               edgecolor="white", linewidth=0.3, zorder=4,
               label=f"w2v2 better here  ({100*above.mean():.1f}% of quantiles)")
    ax.scatter(qw[~above], qv[~above], s=12, color=VIT_COLOR,
               edgecolor="white", linewidth=0.3, zorder=4,
               label=f"ViT better here  ({100*(~above).mean():.1f}% of quantiles)")
    # Annotate decile points
    for q in (0.10, 0.25, 0.50, 0.75, 0.90, 0.95):
        idx = int(np.argmin(np.abs(qs - q)))
        ax.annotate(f"q={q:.2f}", xy=(qw[idx], qv[idx]),
                    xytext=(7, -7), textcoords="offset points",
                    fontsize=8, color="0.25",
                    bbox=dict(facecolor="white", alpha=0.7,
                              edgecolor="none", pad=0.2))
    ax.set_xlim(0, err_max)
    ax.set_ylim(0, err_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("w2v2 error quantile (µm)", fontsize=11)
    ax.set_ylabel("ViT error quantile (µm)", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
    ax.set_title("Q-Q plot — curve above y=x ⇒ ViT worse at that quantile",
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(out_dir, f"qq_w2v2_vs_vit_75k_ibl_{suffix}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}")


# ── Plot 4: hexbin colored by mean Δ inside each hex ─────────────────────
def plot_hexbin_delta(out_dir, suffix, err_w2v2, err_vit, err_max=None):
    if err_max is None:
        err_max = float(np.percentile(
            np.concatenate([err_w2v2, err_vit]), 99.5))
    delta = err_vit - err_w2v2
    fig, ax = plt.subplots(1, 1, figsize=(9.5, 8.5))
    # First, light density underlay (for context — where samples live)
    ax.hexbin(err_w2v2, err_vit, gridsize=70,
              cmap="Greys", mincnt=5, bins="log",
              extent=(0, err_max, 0, err_max),
              alpha=0.35, edgecolors="none", zorder=2)
    # Then, the diverging color = mean Δ in each hex (only hexes with ≥30 pts)
    hb = ax.hexbin(err_w2v2, err_vit, C=delta,
                   reduce_C_function=np.mean, gridsize=70, mincnt=30,
                   cmap="RdBu_r", vmin=-1500, vmax=1500,
                   extent=(0, err_max, 0, err_max),
                   edgecolors="none", zorder=3)
    cb = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("mean (ViT err − w2v2 err) per hex (µm)", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    ax.plot([0, err_max], [0, err_max], color="black", linestyle="--",
            linewidth=1.0, alpha=0.85, zorder=4, label="y = x")
    ax.set_xlim(0, err_max)
    ax.set_ylim(0, err_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("w2v2 IBL 75k cd σ=500 per-sample 3D error (µm)",
                  fontsize=11)
    ax.set_ylabel("ViT rival per-sample 3D error (µm)", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
    ax.set_title("Hexbin recolored by mean Δ — red = ViT worse, blue = w2v2 worse",
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(out_dir,
                       f"hexbin_delta_w2v2_vs_vit_75k_ibl_{suffix}.png")
    fig.savefig(out, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out}")


# ── Plot 5: paired bars per region (top-N by sample count) ───────────────
def plot_paired_bar_region(out_dir, suffix, err_w2v2, err_vit, fid_keep,
                           sid_to_acr, sid_to_rgb, top_n=30):
    sids, counts = np.unique(fid_keep, return_counts=True)
    order = np.argsort(-counts)[:top_n]
    sel_sids = sids[order]
    sel_counts = counts[order]

    # Per-region RMSE + mean for each model
    w_rmse = np.zeros(len(sel_sids))
    v_rmse = np.zeros(len(sel_sids))
    for i, sid in enumerate(sel_sids):
        m = (fid_keep == sid)
        w_rmse[i] = float(np.sqrt(np.mean(err_w2v2[m] ** 2)))
        v_rmse[i] = float(np.sqrt(np.mean(err_vit[m]  ** 2)))

    # Sort the bars by w2v2 RMSE descending (so worst-on-left)
    s_idx = np.argsort(w_rmse)[::-1]
    sel_sids = sel_sids[s_idx]; sel_counts = sel_counts[s_idx]
    w_rmse = w_rmse[s_idx]; v_rmse = v_rmse[s_idx]

    x = np.arange(len(sel_sids))
    width = 0.40
    fig, ax = plt.subplots(1, 1, figsize=(max(11, top_n * 0.40), 6.5))
    ax.bar(x - width / 2, w_rmse, width, color=W2V2_COLOR,
           edgecolor="black", linewidth=0.4,
           label="w2v2 IBL 75k cd σ=500")
    ax.bar(x + width / 2, v_rmse, width, color=VIT_COLOR,
           edgecolor="black", linewidth=0.4,
           label="ViT rival")
    n_w_better = int((w_rmse < v_rmse).sum())
    txt = (f"N={top_n} largest regions; "
           f"w2v2 RMSE < ViT RMSE on {n_w_better}/{top_n} regions  "
           f"({100*n_w_better/top_n:.0f}%)\n"
           f"sorted by w2v2 RMSE descending")
    ax.text(0.01, 0.98, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=9,
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.6", pad=0.4))
    # Ticks: Allen-color the acronym text
    ax.set_xticks(x)
    labels = [sid_to_acr[int(s)] for s in sel_sids]
    ax.set_xticklabels(labels, rotation=70, fontsize=9, ha="right")
    for tk_lbl, sid in zip(ax.get_xticklabels(), sel_sids):
        tk_lbl.set_color(np.array(sid_to_rgb[int(sid)]) / 255.0)
        tk_lbl.set_fontweight("bold")
    ax.set_ylabel("per-region 3D RMSE (µm)", fontsize=11)
    # Sample-count grey bars on twinx
    ax2 = ax.twinx()
    ax2.bar(x, sel_counts, width=0.92, color=(0.7, 0.7, 0.7, 0.30),
            zorder=0)
    ax2.set_ylabel("sample count", fontsize=10, color="#555")
    ax2.tick_params(axis="y", labelsize=9, colors="#555")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax.set_title(
        f"Per-region 3D RMSE — w2v2 vs ViT (top-{top_n} regions by sample count, "
        "Allen-colored acronyms)", fontsize=11)
    fig.tight_layout()
    out = os.path.join(out_dir,
                       f"paired_bar_per_region_w2v2_vs_vit_75k_ibl_{suffix}.png")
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
    ap.add_argument("--top_n_region", type=int, default=30)
    ap.add_argument("--err_max_hexbin", type=float, default=None)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("[*] Loading iblatlas + strict 309…", flush=True)
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(res_um=25)
    with open(STRICT_309_JSON) as f:
        strict_sids = sorted(int(s) for s in json.load(f)["fine_ids"])
    strict_arr = np.array(strict_sids, dtype=np.int64)

    # sid → Allen RGB + acronym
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
    t0 = time.time()
    ssl_post = apply_posthoc(ssl_pred, ssl_meta)
    print(f"    {time.time()-t0:.1f}s", flush=True)

    keep = np.isin(ssl_fid, strict_arr)
    err_w2v2 = np.linalg.norm(ssl_post[keep] - ssl_true[keep], axis=1).astype(
        np.float64)
    err_vit  = np.linalg.norm(vit_pred[keep] - ssl_true[keep], axis=1).astype(
        np.float64)
    fid_keep = ssl_fid[keep]
    print(f"[*] strict-309 kept = {len(err_w2v2):,}", flush=True)

    plot_delta_hist(args.out_dir, args.out_suffix, err_w2v2, err_vit)
    plot_cdf_overlay(args.out_dir, args.out_suffix, err_w2v2, err_vit)
    plot_qq(args.out_dir, args.out_suffix, err_w2v2, err_vit)
    plot_hexbin_delta(args.out_dir, args.out_suffix, err_w2v2, err_vit,
                      err_max=args.err_max_hexbin)
    plot_paired_bar_region(args.out_dir, args.out_suffix, err_w2v2, err_vit,
                           fid_keep, sid_to_acr, sid_to_rgb,
                           top_n=args.top_n_region)


if __name__ == "__main__":
    main()
