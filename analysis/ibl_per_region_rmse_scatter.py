"""IBL per-region 3D RMSE scatter — v2 with strict 309-class canonical set.

Same 6 models as v1 (SSL cd_s500 75k + ViT + AnyNet rivals + top-3 classical
baselines), but the labelling/sample-count machinery now follows
viz_per_region_best2.py exactly:

  • Region universe = strict canonical fine-id set
    (train ∩ val ∩ 5 test folds — n=309 for v2 splits), loaded from
    ${IBL_DIR}/ray_results/eval_v2/comparison/regression/
        strict_309_fine_ids.json
  • Per-sample label = `fine_id` field stored in test_fold_*_predictions.npz
    (Allen sid space) — NOT voxelized true_xyz against annotation_25.
  • Acronym + Allen division walk via iblatlas (`AllenAtlas(res_um=25)`)
    so colored-strip layout matches viz_per_region_best2.

Source dispatch:
  • SSL (ibl): use stored `fine_id`
  • Baselines: derive `fine_id` from `meta_str.rsplit('_',1)[-1]` (acronym)
    via inverted IBL `fine_id_map` (acr → sid). Verified earlier:
    `meta_str.rsplit('_',1)[-1] == fine_acr` 1000/1000.
  • ViT/AnyNet (rival): refined_predictions.npz row order is identical
    to SSL (true_xyz arrays are element-equal across 500K rows), so we
    reuse SSL's per-sample fine_id. We also use the precomputed
    `gauss_cons_depth_regr` posthoc variant (matches the script's posthoc
    of channel_consensus + depth_regression OLS line fit).

Container: ${CONTAINER} (needs iblatlas).
Output: per_region_rmse_scatter_75k_ibl_v2.{png,json}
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
from matplotlib.patches import Rectangle


# ── Numpy shim (np2 IBL pickles) ──────────────────────────────────────────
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


# ── Paths ─────────────────────────────────────────────────────────────────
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
     "label": "w2v2 IBL 75k cd σ=500 (perchannel)",
     "color": "#882255", "source": "ssl_ibl"},
    {"key": "vit",
     "label": "ViT rival (rival)",
     "color": "#1F78B4", "source": "rival", "npz": VIT_NPZ},
    {"key": "anynet",
     "label": "AnyNet rival (rival)",
     "color": "#33A02C", "source": "rival", "npz": ANY_NPZ},
    {"key": "histgbm_band",
     "label": "HistGBM / band power",
     "color": "#FB5607", "source": "baseline"},
    {"key": "knn_band",
     "label": "kNN-5 / band power",
     "color": "#8338EC", "source": "baseline"},
    {"key": "knn_pca_psd",
     "label": "kNN-5 / PCA(50) PSD",
     "color": "#FFBE0B", "source": "baseline"},
]

# Allen divisions (matches viz_per_region_best2.py)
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
DIVISION_ACRS  = [d[0] for d in DIVISIONS]
DIVISION_ORDER = {d: i for i, d in enumerate(DIVISION_ACRS)}
DIVISION_COLOR = dict(DIVISIONS)
MIN_SAMPLES = 5
TOP_K = 8


# ── Posthoc (channel_consensus + depth_regression) ────────────────────────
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


# ── Loaders ───────────────────────────────────────────────────────────────
def load_ssl_ibl():
    """Concat 5 test folds. Returns (pred, true, meta, fid)."""
    folds = [np.load(os.path.join(SSL_DIR, f"test_fold_{f}_predictions.npz"),
                     allow_pickle=True) for f in range(5)]
    pred = np.concatenate([d["pred_xyz"] for d in folds]).astype(np.float32)
    true = np.concatenate([d["true_xyz"] for d in folds]).astype(np.float32)
    meta = np.concatenate([d["meta_str"] for d in folds])
    fid  = np.concatenate([d["fine_id"]  for d in folds]).astype(np.int64)
    return pred, true, meta, fid


def load_baseline(name, acr_to_sid):
    """Baseline npz: derive fid from meta_str's last underscore field."""
    p = os.path.join(BASE_DIR, f"preds_{name}_ibl.npz")
    d = np.load(p, allow_pickle=True)
    pred = d["preds"].astype(np.float32)
    true = d["true"].astype(np.float32)
    meta = d["meta_str"]
    fid = np.array([acr_to_sid.get(str(m).rsplit("_", 1)[-1], 0) for m in meta],
                   dtype=np.int64)
    n_unmapped = int((fid == 0).sum())
    if n_unmapped > 0:
        print(f"    [warn] {n_unmapped} samples in {name} couldn't map "
              f"acronym→sid; will be filtered as fid=0")
    return pred, true, meta, fid


def load_rival(npz_path, ssl_fid, ssl_true,
                 posthoc_key=RIVAL_POSTHOC_KEY):
    """rival row order is identical to SSL (verified element-wise on
    true_xyz). Sanity-check that here, then reuse SSL's per-sample fid."""
    d = np.load(npz_path, allow_pickle=True)
    pred = d[posthoc_key].astype(np.float32)
    true = d["true"].astype(np.float32)
    if not np.array_equal(true, ssl_true):
        raise SystemExit(f"rival true_xyz row order differs from SSL — "
                         f"can't borrow fid")
    return pred, true, ssl_fid.copy()


# ── Atlas helpers (iblatlas) ─────────────────────────────────────────────
def build_acr_to_sid_from_ibl_meta(meta_path=IBL_META):
    """fine_id_map: {Allen sid → IBL lid}. We need {acronym → Allen sid}.
    iblatlas gives us {sid → acronym}; intersect with fine_id_map keys to
    get the IBL-relevant acronyms only (and pick a deterministic sid for
    duplicate acronyms — none expected in practice)."""
    m = pickle.load(open(meta_path, "rb"))
    sids = sorted(int(s) for s in m["fine_id_map"].keys())
    return sids


def build_acr_to_sid_via_ibl(ba, sids_universe):
    """Build {acronym → Allen sid} restricted to sids in `sids_universe`.
    Asserts acronym→sid is one-to-one over the IBL fine-id universe; raises
    if a collision is found (would silently mislabel baseline samples)."""
    out = {}
    collisions = {}
    ids_arr = np.asarray(ba.regions.id)
    acr_arr = np.asarray(ba.regions.acronym)
    # Iterate sids in deterministic sorted order so error messages are stable
    for sid in sorted(int(s) for s in sids_universe):
        idxs = np.where(ids_arr == sid)[0]
        if len(idxs) == 0:
            continue
        a = str(acr_arr[idxs[0]])
        if a in out and out[a] != sid:
            collisions.setdefault(a, [out[a]]).append(sid)
        else:
            out[a] = sid
    if collisions:
        msg = ", ".join(f"{a}→{sids}" for a, sids in collisions.items())
        raise SystemExit(
            f"acronym→sid not one-to-one over IBL fine-id universe: {msg}")
    return out


def acronym_and_division_for_sids(sids, ba):
    """Walk parent tree for each sid to find Allen division."""
    ba_acr = np.asarray(ba.regions.acronym)
    ba_ids = np.asarray(ba.regions.id)
    ba_par = np.asarray(ba.regions.parent)
    div_set = set(DIVISION_ACRS) | {"P", "MY"}

    def walk(start_idx):
        cur = start_idx
        for _ in range(30):
            ca = str(ba_acr[cur])
            if ca in div_set:
                return ca if ca in DIVISION_ACRS else "HB"  # P/MY → HB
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
            out[int(s)] = (f"sid{s}", "OTHER")
            continue
        out[int(s)] = (str(ba_acr[idxs[0]]), walk(idxs[0]))
    return out


# ── Per-region RMSE on Allen-sid space ────────────────────────────────────
def per_sid_rmse_and_count(true_xyz, pred_xyz, fid, strict_sids):
    """Compute per-sid RMSE and sample count, restricted to strict_sids."""
    sq = np.sum((pred_xyz - true_xyz) ** 2, axis=1).astype(np.float64)
    rmse = {}
    count = {}
    for s in strict_sids:
        m = (fid == s)
        n = int(m.sum())
        count[s] = n
        rmse[s] = (float(np.sqrt(sq[m].mean())) if n > 0 else float("nan"))
    return rmse, count


# ── Plot ─────────────────────────────────────────────────────────────────
def annotate_division_strip(ax, runs):
    strip_y0, strip_h = 1.005, 0.05
    for div_acr, start, end in runs:
        if start > 0:
            ax.axvline(start - 0.5, color=(0.6, 0.6, 0.6, 0.4),
                       linewidth=0.5, zorder=0)
        col = DIVISION_COLOR.get(div_acr, "#999999")
        rect = Rectangle(
            (start - 0.5, strip_y0), (end - start) + 1.0, strip_h,
            transform=ax.get_xaxis_transform(),
            facecolor=col, edgecolor="black", linewidth=0.4,
            clip_on=False, zorder=4)
        ax.add_patch(rect)
        run_w = (end - start) + 1
        if run_w >= 5:
            ax.annotate(div_acr,
                        xy=((start + end) / 2.0, strip_y0 + strip_h / 2),
                        xycoords=("data", "axes fraction"),
                        ha="center", va="center", fontsize=9, fontweight="bold",
                        color="white" if div_acr == "HY" else "black",
                        annotation_clip=False, zorder=5)
        else:
            ax.annotate(div_acr,
                        xy=((start + end) / 2.0, strip_y0 + strip_h + 0.012),
                        xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=8, fontweight="bold",
                        annotation_clip=False, zorder=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "per_region_rmse_scatter"))
    ap.add_argument("--top_k", type=int, default=TOP_K)
    ap.add_argument("--y_max", type=float, default=None)
    ap.add_argument("--out_suffix", default="v2",
                    help="Output filename suffix (default: v2)")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("[*] Loading iblatlas + strict 309 canonical fids…", flush=True)
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(res_um=25)

    with open(STRICT_309_JSON) as f:
        payload = json.load(f)
    strict_sids = sorted(int(s) for s in payload["fine_ids"])
    print(f"    strict canonical fids: n={len(strict_sids)}", flush=True)
    strict_set = set(strict_sids)

    # Build acronym→Allen sid map for baseline label conversion
    ibl_universe = build_acr_to_sid_from_ibl_meta()
    acr_to_sid = build_acr_to_sid_via_ibl(ba, ibl_universe)
    print(f"    acr→sid map size: {len(acr_to_sid)}", flush=True)

    # Acronym + division per strict sid
    sid_meta = acronym_and_division_for_sids(strict_sids, ba)

    # ── Gather results across models ────────────────────────────────────
    print("[*] Loading SSL (canonical fid source for rival)…", flush=True)
    ssl_pred, ssl_true, ssl_meta, ssl_fid = load_ssl_ibl()
    print(f"    SSL n={len(ssl_pred):,}", flush=True)

    results = {}
    sample_count_ref = None
    for m in MODELS:
        t0 = time.time()
        print(f"[*] {m['key']} … ", end="", flush=True)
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

        # Filter to strict 309 set
        keep = np.isin(fid, np.array(strict_sids, dtype=np.int64))
        n_total, n_kept = len(fid), int(keep.sum())
        pred_post_k = pred_post[keep]
        true_k = true[keep]
        fid_k = fid[keep]

        rmse, count = per_sid_rmse_and_count(true_k, pred_post_k, fid_k,
                                              strict_sids)

        # Cross-model count-vector identity check
        cnt_vec = np.array([count[s] for s in strict_sids], dtype=np.int64)
        if sample_count_ref is None:
            sample_count_ref = cnt_vec
        elif not np.array_equal(sample_count_ref, cnt_vec):
            raise SystemExit(
                f"per-sid sample counts differ for {m['key']} — "
                "test sets/labels not aligned across models")

        # Overall RMSE on filtered set
        sq = np.sum((pred_post_k - true_k) ** 2, axis=1).astype(np.float64)
        overall = float(np.sqrt(sq.mean())) if len(sq) > 0 else float("nan")
        print(f"n={n_total:,} kept={n_kept:,} ({100*n_kept/n_total:.1f}%)  "
              f"RMSE={overall:.0f} µm  ({time.time()-t0:.1f}s)", flush=True)

        results[m["key"]] = {
            "per_sid_rmse": rmse,
            "per_sid_count": count,
            "overall_rmse": overall,
            "n_samples_kept": n_kept,
            "n_samples_total": n_total,
        }

    # ── Build sorted axis (division → acronym) ─────────────────────────────
    # Drop sids with <MIN_SAMPLES in *all* models (here counts are shared).
    universe_sids = [s for s in strict_sids
                     if sample_count_ref[strict_sids.index(s)] >= MIN_SAMPLES]
    n_dropped = len(strict_sids) - len(universe_sids)
    print(f"[*] After ≥{MIN_SAMPLES} samples filter: "
          f"{len(universe_sids)}/{len(strict_sids)} sids "
          f"(dropped {n_dropped})", flush=True)
    if not universe_sids:
        raise SystemExit(
            f"No strict sids passed the ≥{MIN_SAMPLES} samples filter — "
            "check predictions / strict_309 cache")

    sorted_sids = sorted(universe_sids, key=lambda s: (
        DIVISION_ORDER[sid_meta[s][1]],
        sid_meta[s][0].lower()))
    sorted_acrs = [sid_meta[s][0] for s in sorted_sids]
    sorted_divs = [sid_meta[s][1] for s in sorted_sids]
    n_show = len(sorted_sids)

    runs = []
    cur, start = sorted_divs[0], 0
    for i in range(1, n_show):
        if sorted_divs[i] != cur:
            runs.append((cur, start, i - 1))
            cur, start = sorted_divs[i], i
    runs.append((cur, start, n_show - 1))
    print(f"    divisions: {[(r[0], r[2]-r[1]+1) for r in runs]}", flush=True)

    counts_in_order = np.array(
        [results[MODELS[0]["key"]]["per_sid_count"][s] for s in sorted_sids],
        dtype=np.int64)
    max_count = int(counts_in_order.max())

    # ── Plot ────────────────────────────────────────────────────────────
    finite_max = 0.0
    for r in results.values():
        ys = np.array([r["per_sid_rmse"][s] for s in sorted_sids],
                      dtype=np.float64)
        finite_max = max(finite_max, float(np.nanmax(ys))
                         if np.isfinite(ys).any() else 0.0)
    y_max = args.y_max if args.y_max is not None else finite_max * 1.05
    if y_max <= 0:
        y_max = 5000.0

    fig, ax = plt.subplots(1, 1, figsize=(18, 7))
    bar_ax = ax.twinx()
    bar_ax.bar(np.arange(n_show), counts_in_order,
               width=1.0, color=(0.7, 0.7, 0.7, 0.45),
               edgecolor="none", zorder=1)
    bar_ax.set_ylim(0, max_count * 1.05)
    bar_ax.set_ylabel("sample count", fontsize=10, color="#555")
    bar_ax.tick_params(axis="y", labelsize=9, colors="#555")

    # Plot SSL last (on top)
    plot_order = [m for m in MODELS if m["source"] != "ssl_ibl"] + \
                 [m for m in MODELS if m["source"] == "ssl_ibl"]
    for m in plot_order:
        ys = np.array([results[m["key"]]["per_sid_rmse"][s]
                       for s in sorted_sids], dtype=np.float64)
        ax.scatter(np.arange(n_show), ys,
                   s=24, color=m["color"], alpha=0.85,
                   edgecolor="white", linewidth=0.4,
                   label=f"{m['label']}  "
                         f"(RMSE={results[m['key']]['overall_rmse']:.0f} µm)",
                   zorder=3)

    ax.set_ylim(0, y_max)
    ax.set_xlim(-0.5, n_show - 0.5)
    ax.set_ylabel("per-region 3D RMSE (µm)\n(channel-avg + depth-line fit)",
                  fontsize=10)
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_zorder(bar_ax.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

    annotate_division_strip(ax, runs)

    # Top-K worst regions on SSL
    ssl_key = "ssl_cd_s500_75k"
    ys_ssl = np.array([results[ssl_key]["per_sid_rmse"][s]
                       for s in sorted_sids], dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(ys_ssl))
    if len(finite):
        topk = finite[np.argsort(ys_ssl[finite])[-args.top_k:]]
        for i in topk:
            ax.annotate(
                sorted_acrs[i], xy=(i, ys_ssl[i]),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom",
                fontsize=6.5, color="black",
                bbox=dict(facecolor="white", alpha=0.55,
                          edgecolor="none", pad=0.3),
                zorder=6)

    # Sparse x-tick acronyms
    sel = np.unique(np.linspace(0, n_show - 1, 28, dtype=int))
    ax.set_xticks(sel)
    ax.set_xticklabels([sorted_acrs[i] for i in sel],
                       rotation=80, fontsize=8, ha="right")
    ax.set_xlabel(
        f"acronym (sorted by Allen division;  N={n_show} regions ≥{MIN_SAMPLES} samples, "
        f"of {len(strict_sids)} strict canonical fids)",
        fontsize=10, labelpad=8)
    fig.suptitle(
        "IBL eval_v2_100k — per-region 3D RMSE  "
        "(SSL cd_s500 75k + ViT + AnyNet rivals + top-3 classical baselines, "
        "strict 309 canonical fids)",
        fontsize=11, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    suffix = args.out_suffix
    out_png = os.path.join(args.out_dir, f"per_region_rmse_scatter_75k_ibl_{suffix}.png")
    fig.savefig(out_png, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out_png}", flush=True)

    out_json = os.path.join(args.out_dir, f"per_region_rmse_scatter_75k_ibl_{suffix}.json")
    posthoc_per_source = {
        "ssl_ibl": "in-script: channel_consensus + depth_regression",
        "baseline":   "in-script: channel_consensus + depth_regression",
        "rival":    f"precomputed in npz: {RIVAL_POSTHOC_KEY}",
    }
    payload_out = {
        "scale": "75k",
        "eval_set": "IBL eval_v2_100k (5 folds concat)",
        "posthoc": "channel_consensus (avg) + depth_regression (line fit)",
        "posthoc_per_source": posthoc_per_source,
        "label_space": "Allen sid (strict canonical 309 fids)",
        "strict_309_json": STRICT_309_JSON,
        "n_strict_canonical": len(strict_sids),
        "n_shown": n_show,
        "min_samples_filter": MIN_SAMPLES,
        "axis_order_acrs": sorted_acrs,
        "axis_order_sids": [int(s) for s in sorted_sids],
        "axis_order_divisions": sorted_divs,
        "sample_count_in_order": counts_in_order.tolist(),
        "per_model": {
            m["key"]: {
                "label": m["label"],
                "source": m["source"],
                "posthoc": posthoc_per_source[m["source"]],
                "overall_rmse_um": results[m["key"]]["overall_rmse"],
                "n_samples_kept": results[m["key"]]["n_samples_kept"],
                "n_samples_total": results[m["key"]]["n_samples_total"],
                "per_sid_rmse_um_in_order": [
                    results[m["key"]]["per_sid_rmse"][s] for s in sorted_sids
                ],
            }
            for m in MODELS
        },
    }
    with open(out_json, "w") as f:
        json.dump(payload_out, f, indent=2)
    print(f"[+] wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
