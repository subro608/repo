"""Allen lp_eval — paired per-region RECALL scatter (anchor SSL × FT mode vs baselines).

Mirrors `plot_per_region_avg_anchor_vs_baselines_allen_75k.py` but the per-
region metric is **classification recall** (XYZ → atlas-voxel-label → per-class
accuracy at the 116 lp_eval fine classes) instead of mean Euclidean error.

For each anchor in {qv3, pdm, distc} × {fullft, cnnfr, fr} (9 anchors), emit
one 2×3 figure: anchor on x-axis, one of 6 Allen baselines on y-axis per panel,
dot per region colored by Allen CCF RGB, sized by √sample count, parity diagonal
+ median-shifted dotted line, all-region acronym labels.

Posthoc default: `gauss_weighted` (weighted-consensus only) — Pareto-dominant
for region-classification metrics (per memory feedback_posthoc_variant_for_classification).
`gauss_wcons_line` minimizes XYZ µm error but hurts bal_acc.

Inputs (all row-aligned to lp_eval `test` split, 473,976 samples):
    SSL ft_gauss : ray_results/Neurips_2026/<ssl_dir>/<ft_subdir>/gaussian_predictions.npz
    Baselines    : ray_results/Neurips_2026/baseline/preds_<key>.npz
                   + rival ViT/AnyNet npz files

Outputs (one per anchor, 9 total):
    ray_results/Neurips_2026/per_region_rmse_scatter/allen_75k_recall_panels/
        panel_per_region_recall_<ssl>_<ft>_vs_baselines_75k_allen[_labeled].png

Container: w2v2_cuda_cu128_ibl.sif (iblatlas for region.rgb; nrrd for atlas).
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
try:
    from adjustText import adjust_text
    _HAVE_ADJUSTTEXT = True
except ImportError:
    _HAVE_ADJUSTTEXT = False

import nrrd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ALPHABRAIN_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DSET_DIR = os.path.join(
    ALPHABRAIN_ROOT, "blind_localization/data/atlas_data/compact_atlas_lp_eval"
)
ATLAS_META_PATH = os.path.join(DSET_DIR, "metadata.pkl")
ANNOTATION_PATH = os.path.join(ALPHABRAIN_ROOT, "data/allen_ccf/annotation_25.nrrd")
STRUCTURE_TREE_PATH = os.path.join(ALPHABRAIN_ROOT, "data/allen_ccf/structure_tree.json")
META_CACHE_FID = os.path.join(SCRIPT_DIR, ".cache_lp_eval_test_meta_fid.npz")

NEURIPS_DIR = "${RESULTS_DIR}/Neurips_2026"
BASELINE_DIR = os.path.join(NEURIPS_DIR, "baseline")

VOXEL_SIZE = 25.0  # µm per voxel (Allen 25µm CCF)

SSL_VARIANTS = [
    {"key": "qv3",   "ssl_dir": "w2v2_75k_quantizer_best_v3",
     "label": "SSL-masked"},
    {"key": "pdm",   "ssl_dir": "w2v2_75k_probe_dist_v2_matched",
     "label": "within-probe channel dist-contrastive"},
    {"key": "distc", "ssl_dir": "w2v2_75k_distc_best",
     "label": "CCF distance-contrastive"},
]
FT_MODES = [
    {"key": "fullft", "subdir": "finetune_gaussian_fullft", "label": "Full FT"},
    {"key": "cnnfr",  "subdir": "finetune_gaussian",         "label": "CNN-frozen"},
    {"key": "fr",     "subdir": "finetune_gaussian_frozen",  "label": "Fully frozen"},
]
VSP_BASE = "${RIVAL_DIR}/ray_results/atlas_experiments/2026-04-22"

BASELINES = [
    {"key": "histgbm_band",  "label": "HistGBM / band power",  "color": "#FB5607",
     "source": "classical"},
    {"key": "knn_band",      "label": "kNN-5 / band power",    "color": "#8338EC",
     "source": "classical"},
    {"key": "knn_pca_psd",   "label": "kNN-5 / PCA(50) PSD",   "color": "#FFBE0B",
     "source": "classical"},
    {"key": "pca_ridge_psd", "label": "PCA+Ridge / PSD",       "color": "#06A77D",
     "source": "classical"},
    {"key": "vit",           "label": "ViT",                   "color": "#1F78B4",
     "source": "rival",
     "npz": f"{VSP_BASE}/vit_rival_xyz_hp_allen/gaussian_predictions.npz"},
    {"key": "anynet",        "label": "AnyNet",                "color": "#33A02C",
     "source": "rival",
     "npz": f"{VSP_BASE}/anynet_rival_xyz_hp_allen/gaussian_predictions.npz"},
]


# ── Per-sample meta cache (shared with RMSE script) ──────────────────────
def build_or_load_meta_cache(cache_path=META_CACHE_FID):
    if os.path.isfile(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        return z["fine_ids"], z["probes"], z["channels"], z["coords"]
    print(f"[*] building meta cache → {cache_path}", flush=True)
    fine_ids, probes, channels, coords = [], [], [], []
    for fold in range(1, 6):
        sd = os.path.join(DSET_DIR, f"test_fold{fold}")
        for f in sorted(os.listdir(sd)):
            if not f.startswith("samples_"):
                continue
            with open(os.path.join(sd, f), "rb") as fh:
                samples = pickle.load(fh)
            for s in samples:
                parts = str(s[1]).split("_")
                fine_ids.append(int(s[2]["fine_id"]))
                probes.append(parts[2])
                channels.append(parts[3])
                coords.append(np.asarray(s[3], dtype=np.float32))
    fine_ids = np.array(fine_ids, dtype=np.int64)
    probes = np.array(probes)
    channels = np.array(channels)
    coords = np.stack(coords).astype(np.float32)
    np.savez(cache_path, fine_ids=fine_ids, probes=probes,
             channels=channels, coords=coords)
    return fine_ids, probes, channels, coords


def verify_alignment(coords_cache, true_xyz, model_key, tol_um=1.0):
    if coords_cache.shape != true_xyz.shape:
        raise SystemExit(f"{model_key}: shape {coords_cache.shape} vs {true_xyz.shape}")
    diff = np.abs(coords_cache - true_xyz).max(axis=1)
    bad = int((diff > tol_um).sum())
    if bad > 0:
        raise SystemExit(
            f"{model_key}: meta/coord order mismatch — {bad}/{len(diff)} "
            f"samples differ by > {tol_um}µm. max={diff.max():.2f}µm")


# ── Atlas: 116-class label volume (sid-indexed) ──────────────────────────
def build_label_volume_sid_indexed(canonical_sids):
    """Build a label volume where each voxel maps to an index 0..115 in
    canonical_sids (sid-sorted) order, or -1 if no canonical fid covers it.

    Walks the structure tree from each annotation ID upward until it finds
    an ancestor whose ID matches one in canonical_sids. Also returns the
    max voxel index per axis (for in-bounds checks).
    """
    print("[*] loading CCF annotation …", flush=True)
    ann, _ = nrrd.read(ANNOTATION_PATH)
    print(f"    annotation shape: {ann.shape}", flush=True)
    tree = json.load(open(STRUCTURE_TREE_PATH))
    id2parent = {}
    for s in tree:
        path = [int(x) for x in s.get("structure_id_path", "").strip("/").split("/") if x]
        if len(path) >= 2:
            id2parent[s["id"]] = path[-2]

    sid_to_idx = {int(sid): i for i, sid in enumerate(canonical_sids)}
    cache = {0: -1}

    def resolve(sid):
        if sid in cache:
            return cache[sid]
        cur = int(sid)
        out = -1
        seen = set()
        while cur and cur not in seen:
            if cur in sid_to_idx:
                out = sid_to_idx[cur]
                break
            seen.add(cur)
            cur = id2parent.get(cur, 0)
        cache[sid] = out
        return out

    max_sid = int(ann.max())
    lookup = np.full(max_sid + 1, -1, dtype=np.int32)
    for s in np.unique(ann):
        lookup[int(s)] = resolve(int(s))
    label_volume = lookup[ann]
    return label_volume


def voxelize(xyz):
    return np.floor(xyz / VOXEL_SIZE).astype(np.int64)


def label_at_voxel(vox, label_volume):
    shape = np.array(label_volume.shape)
    in_b = np.all((vox >= 0) & (vox < shape), axis=1)
    out = np.full(len(vox), -1, dtype=np.int64)
    if in_b.any():
        v = vox[in_b]
        out[in_b] = label_volume[v[:, 0], v[:, 1], v[:, 2]]
    return out


# ── Posthoc refinement ────────────────────────────────────────────────────
def _group_indices(probes, channels):
    g = {}
    for i, key in enumerate(zip(probes, channels)):
        g.setdefault(key, []).append(i)
    return g


def refine_weighted_consensus(pred, stds, probes, channels):
    refined = pred.copy()
    for idxs in _group_indices(probes, channels).values():
        idx = np.asarray(idxs)
        p = pred[idx]; s = stds[idx]
        w = 1.0 / (s ** 2 + 1e-6)
        w_norm = w / w.sum(axis=0, keepdims=True)
        refined[idx] = (p * w_norm).sum(axis=0)
    return refined


def refine_line_projection(pred, probes, channels):
    key_to_idx = _group_indices(probes, channels)
    probe_to = {}
    for (p, c), idxs in key_to_idx.items():
        cent = pred[idxs[0]]
        probe_to.setdefault(p, {})[c] = (cent, np.asarray(idxs))
    refined = pred.copy()
    for pid, chans in probe_to.items():
        cents = np.array([v[0] for v in chans.values()])
        if len(cents) < 3:
            for ch, (cent, idxs) in chans.items():
                refined[idxs] = cent
            continue
        pca = PCA(n_components=1)
        pca.fit(cents)
        center = cents.mean(axis=0)
        direction = pca.components_[0]
        for ch, (cent, idxs) in chans.items():
            t = float(np.dot(cent - center, direction))
            refined[idxs] = center + t * direction
    return refined


def apply_posthoc(pred, stds, probes, channels, key):
    if key == "raw":
        return pred
    g = refine_weighted_consensus(pred, stds, probes, channels)
    if key == "gauss_weighted":
        return g
    if key == "gauss_wcons_line":
        return refine_line_projection(g, probes, channels)
    raise ValueError(f"unknown posthoc key: {key}")


# ── Per-region recall ─────────────────────────────────────────────────────
def per_region_recall(true_lbl, pred_lbl, n_regions):
    """Recall per region index (0..n_regions-1). NaN if no true samples."""
    out = np.full(n_regions, np.nan, dtype=np.float64)
    valid = true_lbl >= 0
    for c in range(n_regions):
        m = valid & (true_lbl == c)
        n = int(m.sum())
        if n > 0:
            out[c] = float((pred_lbl[m] == c).sum()) / n
    return out


def model_recall(npz_path, coords_cache, probes, channels, model_key,
                 label_volume, n_regions, posthoc_key):
    d = np.load(npz_path)
    pred = d["preds"].astype(np.float32)
    true = d["true"].astype(np.float32)
    stds = d["stds"].astype(np.float32)
    verify_alignment(coords_cache, true, model_key)
    pred_post = apply_posthoc(pred, stds, probes, channels, posthoc_key)
    true_lbl = label_at_voxel(voxelize(true), label_volume)
    pred_lbl = label_at_voxel(voxelize(pred_post), label_volume)
    return per_region_recall(true_lbl, pred_lbl, n_regions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.join(NEURIPS_DIR,
                                         "per_region_rmse_scatter",
                                         "allen_75k_recall_panels"))
    ap.add_argument("--scale_label", default="75k")
    ap.add_argument("--posthoc_key",
                    choices=["gauss_weighted", "gauss_wcons_line", "raw"],
                    default="gauss_wcons_line")
    ap.add_argument("--label_all", action="store_true",
                    help="suffix output filename with '_labeled' (cosmetic; "
                         "all regions are always labeled)")
    ap.add_argument("--axis_scale", choices=["linear", "log", "symlog"],
                    default="linear",
                    help="axis scale for recall (recall is in [0,1]); "
                         "log uses a floor of 1e-3 and clips zeros to it")
    ap.add_argument("--axis_floor", type=float, default=1e-3,
                    help="lower bound for log/symlog axes; values <= floor "
                         "get clipped to floor")
    ap.add_argument("--anchors", default="all",
                    help="comma-separated 'ssl_ft' keys or 'all' for all 9")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # ── Load metadata + per-sample cache ─────────────────────────────────
    print("[*] Loading lp_eval metadata + per-sample cache…", flush=True)
    meta = pickle.load(open(ATLAS_META_PATH, "rb"))
    fid_to_acr = {int(k): str(v) for k, v in meta["fine_id_to_acr"].items()}
    canonical_sids = sorted(fid_to_acr.keys())
    sid_arr = np.array(canonical_sids, dtype=np.int64)
    n_regions = len(canonical_sids)

    fine_ids, probes, channels, coords_cache = build_or_load_meta_cache()
    print(f"    cache rows: {len(fine_ids):,}  n_regions={n_regions}", flush=True)

    # ── iblatlas for region RGB + acronym ────────────────────────────────
    print("[*] Loading iblatlas AllenAtlas for region RGB…", flush=True)
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(res_um=25)
    ids_arr = np.asarray(ba.regions.id)
    rgb_arr = np.asarray(ba.regions.rgb)
    acr_arr = np.asarray(ba.regions.acronym)
    sid_to_rgb = {}; sid_to_acr = {}
    for sid in canonical_sids:
        ix = np.where(ids_arr == sid)[0]
        sid_to_rgb[sid] = (rgb_arr[ix[0]].astype(np.uint8) if len(ix)
                           else np.array([200, 200, 200], dtype=np.uint8))
        sid_to_acr[sid] = (fid_to_acr.get(sid)
                           or (str(acr_arr[ix[0]]) if len(ix) else f"sid{sid}"))
    rgb_per_region = np.stack(
        [sid_to_rgb[s].astype(np.float32) / 255.0 for s in canonical_sids])
    acr_per_region = [sid_to_acr[s] for s in canonical_sids]

    # ── Build sid-indexed atlas label volume (parent-walk to canonical) ──
    label_volume = build_label_volume_sid_indexed(canonical_sids)

    # ── Per-region sample counts (from true fine_ids cache) ──────────────
    counts = np.zeros(n_regions, dtype=np.int64)
    for i, s in enumerate(canonical_sids):
        counts[i] = int((fine_ids == s).sum())

    # ── Compute recall arrays for all baseline models once ───────────────
    print(f"[*] Computing baseline recall arrays (posthoc={args.posthoc_key})…",
          flush=True)
    base_recall = {}
    for b in BASELINES:
        t0 = time.time()
        if b["source"] == "rival":
            npz = b["npz"]
        else:
            npz = os.path.join(BASELINE_DIR, f"preds_{b['key']}.npz")
        if not os.path.isfile(npz):
            print(f"[!] missing baseline {npz} — skipping {b['key']}", flush=True)
            base_recall[b["key"]] = None
            continue
        rec = model_recall(npz, coords_cache, probes, channels, b["key"],
                           label_volume, n_regions, args.posthoc_key)
        base_recall[b["key"]] = rec
        bal = float(np.nanmean(rec))
        print(f"    {b['key']}: bal_recall={bal:.4f}  ({time.time()-t0:.1f}s)",
              flush=True)

    # ── Resolve anchor list ──────────────────────────────────────────────
    if args.anchors == "all":
        anchor_pairs = [(s["key"], f["key"]) for s in SSL_VARIANTS for f in FT_MODES]
    else:
        anchor_pairs = []
        for tok in args.anchors.split(","):
            tok = tok.strip()
            ssl, ft = tok.split("_", 1) if "_" in tok else (None, None)
            if ssl is None or ssl not in {s["key"] for s in SSL_VARIANTS} \
                    or ft not in {f["key"] for f in FT_MODES}:
                raise SystemExit(f"bad anchor token: {tok!r} "
                                 f"(expected ssl_ft like qv3_fullft)")
            anchor_pairs.append((ssl, ft))

    # Dot size ∝ √(samples per region).
    SIZE_MIN, SIZE_MAX = 8.0, 80.0
    sqrt_counts = np.sqrt(counts.astype(np.float64))
    sqrt_max = float(sqrt_counts.max()) if sqrt_counts.max() > 0 else 1.0
    sizes = SIZE_MIN + (SIZE_MAX - SIZE_MIN) * (sqrt_counts / sqrt_max)
    nz = counts[counts > 0]
    legend_counts = sorted({int(round(np.percentile(nz, p) / 100) * 100)
                            for p in (25, 50, 95)})
    legend_counts = [c for c in legend_counts if c > 0]

    # ── For each anchor, build 2×3 figure ───────────────────────────────
    for (ssl_key, ft_key) in anchor_pairs:
        ssl = next(s for s in SSL_VARIANTS if s["key"] == ssl_key)
        ft  = next(f for f in FT_MODES     if f["key"] == ft_key)
        npz = os.path.join(NEURIPS_DIR, ssl["ssl_dir"], ft["subdir"],
                           "gaussian_predictions.npz")
        if not os.path.isfile(npz):
            print(f"[!] missing {npz} — skipping", flush=True)
            continue

        print(f"[*] anchor {ssl_key}/{ft_key}", flush=True)
        anchor_rec = model_recall(npz, coords_cache, probes, channels,
                                  f"{ssl_key}_{ft_key}",
                                  label_volume, n_regions, args.posthoc_key)
        anchor_bal = float(np.nanmean(anchor_rec))
        print(f"    anchor bal_recall={anchor_bal:.4f}", flush=True)

        # Recall is bounded [0, 1].
        rec_max = 1.0
        floor = args.axis_floor
        is_log = args.axis_scale == "log"
        is_symlog = args.axis_scale == "symlog"
        ax_lo = floor if is_log else 0.0

        # Optional clip for log axis (zeros → floor so they render at lower bound)
        if is_log:
            anchor_plot = np.where(anchor_rec > floor, anchor_rec, floor)
        else:
            anchor_plot = anchor_rec

        fig, axes = plt.subplots(2, 3, figsize=(21, 14))
        axes_f = axes.flatten()
        valid_global = (counts > 0) & np.isfinite(anchor_rec)

        for ax, b in zip(axes_f[:len(BASELINES)], BASELINES):
            o_rec = base_recall.get(b["key"])
            if o_rec is None:
                ax.text(0.5, 0.5, f"missing {b['key']}", ha="center", va="center",
                        transform=ax.transAxes); continue
            valid = valid_global & np.isfinite(o_rec)
            n_valid = int(valid.sum())
            if n_valid == 0:
                ax.text(0.5, 0.5, "no valid regions", ha="center", va="center",
                        transform=ax.transAxes); continue
            delta = o_rec - anchor_rec
            med_d = float(np.nanmedian(delta[valid]))

            o_plot = np.where(o_rec > floor, o_rec, floor) if is_log else o_rec

            ax.plot([ax_lo, rec_max], [ax_lo, rec_max], color="black",
                    linestyle="--", linewidth=1.0, alpha=0.7, zorder=4)
            if not is_log:
                ax.plot([ax_lo, rec_max], [ax_lo + med_d, rec_max + med_d],
                        color="black", linestyle=":", linewidth=1.0, alpha=0.8,
                        zorder=4)

            ax.scatter(anchor_plot[valid], o_plot[valid],
                       s=sizes[valid],
                       c=rgb_per_region[valid],
                       edgecolor="black",
                       linewidths=0.3,
                       alpha=0.92, zorder=5)

            valid_idx = np.where(valid)[0]
            label_texts = []
            for i in valid_idx:
                rgb = rgb_per_region[i]
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                txt_rgb = rgb if lum < 0.55 else rgb * 0.45
                if _HAVE_ADJUSTTEXT:
                    t = ax.text(anchor_plot[i], o_plot[i], acr_per_region[i],
                                fontsize=4.8, color=tuple(txt_rgb),
                                fontweight="bold", zorder=9, alpha=0.95,
                                ha="center", va="center")
                    label_texts.append(t)
                else:
                    ax.annotate(acr_per_region[i],
                                xy=(anchor_plot[i], o_plot[i]),
                                xytext=(2, 1), textcoords="offset points",
                                fontsize=4.0, color=tuple(txt_rgb),
                                alpha=0.9, zorder=9, fontweight="bold")
            if _HAVE_ADJUSTTEXT and label_texts:
                adjust_text(label_texts, ax=ax,
                            expand=(1.05, 1.1),
                            force_text=(0.35, 0.45),
                            force_static=(0.10, 0.18),
                            arrowprops=None,
                            time_lim=8.0)

            ax.text(0.025, 0.975,
                    f"median Δ = {med_d:+.3f}",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=9.0,
                    bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.6",
                              pad=0.3))

            ax.set_xlim(ax_lo, rec_max)
            ax.set_ylim(ax_lo, rec_max)
            if is_log:
                ax.set_xscale("log")
                ax.set_yscale("log")
            elif is_symlog:
                ax.set_xscale("symlog", linthresh=floor)
                ax.set_yscale("symlog", linthresh=floor)
            ax.set_aspect("equal", adjustable="box")
            anchor_label = f"{ssl['label']} · {ft['label']}"
            ax.set_xlabel(f"{anchor_label} — per-region recall", fontsize=9)
            ax.set_ylabel(f"{b['label']} — per-region recall", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.25)
            ax.set_title(f"{anchor_label}  vs  {b['label']}",
                         fontsize=10, color=b["color"], fontweight="bold")

        # ── Size legend on first panel ──────────────────────────────────
        if legend_counts:
            ref_sizes = [
                SIZE_MIN + (SIZE_MAX - SIZE_MIN) * (np.sqrt(c) / sqrt_max)
                for c in legend_counts
            ]
            handles = [
                plt.scatter([], [], s=s, color="0.4", edgecolor="black",
                            linewidth=0.3, alpha=0.85,
                            label=f"{c:,} samples")
                for s, c in zip(ref_sizes, legend_counts)
            ]
            axes_f[0].legend(handles=handles, loc="lower right",
                              fontsize=7, framealpha=0.85,
                              title="region size (samples)",
                              title_fontsize=7, labelspacing=1.0,
                              borderpad=0.6)

        for ax_extra in axes_f[len(BASELINES):]:
            ax_extra.axis("off")

        anchor_label = f"{ssl['label']} · {ft['label']}"
        fig.suptitle(
            f"Allen lp_eval — per-region recall (XYZ → atlas-lookup, "
            f"posthoc={args.posthoc_key})  "
            f"(anchor: w2v2 {args.scale_label} · {anchor_label})",
            fontsize=13, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        extra_lab = "_labeled" if args.label_all else ""
        extra_scale = f"_{args.axis_scale}" if args.axis_scale != "linear" else ""
        out = os.path.join(
            args.out_dir,
            f"panel_per_region_recall_{ssl_key}_{ft_key}_vs_baselines_"
            f"{args.scale_label}_allen{extra_scale}{extra_lab}.png")
        fig.savefig(out, dpi=240, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close(fig)
        print(f"[+] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
