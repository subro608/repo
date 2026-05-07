#!/usr/bin/env python3
"""
Radius-ball top-k balanced accuracy for w2v2 ft_gauss models.

Covers three fine-tune configurations via --finetune:
    frozen      : finetune_gaussian_frozen/   (head only, backbone + CNN frozen)
    cnn_frozen  : finetune_gaussian/          (head + transformer, CNN frozen)   [default]
    fullft      : finetune_gaussian_fullft/   (head + transformer + CNN)

Metric (sweep r ∈ {10, 20, ..., 1000} µm):
    - For each sample, take pred_xyz from ft_gauss μ (or refined "gauss_weighted"
      for --mode posthoc).
    - top-k candidate labels at radius r = the set of 116-class fine labels whose
      atlas voxels lie within r µm of pred_xyz.
    - HIT if true fine label ∈ candidate set at radius r, i.e. the minimum µm
      distance from pred voxel to any voxel whose 116-class label equals the
      true label is ≤ r.
    - Balanced accuracy = mean over the 116 fine classes of per-class recall.

Algorithm:
    Build a per-class cKDTree of voxel indices (extracted once from the atlas
    label volume), then query nearest-voxel-of-true-class per sample. The exact
    min distance is computed once per sample; every radius threshold is then a
    trivial comparison. This replaces the earlier brute-force voxel-offset
    iteration, which was intractable beyond ~100 µm.

True label = atlas lookup of TRUE xyz (same pipeline that generates eval-time
labels; sanity-checked to give 100% bal_acc when pred == true).

Inputs: 15 models × 3 fine-tune configurations at
  ray_results/Neurips_2026/w2v2_{scale}_{variant}/{subdir}/gaussian_predictions.npz
      → keys preds (N,3), true (N,3), stds (N,3)

Outputs (tag = "_fullyfrozen" | "" | "_fullft" for frozen / cnn_frozen / fullft):
    ray_results/Neurips_2026/radius_balacc_w2v2_frozen/
        radius_balacc_w2v2_{distc,probe_dist,quantizer}{tag}{mode}.png
        radius_balacc_all_variants{tag}{mode}.png
        radius_balacc_w2v2_frozen_results{tag}{mode}.json
"""
import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from eval_ft_gauss_depth_bal_acc import DepthAtlasLookup  # noqa: E402

DSET_DIR = os.path.join(
    os.environ.get("DATA_DIR", os.path.join(REPO_ROOT, "data")),
    "atlas_data", "compact_atlas_lp_eval",
)
ATLAS_META_PATH = os.path.join(DSET_DIR, "metadata.pkl")
SCALES = ["5k", "25k", "75k", "240k", "1M"]
SCALE_COLORS = {"5k": "#AEC7E8", "25k": "#1F77B4", "75k": "#2CA02C",
                "240k": "#FF7F0E", "1M": "#D62728"}
SCALE_MARKERS = {"5k": "o", "25k": "s", "75k": "D", "240k": "^", "1M": "P"}

VARIANTS = {
    "distc":      ("w2v2_{scale}_distc_best",            "W2V2 dist_c_CCF"),
    "probe_dist": ("w2v2_{scale}_probe_dist_v2_matched", "W2V2 probe_dist"),
    "quantizer":  ("w2v2_{scale}_quantizer_best_v3",     "W2V2 ssl_masked"),
}

# Fine-tune configuration → (subdir, human label, filename tag, posthoc_subdir).
# posthoc_subdir is the row-specific refine_posthoc output dir created by
# refine_xyz_posthoc.py --gauss-subdir <row>.
FINETUNE = {
    "frozen":     ("finetune_gaussian_frozen", "fully frozen (head only)",   "_fullyfrozen",
                   "refine_posthoc_fullyfrozen"),
    "cnn_frozen": ("finetune_gaussian",        "CNN frozen",                 "",
                   "refine_posthoc"),
    "fullft":     ("finetune_gaussian_fullft", "full fine-tuning",           "_fullft",
                   "refine_posthoc_fullft"),
}

# When --latest is set, ft_subdir is overridden per variant *only* if the
# variant has a *_latest dir built (currently: probe_dist only). Other
# variants fall back to the default subdir from FINETUNE.
LATEST_FT_SUBDIR = {
    "frozen":     "finetune_gaussian_frozen_latest",
    "cnn_frozen": "finetune_gaussian_latest",
    "fullft":     "finetune_gaussian_fullft_latest",
}
LATEST_VARIANTS = {"probe_dist"}

# Mode selects raw ft_gauss μ vs. post-hoc refined predictions. The posthoc
# file name is fixed; the subdir is row-specific (see FINETUNE) and composed
# by main(). For raw mode we read gaussian_predictions.npz from the ft_subdir.
# For posthoc mode the dict key inside refined_predictions.npz is selected
# at runtime via --posthoc-key (see POSTHOC_KEYS).
MODES = {
    "raw":     ("gaussian_predictions.npz",  "preds",          "raw ft_gauss μ"),
    "posthoc": ("refined_predictions.npz",   "gauss_weighted", "post-hoc"),
}

# Available post-hoc refinement keys inside refined_predictions.npz (produced
# by refine_xyz_posthoc.py). filename_tag is appended after the existing
# `_posthoc` mode tag — empty for the historical default to preserve filenames.
POSTHOC_KEYS = {
    "gauss_weighted":         ("",      "weighted (inverse-σ²)"),
    "gauss_wcons_line":       ("_line", "weighted + PCA line"),
    "gauss_wcons_depth_regr": ("_dr",   "weighted + depth regression"),
}

RADII = list(range(10, 1001, 10))   # 10, 20, ..., 1000 µm
VOXEL_SIZE = 25.0                   # µm per voxel (Allen 25µm atlas)

# Classical-feature baselines (scale-agnostic; same curve on every subplot).
# Each entry: (npz_filename, plot_label, color, marker)
BASELINES = [
    ("preds_knn_pca_psd.npz",  "baseline: kNN / PCA-PSD",  "#C1272D", "v"),
    ("preds_knn_band.npz",     "baseline: kNN / band power", "#8B1A1A", "^"),
    ("preds_histgbm_band.npz", "baseline: HistGBM / band",  "#4A0A0A", "D"),
]


# ── Label volume + per-class KDTree ─────────────────────────────────────────

def build_sid_to_label(meta_path):
    """structure_id → effective 116-class label_id; returns (dict, n_classes)."""
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    fine_id_to_acr = meta["fine_id_to_acr"]
    all_acrs = sorted(set(fine_id_to_acr.values()))
    effective_label_map = {acr: i for i, acr in enumerate(all_acrs)}
    sid_to_label = {sid: effective_label_map[acr]
                    for sid, acr in fine_id_to_acr.items()}
    return sid_to_label, len(all_acrs)


def walk_to_label(sid, atlas, sid_to_label, cache):
    """Walk ancestors until we hit a structure with a known 116-class label."""
    if sid in cache:
        return cache[sid]
    cur = int(sid)
    out = -1
    while cur is not None and cur != 0:
        if cur in sid_to_label:
            out = sid_to_label[cur]
            break
        cur = atlas._parent.get(cur)
    cache[sid] = out
    return out


def build_label_volume(annotation, atlas, sid_to_label):
    """annotation (shape X,Y,Z of structure_ids) → label_volume (int32) with
    effective 116-class label per voxel, -1 for unmapped or background."""
    max_sid = int(annotation.max())
    cache = {0: -1}
    unique_sids = np.unique(annotation)
    for s in unique_sids:
        walk_to_label(int(s), atlas, sid_to_label, cache)
    lookup = np.full(max_sid + 1, -1, dtype=np.int32)
    for s in unique_sids:
        lookup[int(s)] = cache[int(s)]
    return lookup[annotation]


def build_class_trees(label_volume, n_classes):
    """Build one cKDTree of voxel indices per 116-class label. Returns dict
    class_id → cKDTree in voxel-index space (distance ×VOXEL_SIZE = µm)."""
    valid_mask = label_volume >= 0
    coords = np.argwhere(valid_mask).astype(np.float32)    # (V_valid, 3)
    labs = label_volume[valid_mask]                         # (V_valid,)
    order = np.argsort(labs, kind="stable")
    coords = coords[order]
    labs = labs[order]
    boundaries = np.searchsorted(labs, np.arange(n_classes + 1))
    trees = {}
    for c in range(n_classes):
        start, end = boundaries[c], boundaries[c + 1]
        if end > start:
            trees[c] = cKDTree(coords[start:end])
    return trees


def compute_label_at_voxel(voxels, label_volume):
    """voxels (N,3) int → label_id (N,) with -1 for OOB."""
    shape = np.array(label_volume.shape)
    in_bounds = np.all((voxels >= 0) & (voxels < shape), axis=1)
    labels = np.full(len(voxels), -1, dtype=np.int64)
    if in_bounds.any():
        v = voxels[in_bounds]
        labels[in_bounds] = label_volume[v[:, 0], v[:, 1], v[:, 2]]
    return labels


def query_min_dist_to_true_label(pred_vox, true_label, trees, n_classes):
    """Per-sample minimum µm distance from pred_vox[i] to any voxel with
    label == true_label[i]. Returns (N,) float32 with inf where unmatched
    (true_label < 0, or no voxel of that class exists)."""
    N = len(pred_vox)
    hit_dist = np.full(N, np.inf, dtype=np.float32)
    pred_vox_f = pred_vox.astype(np.float32)
    unique_labels = np.unique(true_label[true_label >= 0])
    for c in unique_labels:
        idx = np.flatnonzero(true_label == c)
        if c not in trees:
            continue
        dists, _ = trees[int(c)].query(pred_vox_f[idx], k=1)
        hit_dist[idx] = dists.astype(np.float32) * VOXEL_SIZE
    return hit_dist


def _per_radius_balacc(hit_dist, true_label, n_classes, radii):
    valid = true_label >= 0
    out = {}
    for r in radii:
        hit = (hit_dist <= r) & valid
        per_class = np.full(n_classes, np.nan, dtype=np.float32)
        for c in range(n_classes):
            m = (true_label == c) & valid
            if m.sum() > 0:
                per_class[c] = hit[m].mean()
        have = ~np.isnan(per_class)
        bal_acc = float(per_class[have].mean()) if have.any() else 0.0
        overall = float(hit.sum() / valid.sum()) if valid.sum() > 0 else 0.0
        out[str(r)] = {
            "bal_acc": bal_acc,
            "overall_acc": overall,
            "n_classes_present": int(have.sum()),
        }
    return out


def evaluate_model(npz_path, label_volume, trees, n_classes, radii,
                   pred_key="preds", compute_null=True, null_seed=42):
    d = np.load(npz_path, allow_pickle=True)
    pred_xyz = d[pred_key].astype(np.float32)
    true_xyz = d["true"].astype(np.float32)
    N = len(pred_xyz)

    pred_vox = np.floor(pred_xyz / VOXEL_SIZE).astype(np.int64)
    true_vox = np.floor(true_xyz / VOXEL_SIZE).astype(np.int64)
    true_label = compute_label_at_voxel(true_vox, label_volume)

    hit_dist = query_min_dist_to_true_label(pred_vox, true_label, trees, n_classes)
    per_radius = _per_radius_balacc(hit_dist, true_label, n_classes, radii)

    null_per_radius = None
    if compute_null:
        rng = np.random.default_rng(null_seed)
        valid_idx = np.flatnonzero(true_label >= 0)
        perm = rng.permutation(len(valid_idx))
        shuffled_vox = pred_vox.copy()
        shuffled_vox[valid_idx] = pred_vox[valid_idx[perm]]
        null_hit_dist = query_min_dist_to_true_label(shuffled_vox, true_label,
                                                     trees, n_classes)
        null_per_radius = _per_radius_balacc(null_hit_dist, true_label,
                                             n_classes, radii)

    mean_err = float(np.linalg.norm(pred_xyz - true_xyz, axis=1).mean())
    return {
        "n_samples": int(N),
        "n_valid": int((true_label >= 0).sum()),
        "n_classes_total": int(n_classes),
        "mean_err_um": mean_err,
        "per_radius": per_radius,
        "chance_per_radius": null_per_radius,
    }


# ── Plots ───────────────────────────────────────────────────────────────────

def _mean_chance_curve(variant_results):
    chance_curves = []
    for scale in SCALES:
        res = variant_results.get(scale)
        if not res or res.get("chance_per_radius") is None:
            continue
        chance_curves.append([res["chance_per_radius"][str(r)]["bal_acc"] * 100
                              for r in RADII])
    if not chance_curves:
        return None, 0
    return np.mean(np.array(chance_curves), axis=0), len(chance_curves)


def _xticks(radii):
    """Sparser major ticks across 10..1000 µm."""
    return [r for r in radii if r in (10, 50, 100, 200, 400, 600, 800, 1000)]


def _overlay_baselines(ax, baseline_results, show_labels):
    """Draw each classical baseline curve on ax; labels only on first subplot."""
    for (fname, label, color, marker), res in baseline_results:
        if res is None:
            continue
        ys = [res["per_radius"][str(r)]["bal_acc"] * 100 for r in RADII]
        ax.plot(RADII, ys, color=color, linestyle="--", linewidth=1.5,
                marker=marker, markersize=5, markevery=5,
                label=label if show_labels else None)


def plot_per_variant(all_results, n_classes, output_dir, tag, title_suffix, dpi=300,
                     hf_result=None, baseline_results=None):
    for vkey, (_, label) in VARIANTS.items():
        fig, ax = plt.subplots(figsize=(9, 6))
        for scale in SCALES:
            res = all_results.get(vkey, {}).get(scale)
            if not res:
                continue
            ys = [res["per_radius"][str(r)]["bal_acc"] * 100 for r in RADII]
            ax.plot(RADII, ys,
                    color=SCALE_COLORS[scale], marker=SCALE_MARKERS[scale],
                    linewidth=2, markersize=6, markevery=5,
                    label=f"{scale} (mean_err={res['mean_err_um']:.0f}µm)")
        chance_ys, n_used = _mean_chance_curve(all_results.get(vkey, {}))
        if chance_ys is not None:
            ax.plot(RADII, chance_ys, color="gray", linestyle="--", linewidth=1.5,
                    marker="x", markersize=5, markevery=5,
                    label=f"shuffle-null (mean of {n_used} scales)")
        if hf_result is not None:
            ys = [hf_result["per_radius"][str(r)]["bal_acc"] * 100 for r in RADII]
            ax.plot(RADII, ys, color="black", linestyle=":", linewidth=2.5,
                    marker="s", markersize=6, markevery=5,
                    label=f"HF pretrained (no-LFP-SSL) mean_err={hf_result['mean_err_um']:.0f}µm")
        if baseline_results:
            _overlay_baselines(ax, baseline_results, show_labels=True)
        ax.set_xlabel("Radius r (µm)", fontsize=12)
        ax.set_ylabel(f"Balanced accuracy across {n_classes} classes (%)", fontsize=12)
        ax.set_title(f"{label} — top-k within-r-ball bal_acc vs radius [{title_suffix}]",
                     fontsize=13)
        ax.set_xlim(10, 1000)
        ax.set_xticks(_xticks(RADII))
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=10, title="pretrain scale")
        plt.tight_layout()
        out = os.path.join(output_dir, f"radius_balacc_w2v2_{vkey}{tag}.png")
        plt.savefig(out, dpi=dpi)
        plt.close(fig)
        print(f"  saved {out}")


def plot_all_variants(all_results, n_classes, output_dir, tag, title_suffix, dpi=300,
                      hf_result=None, baseline_results=None):
    fig, axes = plt.subplots(1, len(VARIANTS), figsize=(6 * len(VARIANTS), 5), sharey=True)
    for ax, (vkey, (_, label)) in zip(axes, VARIANTS.items()):
        for scale in SCALES:
            res = all_results.get(vkey, {}).get(scale)
            if not res:
                continue
            ys = [res["per_radius"][str(r)]["bal_acc"] * 100 for r in RADII]
            ax.plot(RADII, ys, color=SCALE_COLORS[scale],
                    marker=SCALE_MARKERS[scale], linewidth=2, markersize=5,
                    markevery=5,
                    label=scale if vkey == list(VARIANTS)[0] else None)
        chance_ys, n_used = _mean_chance_curve(all_results.get(vkey, {}))
        if chance_ys is not None:
            ax.plot(RADII, chance_ys, color="gray", linestyle="--", linewidth=1.5,
                    marker="x", markersize=4, markevery=5,
                    label="shuffle-null" if vkey == list(VARIANTS)[0] else None)
        if hf_result is not None:
            ys = [hf_result["per_radius"][str(r)]["bal_acc"] * 100 for r in RADII]
            ax.plot(RADII, ys, color="black", linestyle=":", linewidth=2.5,
                    marker="s", markersize=5, markevery=5,
                    label="HF pretrained" if vkey == list(VARIANTS)[0] else None)
        if baseline_results:
            _overlay_baselines(ax, baseline_results,
                              show_labels=(vkey == list(VARIANTS)[0]))
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Radius r (µm)")
        ax.set_xlim(10, 1000)
        ax.set_xticks(_xticks(RADII))
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(f"Bal acc over {n_classes} classes (%)")
    axes[0].legend(loc="upper left", fontsize=9, title="scale")
    fig.suptitle(f"w2v2 ft_gauss — {title_suffix}", fontsize=13, y=1.02)
    plt.tight_layout()
    out = os.path.join(output_dir, f"radius_balacc_all_variants{tag}.png")
    plt.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"  saved {out}")


# ── Driver ──────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026"))
    ap.add_argument("--output_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/radius_balacc_w2v2_frozen"))
    ap.add_argument("--finetune", choices=list(FINETUNE), default="cnn_frozen",
                    help="which fine-tune configuration's predictions to score")
    ap.add_argument("--mode", choices=list(MODES), default="raw",
                    help="raw = ft_gauss μ; posthoc = refined predictions "
                         "(key selected by --posthoc-key)")
    ap.add_argument("--posthoc-key", choices=list(POSTHOC_KEYS),
                    default="gauss_weighted",
                    help="which refinement key to read from "
                         "refined_predictions.npz when --mode posthoc. "
                         "gauss_weighted = inverse-σ² channel consensus only "
                         "(default; preserves historical filenames). "
                         "gauss_wcons_line = + PCA line through channel "
                         "centroids. gauss_wcons_depth_regr = + line fit on "
                         "known probe_vertical_position (full posthoc pipeline).")
    ap.add_argument("--tag", default=None,
                    help="override filename tag (default auto from finetune+mode)")
    ap.add_argument("--latest", action="store_true",
                    help="use *_latest ft_gauss subdirs for variants in "
                         "LATEST_VARIANTS (currently: probe_dist); other "
                         "variants fall back to default ft_subdir. Output is "
                         "auto-routed to <output_dir>/latest/ unless --output_dir "
                         "is set explicitly.")
    ap.add_argument("--hf_pretrained_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/w2v2_pretrained_hf"),
                    help="root of HF-pretrained w2v2 ft_gauss outputs "
                         "(uses same {ft_subdir}/{npz_name} layout); empty to disable")
    ap.add_argument("--baselines_dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/baseline"),
                    help="dir holding classical baseline pred npz files "
                         "(kNN/PCA-PSD, kNN/band, HistGBM/band); empty to disable")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    ft_subdir, ft_label, ft_tag, posthoc_subdir = FINETUNE[args.finetune]
    npz_name, default_pred_key, mode_label = MODES[args.mode]
    if args.mode == "posthoc":
        pred_key = args.posthoc_key
        posthoc_key_tag, posthoc_key_label = POSTHOC_KEYS[args.posthoc_key]
        mode_label = f"post-hoc ({posthoc_key_label})"
    else:
        pred_key = default_pred_key
        posthoc_key_tag = ""
    mode_tag = "" if args.mode == "raw" else f"_{args.mode}{posthoc_key_tag}"
    if args.latest and args.mode != "raw":
        # No refine_posthoc_*_latest dirs exist — running posthoc with --latest
        # would silently read the valloss-checkpoint posthoc files and tag the
        # output as `_latest`, which is provenance corruption. Refuse.
        ap.error("--latest is only supported with --mode raw "
                 "(refine_posthoc_*_latest dirs do not exist)")
    latest_tag = "_latest" if args.latest else ""
    tag = args.tag if args.tag is not None else f"{ft_tag}{mode_tag}{latest_tag}"
    title_suffix = f"{ft_label}; {mode_label}{' (latest.pt)' if args.latest else ''}"
    if args.latest and args.output_dir == ap.get_default("output_dir"):
        args.output_dir = os.path.join(args.output_dir, "latest")
    latest_ft_subdir = LATEST_FT_SUBDIR[args.finetune] if args.latest else None
    print(f"Finetune = {args.finetune} (subdir={ft_subdir}"
          f"{f', latest={latest_ft_subdir} for {sorted(LATEST_VARIANTS)}' if args.latest else ''})")
    if args.mode == "raw":
        print(f"Mode     = raw     (npz=<ft_subdir>/{npz_name}, key={pred_key})")
    else:
        print(f"Mode     = posthoc (npz={posthoc_subdir}/{npz_name}, key={pred_key})")
    print(f"Output dir = {args.output_dir}")
    print(f"Output tag = '{tag}'")

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading atlas + label map ...")
    atlas = DepthAtlasLookup()
    annotation = atlas.annotation
    sid_to_label, n_classes = build_sid_to_label(ATLAS_META_PATH)
    print(f"  n_classes = {n_classes}; annotation shape = {annotation.shape}")

    print("Building label volume ...")
    label_volume = build_label_volume(annotation, atlas, sid_to_label)
    n_valid_voxels = int((label_volume >= 0).sum())
    print(f"  label volume: {n_valid_voxels} valid voxels "
          f"({100.0 * n_valid_voxels / label_volume.size:.2f}% of {label_volume.size})")

    print("Building per-class KDTrees ...")
    trees = build_class_trees(label_volume, n_classes)
    print(f"  built {len(trees)}/{n_classes} KDTrees "
          f"(classes with zero voxels are skipped)")

    all_results = defaultdict(dict)
    missing = []
    for vkey, (dir_tmpl, label) in VARIANTS.items():
        print(f"\n=== {label}  [{ft_label}, {mode_label}] ===")
        # Per-variant ft_subdir override when --latest is on (only for variants
        # that have *_latest dirs built; others fall back to the default).
        if args.latest and vkey in LATEST_VARIANTS:
            this_ft_subdir = latest_ft_subdir
            print(f"    [latest] using {this_ft_subdir}/")
        else:
            this_ft_subdir = ft_subdir
        for scale in SCALES:
            model_dir = os.path.join(args.results_dir, dir_tmpl.format(scale=scale))
            if args.mode == "raw":
                npz = os.path.join(model_dir, this_ft_subdir, npz_name)
            else:
                npz = os.path.join(model_dir, posthoc_subdir, npz_name)
            if not os.path.exists(npz):
                print(f"  [{scale}] MISSING {npz}")
                missing.append(npz)
                continue
            print(f"  [{scale}] evaluating {npz}")
            try:
                res = evaluate_model(npz, label_volume, trees, n_classes,
                                     RADII, pred_key=pred_key)
            except (OSError, ValueError, KeyError, EOFError) as e:
                print(f"    load/eval failed: {e.__class__.__name__}: {e}")
                missing.append(npz)
                continue
            all_results[vkey][scale] = res
            r100 = res["per_radius"]["100"]["bal_acc"] * 100
            r500 = res["per_radius"]["500"]["bal_acc"] * 100
            r1000 = res["per_radius"]["1000"]["bal_acc"] * 100
            print(f"    mean_err={res['mean_err_um']:.1f}µm  "
                  f"bal_acc@100={r100:.2f}%  @500={r500:.2f}%  @1000={r1000:.2f}%")

    hf_result = None
    if args.hf_pretrained_dir:
        if args.mode == "raw":
            hf_npz = os.path.join(args.hf_pretrained_dir, ft_subdir, npz_name)
        else:
            hf_npz = os.path.join(args.hf_pretrained_dir, posthoc_subdir, npz_name)
        if os.path.exists(hf_npz):
            print(f"\n=== HF pretrained (no-LFP-SSL) [{ft_label}, {mode_label}] ===")
            print(f"  evaluating {hf_npz}")
            try:
                hf_result = evaluate_model(hf_npz, label_volume, trees, n_classes,
                                           RADII, pred_key=pred_key)
                r100 = hf_result["per_radius"]["100"]["bal_acc"] * 100
                r500 = hf_result["per_radius"]["500"]["bal_acc"] * 100
                r1000 = hf_result["per_radius"]["1000"]["bal_acc"] * 100
                print(f"    mean_err={hf_result['mean_err_um']:.1f}µm  "
                      f"bal_acc@100={r100:.2f}%  @500={r500:.2f}%  @1000={r1000:.2f}%")
            except (OSError, ValueError, KeyError, EOFError) as e:
                print(f"    HF load/eval failed: {e.__class__.__name__}: {e}")
                hf_result = None
        else:
            print(f"\n[HF] MISSING {hf_npz} — skipping HF baseline overlay")

    baseline_results = []
    if args.baselines_dir and args.mode == "raw":
        print(f"\n=== Classical-feature baselines ===")
        for entry in BASELINES:
            fname, label, color, marker = entry
            bpath = os.path.join(args.baselines_dir, fname)
            if not os.path.exists(bpath):
                print(f"  MISSING {bpath}")
                baseline_results.append((entry, None))
                continue
            try:
                res = evaluate_model(bpath, label_volume, trees, n_classes,
                                     RADII, pred_key="preds", compute_null=False)
                r100 = res["per_radius"]["100"]["bal_acc"] * 100
                r1000 = res["per_radius"]["1000"]["bal_acc"] * 100
                print(f"  {label}: mean_err={res['mean_err_um']:.1f}µm  "
                      f"bal_acc@100={r100:.2f}%  @1000={r1000:.2f}%")
                baseline_results.append((entry, res))
            except (OSError, ValueError, KeyError, EOFError) as e:
                print(f"    baseline load/eval failed: {e.__class__.__name__}: {e}")
                baseline_results.append((entry, None))

    out_json = os.path.join(args.output_dir,
                            f"radius_balacc_w2v2_frozen_results{tag}.json")
    with open(out_json, "w") as f:
        json.dump({
            "finetune": args.finetune,
            "finetune_subdir": ft_subdir,
            "mode": args.mode,
            "results": {k: dict(v) for k, v in all_results.items()},
            "hf_pretrained": hf_result,
            "baselines": [{"fname": e[0], "label": e[1], "result": r}
                          for (e, r) in baseline_results],
            "n_classes": n_classes,
            "radii_um": RADII,
            "voxel_size_um": VOXEL_SIZE,
            "missing": missing,
        }, f, indent=2)
    print(f"\nwrote JSON → {out_json}")

    print("\nMaking plots ...")
    plot_per_variant(all_results, n_classes, args.output_dir, tag, title_suffix,
                    dpi=args.dpi, hf_result=hf_result,
                    baseline_results=baseline_results)
    plot_all_variants(all_results, n_classes, args.output_dir, tag, title_suffix,
                     dpi=args.dpi, hf_result=hf_result,
                     baseline_results=baseline_results)
    print("done.")


if __name__ == "__main__":
    main()
