"""Allen lp_eval — depth-2 confusion matrix from XYZ predictions.

For each of {AnyNet, ViT, w2v2_75k_pdm, w2v2_75k_qv3, w2v2_75k_distc}:
  1. Load gaussian_predictions.npz (preds + true XYZ in CCF µm).
  2. Voxelize via floor(xyz/25) → annotation_25 → structure_id.
  3. Walk ancestors → ancestor at Allen native depth=2 (acronym).
  4. Build confusion matrix (true_d2, pred_d2) + bal_acc.

Outputs (under --out-dir, default ray_results/Neurips_2026/depth2_confusion/):
  confusion_<model>.png          — normalized CM heatmap, per model
  confusion_grid.png             — 5-panel grid
  summary.json                   — per-model bal_acc, top-1 acc, n_samples

Container: w2v2_cuda_cu128_ibl.sif  (numpy/sklearn/nrrd; CPU only).
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nrrd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

ALPHA_ROOT = Path("${REPO_ROOT}")
ANNOTATION_PATH = ALPHA_ROOT / "data/allen_ccf/annotation_25.nrrd"
STRUCTURE_TREE_PATH = ALPHA_ROOT / "data/allen_ccf/structure_tree.json"
LP_EVAL_META_PATH = (ALPHA_ROOT /
                     "blind_localization/data/atlas_data/compact_atlas_lp_eval"
                     "/metadata.pkl")

NEURIPS_DIR = Path("${RESULTS_DIR}/Neurips_2026")
BRAINSTORM_DIR = Path("${RIVAL_DIR}/ray_results/atlas_experiments")

DEFAULT_OUT_BASE = NEURIPS_DIR / "per_region_rmse_scatter"

MODELS = [
    {"key": "anynet", "label": "AnyNet (75k)",
     "npz": BRAINSTORM_DIR / "2026-04-22/anynet_rival_xyz_hp_allen/refine_posthoc/refined_predictions.npz"},
    {"key": "vit",    "label": "ViT (75k)",
     "npz": BRAINSTORM_DIR / "2026-04-22/vit_rival_xyz_hp_allen/refine_posthoc/refined_predictions.npz"},
    {"key": "distc",  "label": "w2v2 75k distc",
     "npz": NEURIPS_DIR / "w2v2_75k_distc_best/refine_posthoc/refined_predictions.npz"},
    {"key": "pdm",    "label": "w2v2 75k pdm",
     "npz": NEURIPS_DIR / "w2v2_75k_probe_dist_v2_matched/refine_posthoc/refined_predictions.npz"},
    {"key": "qv3",    "label": "w2v2 75k qv3 (ssl_masked)",
     "npz": NEURIPS_DIR / "w2v2_75k_quantizer_best_v3/refine_posthoc/refined_predictions.npz"},
]

POSTHOC_KEY = "gauss_wcons_line"


def log(msg):
    print(msg, flush=True)


def build_sid_to_lpeval_acr(structure_tree_path, lp_eval_meta_path, target_depth):
    """Use the canonical lp_eval depth progression:
       sid → ancestor that's one of the 116 canonical fine_ids → acr at depth N.

    Returns:
        sid_to_acr     — dict Allen sid -> rolled-up acronym at depth N (or None)
        acrs           — list of acronyms valid at depth N (sorted by class idx)
    """
    import pickle
    with open(lp_eval_meta_path, "rb") as f:
        meta = pickle.load(f)
    fine_id_to_acr = meta["fine_id_to_acr"]                          # 116 sid → acr
    eff_map = meta["effective_label_maps_by_depth"][target_depth]    # {acr → idx}
    eff_id2name = meta["effective_id_to_name_by_depth"][target_depth]
    # idx → acr ordering
    acrs_in_order = [eff_id2name[i] for i in sorted(eff_id2name.keys())]

    with open(structure_tree_path) as f:
        tree = json.load(f)
    by_id = {n["id"]: n for n in tree}
    fine_id_set = set(fine_id_to_acr.keys())

    sid_to_acr = {}
    for n in tree:
        # Walk path self→root: first ancestor that IS one of the 116 fine_ids
        # is the canonical fine_id for this voxel. Then look up its rolled-up
        # acr at target_depth.
        raw = n.get("structure_id_path") or ""
        path = [int(s) for s in raw.strip("/").split("/") if s]
        fid = None
        for sid in reversed(path):
            if sid in fine_id_set:
                fid = sid
                break
        out_acr = None
        if fid is not None:
            fine_acr = fine_id_to_acr[fid]
            # Walk up from fine_acr to find the depth-N rollup acronym.
            # eff_map keys are the depth-N acronyms; compose via the tree.
            cur = fid
            while cur is not None:
                anc = by_id.get(cur)
                if anc is None:
                    break
                a = anc["acronym"]
                if a in eff_map:
                    out_acr = a
                    break
                cur = anc.get("parent_structure_id")
        sid_to_acr[n["id"]] = out_acr
    sid_to_acr[0] = None
    return sid_to_acr, acrs_in_order


def build_sid_to_depth(structure_tree_path, target_depth):
    """Return:
        sid_to_acr  — dict sid -> ancestor-acronym at native depth==target_depth
                       (None for sids without an ancestor at that depth, e.g.
                       nodes shallower than target_depth).
        acrs        — sorted list of unique acronyms encountered at depth.
    """
    with open(structure_tree_path) as f:
        tree = json.load(f)
    by_id = {n["id"]: n for n in tree}
    sid_to_acr = {}
    acrs = set()
    for n in tree:
        # `structure_id_path` is slash-delimited "/997/8/343/" rooted at 997.
        raw = n.get("structure_id_path") or ""
        path = [int(s) for s in raw.strip("/").split("/") if s]
        # Strict: pick the ancestor whose depth equals target_depth.
        anc_acr = None
        for sid in path:
            anc = by_id.get(sid)
            if anc is not None and anc.get("depth") == target_depth:
                anc_acr = anc["acronym"]
                break
        sid_to_acr[n["id"]] = anc_acr
        if anc_acr is not None:
            acrs.add(anc_acr)
    sid_to_acr[0] = None  # outside-brain voxels
    return sid_to_acr, sorted(acrs)


SNAP_CACHE_DIR = ALPHA_ROOT / "Lfp2vec_benchmarks/scripts"


def build_snap_indices(annotation, sid_to_acr, depth):
    """Per-depth (3, X, Y, Z) int32 array: [:, x, y, z] = nearest voxel whose
    sid has a non-None ancestor at the requested depth. Cached on disk
    (per-depth) so we pay the EDT cost (~15s, ~600MB) only once.

    `depth` is a str tag here (e.g. "d5" or "d5_lpeval") so that the lp_eval
    progression and the strict Allen progression don't share a cache.
    """
    cache_path = (SNAP_CACHE_DIR /
                  f".cache_allen25_nearest_{depth}.npz")
    if cache_path.exists():
        log(f"[*] Loading depth-{depth} snap indices from cache: {cache_path}")
        with np.load(cache_path) as z:
            return z["indices"]
    log(f"[*] Computing distance_transform_edt for depth-{depth} valid mask "
        f"…")
    from scipy.ndimage import distance_transform_edt
    # A voxel is "valid" at this depth iff its sid maps to a non-None
    # depth-N acronym. Background sid=0 is never valid.
    valid_sids = {sid for sid, acr in sid_to_acr.items()
                  if acr is not None and sid != 0}
    valid_mask = np.isin(annotation, list(valid_sids))
    n_valid = int(valid_mask.sum())
    log(f"    {n_valid:,}/{annotation.size:,} voxels are depth-{depth}-valid")
    if n_valid == 0:
        raise SystemExit(
            f"No depth-{depth} valid voxels — sid_to_acr coverage is empty.")
    _, indices = distance_transform_edt(~valid_mask, return_indices=True)
    indices = indices.astype(np.int32)
    np.savez_compressed(cache_path, indices=indices)
    log(f"    saved depth-{depth} snap indices → {cache_path}")
    return indices


def xyz_to_acr(xyz_um, annotation, sid_to_acr, snap_indices=None):
    """Voxelize xyz (N,3) µm → atlas sid → ancestor acronym (str or None).

    If snap_indices is given, predictions that fall outside the volume or land
    on a sid=0 background voxel are SNAPPED to the nearest in-brain voxel
    before the sid lookup.
    """
    voxels_raw = np.floor(xyz_um / 25.0).astype(np.int64)
    shape = np.array(annotation.shape)
    if snap_indices is None:
        in_bounds = np.all((voxels_raw >= 0) & (voxels_raw < shape), axis=1)
        sids = np.zeros(len(voxels_raw), dtype=np.int64)
        if in_bounds.any():
            v = voxels_raw[in_bounds]
            sids[in_bounds] = annotation[v[:, 0], v[:, 1], v[:, 2]]
    else:
        # Clip into bounding box, then look up. Snap any voxel whose sid
        # doesn't have a depth-N ancestor (or was originally OOB) to the
        # nearest voxel that DOES, using the per-depth precomputed EDT.
        voxels_clip = np.clip(voxels_raw, 0, shape - 1)
        sids = annotation[voxels_clip[:, 0], voxels_clip[:, 1],
                          voxels_clip[:, 2]].astype(np.int64)
        oob = ~np.all((voxels_raw >= 0) & (voxels_raw < shape), axis=1)
        # invalid = OOB OR sid lacks a depth-N ancestor (None in sid_to_acr).
        unique_sids = np.unique(sids)
        invalid_sid_set = {int(s) for s in unique_sids
                           if sid_to_acr.get(int(s)) is None}
        sid_invalid = np.isin(sids, list(invalid_sid_set)) \
            if invalid_sid_set else np.zeros(len(sids), dtype=bool)
        snap_mask = oob | sid_invalid
        if snap_mask.any():
            v0 = voxels_clip[snap_mask]
            nx = snap_indices[0, v0[:, 0], v0[:, 1], v0[:, 2]]
            ny = snap_indices[1, v0[:, 0], v0[:, 1], v0[:, 2]]
            nz = snap_indices[2, v0[:, 0], v0[:, 1], v0[:, 2]]
            sids[snap_mask] = annotation[nx, ny, nz].astype(np.int64)
    out = np.empty(len(voxels_raw), dtype=object)
    unique_sids = np.unique(sids)
    sid_to_str = {int(s): sid_to_acr.get(int(s)) for s in unique_sids}
    for sid, lbl in sid_to_str.items():
        out[sids == sid] = lbl
    return out, sids


def render_confusion(cm, labels, title, out_path, cmap="Blues", depth_label=2):
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * n), max(5, 0.5 * n)))
    cm_norm = cm.astype(np.float64)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_norm, row_sums,
                        out=np.zeros_like(cm_norm), where=row_sums > 0)
    im = ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel(f"Predicted (depth={depth_label})")
    ax.set_ylabel(f"True (depth={depth_label})")
    ax.set_title(title)
    # Annotate every cell — explicit 0s for empty rows/cols.
    for i in range(n):
        for j in range(n):
            v = int(cm[i, j])
            ax.text(j, i, str(v), ha="center", va="center",
                    fontsize=6,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02,
                 label="row-normalized")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_grid(results, all_labels, out_path):
    n_models = len(results)
    n = len(all_labels)
    panel_w = max(5.0, 0.55 * n)
    panel_h = max(5.0, 0.55 * n)
    fig, axes = plt.subplots(1, n_models,
                             figsize=(panel_w * n_models, panel_h + 1.5),
                             squeeze=False)
    cell_fs = 7 if n <= 8 else (6 if n <= 12 else 5)
    label_fs = 8 if n <= 10 else 7
    for ax, res in zip(axes[0], results):
        cm = res["cm"]
        cm_norm = cm.astype(np.float64)
        rs = cm_norm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_norm, rs,
                            out=np.zeros_like(cm_norm), where=rs > 0)
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(n):
            for j in range(n):
                v = int(cm[i, j])
                ax.text(j, i, str(v), ha="center", va="center",
                        fontsize=cell_fs,
                        color="white" if cm_norm[i, j] > 0.5 else "black")
        ax.set_title(f'{res["label"]}\n'
                     f'bal_acc={res["bal_acc"]:.3f}  '
                     f'top1={res["top1"]:.3f}', fontsize=10)
        ax.set_xticks(range(n))
        ax.set_xticklabels(all_labels, rotation=90, fontsize=label_fs)
        ax.set_yticks(range(n))
        ax.set_yticklabels(all_labels, fontsize=label_fs)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=2,
                    help="Allen native depth for ancestor lookup (default 2)")
    ap.add_argument("--out-dir", default=None,
                    help="Override output dir (default: "
                         "<DEFAULT_OUT_BASE>/depth<DEPTH>_confusion)")
    ap.add_argument("--models", default="all",
                    help="comma-sep keys; default all of "
                         "anynet,vit,distc,pdm,qv3")
    ap.add_argument("--snap-to-brain", action="store_true",
                    help="Snap predictions falling outside annotation volume "
                         "(or on sid=0 background voxels) to nearest in-brain "
                         "voxel before lookup. Eliminates OUTSIDE bucket.")
    ap.add_argument("--lp-eval-progression", action="store_true",
                    help="Use canonical lp_eval depth progression (116 "
                         "fine_ids rolled up via effective_label_maps_by_depth) "
                         "instead of strict Allen-tree depth-N ancestor.")
    args = ap.parse_args()

    suffix = ""
    if args.lp_eval_progression:
        suffix += "_lpeval"
    if args.snap_to_brain:
        suffix += "_snap"
    out_dir = Path(args.out_dir) if args.out_dir \
        else DEFAULT_OUT_BASE / f"depth{args.depth}_confusion{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"[*] Loading annotation_25 …")
    annotation, _ = nrrd.read(str(ANNOTATION_PATH))
    log(f"    annotation shape = {annotation.shape}")

    if args.lp_eval_progression:
        log(f"[*] Building sid → lp_eval depth-{args.depth} acronym map "
            f"(via 116-fid + effective_label_maps) …")
        sid_to_acr, all_d2_acrs = build_sid_to_lpeval_acr(
            STRUCTURE_TREE_PATH, LP_EVAL_META_PATH, args.depth)
        log(f"    {len(all_d2_acrs)} canonical lp_eval depth-{args.depth} "
            f"classes: {all_d2_acrs}")
    else:
        log(f"[*] Building sid → strict Allen depth-{args.depth} acronym "
            f"map …")
        sid_to_acr, all_d2_acrs = build_sid_to_depth(
            STRUCTURE_TREE_PATH, args.depth)
        log(f"    {len(all_d2_acrs)} depth-{args.depth} acronyms in tree: "
            f"{all_d2_acrs}")

    cache_tag = f"d{args.depth}_lpeval" if args.lp_eval_progression \
        else f"d{args.depth}"
    snap_indices = (build_snap_indices(annotation, sid_to_acr, cache_tag)
                    if args.snap_to_brain else None)

    selected = (set(m["key"] for m in MODELS)
                if args.models == "all"
                else set(args.models.split(",")))
    use_models = [m for m in MODELS if m["key"] in selected]

    # First pass: collect labels actually present in true_xyz (any model — they
    # share the same Allen lp_eval test set so true should match exactly).
    log(f"[*] Pass 1: discovering active depth-{args.depth} labels from "
        f"true XYZ …")
    all_labels = set()
    per_model_data = []
    for m in use_models:
        if not m["npz"].exists():
            log(f"    [!] missing {m['key']}: {m['npz']} — skipping")
            continue
        d = np.load(m["npz"], allow_pickle=True)
        # Schema: refined_predictions.npz with multiple posthoc variants;
        # default key gauss_wcons_line (weighted-consensus + per-probe line fit).
        true_xyz = np.asarray(d["true"], dtype=np.float64)
        pred_xyz = np.asarray(d[POSTHOC_KEY], dtype=np.float64)
        true_d2, _ = xyz_to_acr(true_xyz, annotation, sid_to_acr, snap_indices=snap_indices)
        pred_d2, _ = xyz_to_acr(pred_xyz, annotation, sid_to_acr, snap_indices=snap_indices)
        # Drop rows where TRUE is None (out-of-brain ground-truth — unexpected
        # but be safe). Keep PRED None as a distinct class so misses outside
        # brain are visible.
        keep = np.array([t is not None for t in true_d2])
        true_d2 = true_d2[keep]
        pred_d2 = pred_d2[keep]
        # Map None pred → "OUTSIDE"
        pred_d2 = np.where(pred_d2 == None, "OUTSIDE", pred_d2)  # noqa: E711
        all_labels.update(np.unique(true_d2).tolist())
        all_labels.update(np.unique(pred_d2).tolist())
        per_model_data.append({"m": m, "true_d2": true_d2,
                               "pred_d2": pred_d2})
        log(f"    {m['key']}: n_kept={keep.sum():,}/{len(keep):,}  "
            f"unique_true={len(np.unique(true_d2))}  "
            f"unique_pred={len(np.unique(pred_d2))}")

    # Stable label ordering: sort, but push "OUTSIDE" to end if present.
    label_list = sorted([lbl for lbl in all_labels if lbl != "OUTSIDE"])
    if "OUTSIDE" in all_labels:
        label_list.append("OUTSIDE")
    log(f"[*] Final label list ({len(label_list)}): {label_list}")

    # Pass 2: build CMs.
    summary = []
    for entry in per_model_data:
        m = entry["m"]
        true_d2 = entry["true_d2"]
        pred_d2 = entry["pred_d2"]
        cm = confusion_matrix(true_d2, pred_d2, labels=label_list)
        bal_acc = balanced_accuracy_score(true_d2, pred_d2)
        top1 = (true_d2 == pred_d2).mean()
        log(f"    [{m['key']}] bal_acc={bal_acc:.4f}  top1={top1:.4f}  "
            f"true_dist={dict(Counter(true_d2).most_common(5))}")
        png_path = out_dir / f"confusion_{m['key']}_d{args.depth}.png"
        render_confusion(cm, label_list,
                         f"{m['label']} — depth-{args.depth} confusion\n"
                         f"bal_acc={bal_acc:.3f}  top1={top1:.3f}  "
                         f"n={len(true_d2):,}",
                         png_path, depth_label=args.depth)
        summary.append({"key": m["key"], "label": m["label"],
                        "bal_acc": float(bal_acc), "top1": float(top1),
                        "n": int(len(true_d2)),
                        "cm": cm.tolist(), "labels": label_list})
        # For grid render we need the CM bound to label
        entry["cm"] = cm
        entry["bal_acc"] = bal_acc
        entry["top1"] = top1
        entry["label"] = m["label"]

    # Grid
    if per_model_data:
        render_grid(per_model_data, label_list, out_dir / "confusion_grid.png")
        log(f"[*] Wrote grid → {out_dir / 'confusion_grid.png'}")

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump({"depth": 2, "labels": label_list,
                   "models": summary}, f, indent=2)
    log(f"[*] Wrote summary → {summary_path}")


if __name__ == "__main__":
    main()
