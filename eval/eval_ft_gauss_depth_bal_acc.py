#!/usr/bin/env python3
"""Depth-wise balanced accuracy from ft_gauss XYZ predictions.

Loads gaussian_predictions.npz (pred + true µm), reads test_fold labels in the
same order as training used (shuffle=False, pickle glob-sorted), then for each
depth 0..9:
    1. atlas lookup on pred XYZ -> structure_id
    2. walk parents until hitting a structure_id that exists in the depth's sid_remap
    3. compare with true depth-class (derived from fine_id via label_remap)
Outputs a per-fold bal_acc table + PNG.
"""
import argparse
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nrrd
from sklearn.metrics import balanced_accuracy_score

REPO_ROOT = os.environ.get("REPO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(REPO_ROOT, "data"))
ANNOTATION_PATH = f"{DATA_DIR}/allen_ccf/annotation_25.nrrd"
STRUCTURE_TREE_PATH = f"{DATA_DIR}/allen_ccf/structure_tree.json"
LP_EVAL_DIR = f"{DATA_DIR}/atlas_data/eval"
META_PATH = f"{LP_EVAL_DIR}/metadata.pkl"
TRAIN_DIR = f"{LP_EVAL_DIR}/train"
TEST_FOLDS = ["test_fold1", "test_fold2", "test_fold3", "test_fold4", "test_fold5"]
DEPTHS = list(range(10))


class DepthAtlasLookup:
    def __init__(self):
        self.annotation, _ = nrrd.read(ANNOTATION_PATH)
        with open(STRUCTURE_TREE_PATH) as f:
            tree = json.load(f)
        self._parent = {}
        for node in tree:
            self._parent[node["id"]] = node.get("parent_structure_id")

    def lookup_structure_ids(self, coords):
        voxels = np.floor(coords / 25.0).astype(np.int64)
        shape = np.array(self.annotation.shape)
        sids = np.zeros(len(voxels), dtype=np.int64)
        in_bounds = np.all((voxels >= 0) & (voxels < shape), axis=1)
        if in_bounds.any():
            v = voxels[in_bounds]
            sids[in_bounds] = self.annotation[v[:, 0], v[:, 1], v[:, 2]]
        return sids


def build_depth_remaps(meta_path, train_path, depths):
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    fine_id_map = meta["fine_id_map"]
    fine_id_to_acr = meta["fine_id_to_acr"]
    n_fine = meta["n_classes"]
    all_acrs = sorted(set(fine_id_to_acr.values()))
    effective_label_map = {acr: i for i, acr in enumerate(all_acrs)}

    sample_files = sorted(glob.glob(os.path.join(train_path, "samples_*.pkl")))
    fine_id_to_hier = {}
    for f in sample_files:
        for s in pickle.load(open(f, "rb")):
            fid = s[2]["fine_id"]
            if fid not in fine_id_to_hier:
                fine_id_to_hier[fid] = s[2]
        if len(fine_id_to_hier) >= n_fine:
            break

    struct_to_hier = {sid: fine_id_to_hier[sid]
                      for sid in fine_id_to_acr if sid in fine_id_to_hier}
    label_to_hier = {}
    for sid, acr in fine_id_to_acr.items():
        lid = effective_label_map.get(acr)
        if lid is not None and sid in fine_id_to_hier:
            label_to_hier[lid] = fine_id_to_hier[sid]

    remaps, sid_remaps, depth_n = {}, {}, {}
    for depth in depths:
        label_class_names = {}
        for lid, h in label_to_hier.items():
            d = min(depth, h["max_depth"])
            label_class_names[lid] = h.get(d, h.get("fine_acr"))
        sid_class_names = {}
        for sid, h in struct_to_hier.items():
            d = min(depth, h["max_depth"])
            sid_class_names[sid] = h.get(d, h.get("fine_acr"))
        unique = sorted(set(label_class_names.values()))
        name_to_id = {n: i for i, n in enumerate(unique)}
        remaps[depth] = {lid: name_to_id[name] for lid, name in label_class_names.items()}
        sid_remaps[depth] = {sid: name_to_id[name] for sid, name in sid_class_names.items()
                             if name in name_to_id}
        depth_n[depth] = len(unique)
    return remaps, sid_remaps, depth_n, effective_label_map, fine_id_to_acr


def load_fold_labels(fold_dir, effective_label_map, fine_id_to_acr):
    """Read samples in the same glob-sorted order used by CompactDataset."""
    files = sorted(glob.glob(os.path.join(fold_dir, "samples_*.pkl")))
    labels, coords = [], []
    for f in files:
        for s in pickle.load(open(f, "rb")):
            fine_sid = s[2]["fine_id"]
            acr = fine_id_to_acr.get(fine_sid)
            lid = effective_label_map.get(acr, -1) if acr is not None else -1
            labels.append(lid)
            coords.append(s[3])
    return np.asarray(labels, dtype=np.int64), np.asarray(coords, dtype=np.float32)


def walk_to_depth(sid, sid_remap, parent):
    cur = int(sid)
    while cur and cur != 0:
        if cur in sid_remap:
            return sid_remap[cur]
        cur = parent.get(cur)
        if cur is None:
            break
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True,
                    help="Path to predictions .npz")
    ap.add_argument("--preds-key", default="preds",
                    help="Key inside npz holding predicted XYZ (default: preds)")
    ap.add_argument("--true-key", default="true",
                    help="Key inside npz holding ground-truth XYZ (default: true)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--tag", default="w2v2_240k_probe_dist")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[*] Loading predictions: {args.predictions}")
    npz = np.load(args.predictions, allow_pickle=True)
    preds, true_xyz = npz[args.preds_key], npz[args.true_key]
    print(f"    preds={preds.shape}  true={true_xyz.shape}")

    print(f"[*] Building atlas + depth remaps...")
    atlas = DepthAtlasLookup()
    remaps, sid_remaps, depth_n, effective_label_map, fine_id_to_acr = \
        build_depth_remaps(META_PATH, TRAIN_DIR, DEPTHS)
    print(f"    n classes per depth: " +
          ", ".join(f"d{d}={depth_n[d]}" for d in DEPTHS))

    print(f"[*] Loading test fold labels (shuffle=False order)...")
    fold_labels = {}
    fold_true = {}
    offset = 0
    fold_offsets = {}
    for fold in TEST_FOLDS:
        fdir = os.path.join(LP_EVAL_DIR, fold)
        lbl, cs = load_fold_labels(fdir, effective_label_map, fine_id_to_acr)
        fold_labels[fold] = lbl
        fold_true[fold] = cs
        fold_offsets[fold] = (offset, offset + len(lbl))
        offset += len(lbl)
        print(f"    {fold}: {len(lbl)} samples (labels: {lbl.min()}..{lbl.max()})")

    # Sanity check alignment: fold_true vs predictions "true"
    for fold in TEST_FOLDS:
        lo, hi = fold_offsets[fold]
        diff = np.abs(fold_true[fold] - true_xyz[lo:hi]).mean()
        if diff > 1.0:
            print(f"    [WARN] {fold}: mean coord diff = {diff:.2f}µm (alignment issue?)")
        else:
            print(f"    {fold}: coord alignment OK (mean diff = {diff:.4f}µm)")

    # Atlas lookup once for all predictions
    print(f"[*] Atlas lookup on {len(preds)} predictions...")
    pred_sids = atlas.lookup_structure_ids(preds)
    print(f"    unmapped (outside atlas): {(pred_sids == 0).sum()} "
          f"({100*(pred_sids==0).mean():.2f}%)")

    # For each depth, compute per-fold bal_acc
    print(f"[*] Computing bal_acc per depth per fold...")
    per_depth = {}
    parent = atlas._parent
    for depth in DEPTHS:
        sid_remap = sid_remaps[depth]
        label_remap = remaps[depth]

        # Vectorize sid walk with a cache (many repeats of the same sid)
        unique_sids, inv_idx = np.unique(pred_sids, return_inverse=True)
        depth_labels_for_unique = np.array(
            [walk_to_depth(sid, sid_remap, parent) for sid in unique_sids],
            dtype=np.int64,
        )
        pred_depth = depth_labels_for_unique[inv_idx]

        fold_bal = {}
        for fold in TEST_FOLDS:
            lo, hi = fold_offsets[fold]
            true_lbl = fold_labels[fold]
            true_depth = np.array([label_remap.get(int(l), -1) for l in true_lbl])
            pd = pred_depth[lo:hi]
            valid = (pd >= 0) & (true_depth >= 0)
            if valid.sum() == 0:
                fold_bal[fold] = None
                continue
            ba = balanced_accuracy_score(true_depth[valid], pd[valid]) * 100
            fold_bal[fold] = ba

        vals = [v for v in fold_bal.values() if v is not None]
        per_depth[depth] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "folds": {f: fold_bal[f] for f in TEST_FOLDS},
            "n_classes": depth_n[depth],
            "random": 100.0 / depth_n[depth],
        }

    # Print table
    print("\n" + "=" * 72)
    print(f"  Depth-wise bal_acc  ({args.tag})")
    print("=" * 72)
    print(f"  {'Depth':>6} {'#cls':>5} {'rand%':>7} {'mean%':>8} "
          f"{'±std':>7}  " + " ".join(f"{f[5:]:>6}" for f in TEST_FOLDS))
    for d in DEPTHS:
        r = per_depth[d]
        fold_str = " ".join(
            f"{r['folds'][f]:6.2f}" if r['folds'][f] is not None else "   --"
            for f in TEST_FOLDS
        )
        print(f"  {d:>6d} {r['n_classes']:>5d} {r['random']:>7.2f} "
              f"{r['mean']:>8.2f} {r['std']:>7.2f}  {fold_str}")
    print("=" * 72)

    # Save JSON
    out_json = Path(args.output_dir) / f"depth_bal_acc_{args.tag}.json"
    with open(out_json, "w") as f:
        json.dump(per_depth, f, indent=2)
    print(f"\n  Saved: {out_json}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    xs = DEPTHS
    means = [per_depth[d]["mean"] for d in xs]
    stds = [per_depth[d]["std"] for d in xs]
    rands = [per_depth[d]["random"] for d in xs]
    ax.errorbar(xs, means, yerr=stds, fmt="-o", color="#457B9D",
                linewidth=2.5, markersize=8, capsize=4, label=args.tag)
    ax.plot(xs, rands, "--x", color="gray", linewidth=1.5, alpha=0.7,
            label="Random baseline")
    for d, n in zip(xs, [per_depth[d]["n_classes"] for d in xs]):
        ax.annotate(f"n={n}", (d, per_depth[d]["mean"]),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=8, color="#333")
    ax.set_xlabel("Hierarchy depth", fontsize=12)
    ax.set_ylabel("Balanced accuracy (%)", fontsize=12)
    ax.set_title(f"Depth-wise bal_acc via ft_gauss XYZ → atlas propagation\n{args.tag}")
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_png = Path(args.output_dir) / f"depth_bal_acc_{args.tag}.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    print(f"  Saved: {out_png}")


if __name__ == "__main__":
    main()
