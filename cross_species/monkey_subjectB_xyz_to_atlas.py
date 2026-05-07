import os
#!/usr/bin/env python3
"""Project Subject B monkey XYZ predictions (mouse CCF µm) into Allen atlas regions.

Question: do the "anterior_to_FEF dlPFC" probes (imec1, imec2 — labels we treat as
'unknown' anatomically) land closer to mouse MOs (FEF / area-8 homolog) than to
anything else?

For each sample:
  voxel = floor(xyz / 25)
  sid   = annotation_25[voxel]
  walk parent chain -> first ancestor in {MOs, MOp, FRP, ACA, ORB, PL, ILA, AI, SS*, VIS*, ...}
  collapse to a small set of cortical buckets for readability.

Per-probe report:
  - top-N Allen acronyms (counts %)
  - share landing in MOs vs other frontal cortical areas
  - argmax acronym
"""
import json
from collections import Counter
from pathlib import Path

import nrrd
import numpy as np

ALPHA_ROOT = os.path.expandvars("${REPO_ROOT}")
ANN = f"{ALPHA_ROOT}/data/allen_ccf/annotation_25.nrrd"
TREE = f"{ALPHA_ROOT}/data/allen_ccf/structure_tree.json"
PRED = os.path.expandvars("${RESULTS_DIR}/Neurips_2026/monkey_subjectB_zero_shot_75k/xyz_predictions.npz")
OUT = os.path.expandvars("${RESULTS_DIR}/Neurips_2026/monkey_subjectB_zero_shot_75k/xyz_to_atlas.json")

# Frontal cortical areas of interest (mouse). MOs = secondary motor = FEF/area-8 homolog.
FRONTAL_BUCKETS = ["MOs", "MOp", "FRP", "ACA", "ORB", "PL", "ILA", "AI"]


def build_sid_to_acr(tree_path):
    tree = json.load(open(tree_path))
    parent = {n["id"]: n.get("parent_structure_id") for n in tree}
    acr = {n["id"]: n["acronym"] for n in tree}
    return parent, acr


def sid_to_bucket(sid, parent, acr):
    """Walk ancestors, return (top-level frontal bucket, exact leaf acronym)."""
    cur = sid
    leaf = acr.get(cur, "out_of_brain") if sid != 0 else "out_of_brain"
    while cur is not None:
        a = acr.get(cur, "")
        # strip layer suffixes (e.g. MOs6a -> MOs, ACAd5 -> ACAd) by walking parents
        if a in FRONTAL_BUCKETS:
            return a, leaf
        # broader cortex catch-alls
        if a in ("Isocortex",):
            return "Isocortex_other", leaf
        if a == "CTXsp":
            return "CTXsp", leaf
        if a == "OLF":
            return "OLF", leaf
        if a == "HPF":
            return "HPF", leaf
        if a == "STR":
            return "STR", leaf
        if a == "TH":
            return "TH", leaf
        if a == "HY":
            return "HY", leaf
        if a == "MB":
            return "MB", leaf
        if a == "fiber tracts":
            return "fiber_tracts", leaf
        cur = parent.get(cur)
    return "out_of_brain", leaf


def main():
    print(f"[load] predictions: {PRED}")
    d = np.load(PRED, allow_pickle=True)
    xyz = d["pred_xyz_um"]               # (N,3) AP/DV/ML
    imec = d["imec"]                     # (N,)
    area = d["area"].astype(str)         # (N,) per-sample area string
    print(f"  N={len(xyz)}, AP range [{xyz[:,0].min():.0f}, {xyz[:,0].max():.0f}] µm")

    print(f"[load] {ANN}")
    ann, _ = nrrd.read(ANN)
    print(f"  shape={ann.shape}")

    parent, acr = build_sid_to_acr(TREE)

    # vectorise: xyz -> sid
    voxels = np.floor(xyz / 25.0).astype(np.int64)
    shape = np.array(ann.shape)
    inb = np.all((voxels >= 0) & (voxels < shape), axis=1)
    sids = np.zeros(len(voxels), dtype=np.int64)
    sids[inb] = ann[voxels[inb, 0], voxels[inb, 1], voxels[inb, 2]]

    # cache sid -> (bucket, leaf)
    cache = {}
    for s in np.unique(sids):
        cache[int(s)] = sid_to_bucket(int(s), parent, acr)
    buckets = np.array([cache[int(s)][0] for s in sids])
    leaves = np.array([cache[int(s)][1] for s in sids])

    # per-probe report
    out = {"per_probe": {}, "frontal_buckets": FRONTAL_BUCKETS}
    print()
    imec_str = imec.astype(str)
    for i in sorted(np.unique(imec_str)):
        mask = imec_str == i
        n = mask.sum()
        # use first sample's area string as the probe label
        label = str(area[mask][0])
        # parse numeric index from "imec0".."imec3" if possible
        idx = int(str(i).replace("imec", "")) if str(i).startswith("imec") else i
        bk = Counter(buckets[mask])
        lf = Counter(leaves[mask])
        bk_pct = {k: round(100 * v / n, 2) for k, v in bk.most_common()}
        lf_top = lf.most_common(8)
        argmax_bk = bk.most_common(1)[0][0]
        # frontal-only share among frontal buckets
        frontal_total = sum(bk.get(b, 0) for b in FRONTAL_BUCKETS)
        frontal_pct = {b: round(100 * bk.get(b, 0) / max(frontal_total, 1), 2) for b in FRONTAL_BUCKETS}
        argmax_frontal = max(FRONTAL_BUCKETS, key=lambda b: bk.get(b, 0))

        print(f"=== {i}  {label}  (n={n}) ===")
        print(f"  argmax bucket : {argmax_bk}  ({bk_pct[argmax_bk]:.1f}%)")
        print(f"  argmax frontal: {argmax_frontal}  (within-frontal {frontal_pct[argmax_frontal]:.1f}%, "
              f"absolute {round(100*bk.get(argmax_frontal,0)/n,2):.1f}%)")
        print(f"  bucket distribution: {bk_pct}")
        print(f"  top leaf acronyms : {[(a, c) for a, c in lf_top]}")
        print()

        out["per_probe"][f"{i}"] = {
            "label": label,
            "n": int(n),
            "bucket_pct": bk_pct,
            "argmax_bucket": argmax_bk,
            "frontal_pct_normalised": frontal_pct,
            "argmax_frontal": argmax_frontal,
            "frontal_share_of_total_pct": round(100 * frontal_total / n, 2),
            "top_leaves": [[a, int(c)] for a, c in lf_top],
        }

    Path(OUT).write_text(json.dumps(out, indent=2))
    print(f"[wrote] {OUT}")


if __name__ == "__main__":
    main()
