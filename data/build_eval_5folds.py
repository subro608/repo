"""Create 5 non-overlapping, 105-class-spanning eval sets via stratified 5-fold split.

Sources (val and test pooled separately, deduped by meta_str):
  compact_atlas_{25k,75k,240k,1M}/val + test/_original

Output: compact_atlas_eval_sets/set{1..5}/val + test
        Each set: ~16.6K val, ~16K test, all 105 classes.

atlas_data/scale_25k val/test is NOT modified.
"""

import pickle, glob, collections, random
from pathlib import Path

ATLAS = Path(__file__).resolve().parent / "atlas_data"
OUT   = ATLAS / "compact_atlas_eval_sets"
SEED  = 42
N_FOLDS = 5
SAMPLES_PER_FILE = 5000

VAL_SRCS = [
    ATLAS / "atlas_data/scale_25k"  / "val",
    ATLAS / "atlas_data/scale_75k"  / "val_original",
    ATLAS / "atlas_data/scale_240k" / "val_original",
    ATLAS / "atlas_data/scale_1M"   / "val_original",
]
TEST_SRCS = [
    ATLAS / "atlas_data/scale_25k"  / "test",
    ATLAS / "atlas_data/scale_75k"  / "test_original",
    ATLAS / "atlas_data/scale_240k" / "test_original",
    ATLAS / "atlas_data/scale_1M"   / "test_original",
]


def load_unique_labeled(sources, eff_map, depth=9):
    seen = set()
    by_class = collections.defaultdict(list)
    unlabeled = []
    for src in sources:
        for f in sorted(glob.glob(str(Path(src) / "samples_*.pkl"))):
            for s in pickle.load(open(f, "rb")):
                if s[1] in seen:
                    continue
                seen.add(s[1])
                raw = s[2]
                if isinstance(raw, dict):
                    eff_d = min(depth, raw.get("max_depth", depth))
                    name  = raw.get(eff_d)
                    lbl   = eff_map.get(name, -1) if name else -1
                else:
                    lbl = int(raw)
                if lbl >= 0:
                    by_class[lbl].append(s)
                else:
                    unlabeled.append(s)
    return by_class, unlabeled


def stratified_kfold(by_class, n_folds, rng):
    """Assign each sample to a fold using round-robin per class (stratified)."""
    folds = [[] for _ in range(n_folds)]
    for lbl, samples in by_class.items():
        shuffled = samples[:]
        rng.shuffle(shuffled)
        for i, s in enumerate(shuffled):
            folds[i % n_folds].append(s)
    return folds


def save_split(samples, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(samples), SAMPLES_PER_FILE):
        batch = samples[i:i + SAMPLES_PER_FILE]
        fname = out_dir / f"samples_{i//SAMPLES_PER_FILE:04d}.pkl"
        with open(fname, "wb") as f:
            pickle.dump(batch, f, protocol=4)


def main():
    import numpy as np

    meta      = pickle.load(open(ATLAS / "atlas_data/scale_25k" / "metadata.pkl", "rb"))
    eff_map   = meta["effective_label_maps_by_depth"][9]
    id_to_name = meta["effective_id_to_name_by_depth"][9]

    rng = random.Random(SEED)

    for split_name, sources in [("val", VAL_SRCS), ("test", TEST_SRCS)]:
        print(f"\n=== {split_name} pool ===")
        by_class, unlabeled = load_unique_labeled(sources, eff_map)
        total = sum(len(v) for v in by_class.values())
        print(f"  {total} labeled samples across {len(by_class)} classes ({len(unlabeled)} unlabeled skipped)")

        folds = stratified_kfold(by_class, N_FOLDS, rng)

        for fold_i, fold_samples in enumerate(folds):
            set_name = f"set{fold_i+1}"
            out_dir  = OUT / set_name / split_name
            save_split(fold_samples, out_dir)

            # Verify class coverage
            labels = set()
            for s in fold_samples:
                raw = s[2]
                if isinstance(raw, dict):
                    eff_d = min(9, raw.get("max_depth", 9))
                    name  = raw.get(eff_d)
                    lbl   = eff_map.get(name, -1) if name else -1
                else:
                    lbl = int(raw)
                if lbl >= 0:
                    labels.add(lbl)

            print(f"  {set_name}/{split_name}: {len(fold_samples)} samples, {len(labels)} classes")

    # Copy metadata to each set dir
    import shutil
    for i in range(1, N_FOLDS + 1):
        shutil.copy2(ATLAS / "atlas_data/scale_25k" / "metadata.pkl",
                     OUT / f"set{i}" / "metadata.pkl")

    print(f"\nDone. Eval sets at: {OUT}")
    print("Summary:")
    for i in range(1, N_FOLDS + 1):
        v = len(list((OUT/f"set{i}/val").glob("*.pkl")))
        t = len(list((OUT/f"set{i}/test").glob("*.pkl")))
        print(f"  set{i}: {v} val files, {t} test files")


if __name__ == "__main__":
    main()
