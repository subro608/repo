"""Split compact_atlas_lp_eval/test/ (500K) into 5 stratified test folds (~100K each).

Run AFTER build_atlas_dataset.py --from-index has built train/val/test.

Usage:
    python3 Lfp2vec_benchmarks/scripts/build_lp_eval_folds.py \
        --base-dir blind_localization/data/atlas_data/compact_atlas_lp_eval \
        --seed 42

Output:
    <base-dir>/test_fold1/  ...  <base-dir>/test_fold5/
    Each fold: samples_*.pkl + compact_index.pkl + metadata.pkl (symlink/copy)
"""

import argparse
import collections
import glob
import os
import pickle
import random
import shutil
from pathlib import Path

DEPTH = 9
N_FOLDS = 5
SAMPLES_PER_FILE = 5000


def get_depth9_label(hier):
    """Return the depth-9 (or max_depth) class name from a hierarchy dict."""
    if isinstance(hier, dict):
        md = hier.get('max_depth', DEPTH)
        return hier.get(min(DEPTH, md))
    return str(hier)  # legacy int label


def load_by_class(test_dir):
    by_class = collections.defaultdict(list)
    unlabeled = []
    seen_meta = set()  # dedup by meta_str (s[1])
    sample_files = sorted(glob.glob(os.path.join(test_dir, 'samples_*.pkl')))
    print(f"Loading from {len(sample_files)} sample files in {test_dir}")
    total = 0
    dupes = 0
    for fpath in sample_files:
        samples = pickle.load(open(fpath, 'rb'))
        for s in samples:
            meta_str = s[1]
            if meta_str in seen_meta:
                dupes += 1
                continue
            seen_meta.add(meta_str)
            lbl = get_depth9_label(s[2])
            if lbl is not None:
                by_class[lbl].append(s)
            else:
                unlabeled.append(s)
        total += len(samples)
    n_labeled = sum(len(v) for v in by_class.values())
    print(f"  {total:,} total  |  {n_labeled:,} labeled  "
          f"|  {len(unlabeled)} unlabeled  |  {dupes} dupes dropped  "
          f"|  {len(by_class)} depth-{DEPTH} classes")
    if not by_class:
        raise ValueError(f"No labeled samples found in {test_dir}")
    counts = sorted(len(v) for v in by_class.values())
    print(f"  per-class: min={counts[0]:,}  max={counts[-1]:,}  "
          f"median={counts[len(counts)//2]:,}")
    return by_class, unlabeled


def stratified_kfold(by_class, n_folds, rng):
    """Round-robin assignment per class (stratified)."""
    folds = [[] for _ in range(n_folds)]
    for lbl in sorted(by_class.keys()):
        samples = by_class[lbl][:]
        rng.shuffle(samples)
        for i, s in enumerate(samples):
            folds[i % n_folds].append(s)
    return folds


def save_fold(samples, out_dir, fold_name):
    out_dir = Path(out_dir)
    if out_dir.exists():
        # Remove stale samples to avoid mixing old and new files
        for stale in out_dir.glob('samples_*.pkl'):
            stale.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    file_list = []
    cumulative = [0]
    n_files = 0

    for i in range(0, len(samples), SAMPLES_PER_FILE):
        batch = samples[i:i + SAMPLES_PER_FILE]
        fname = out_dir / f'samples_{n_files:06d}.pkl'
        with open(fname, 'wb') as f:
            pickle.dump(batch, f, protocol=4)
        file_list.append(str(fname))
        cumulative.append(cumulative[-1] + len(batch))
        n_files += 1

    compact_index = {
        'n_samples': len(samples),
        'n_files': n_files,
        'samples_per_file': SAMPLES_PER_FILE,
        'file_list': file_list,
        'cumulative_counts': cumulative,
        'split_name': fold_name,
        'label_type': 'allen_atlas_hierarchical',
        'has_coordinates': True,
        'coordinate_system': 'allen_ccf_v3',
        'coordinate_units': 'micrometers',
        'chunk_duration_sec': 3,
        'signal_length': 3750,
        'input_sr': 1250,
    }
    with open(out_dir / 'compact_index.pkl', 'wb') as f:
        pickle.dump(compact_index, f, protocol=4)

    print(f"  {fold_name}: {len(samples):,} samples -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="5-fold split of 500K test into 5×100K folds")
    parser.add_argument('--base-dir',
                        default='blind_localization/data/atlas_data/compact_atlas_lp_eval',
                        help='Root dir of compact_atlas_lp_eval (contains train/ val/ test/)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    base = Path(args.base_dir)
    test_dir = base / 'test'
    meta_src = base / 'metadata.pkl'

    if not test_dir.is_dir():
        raise FileNotFoundError(f"test/ not found at {test_dir}. "
                                f"Run build_atlas_dataset.py --from-index first.")

    rng = random.Random(args.seed)

    print(f"\n=== Loading test samples from {test_dir} ===")
    by_class, unlabeled = load_by_class(test_dir)

    print(f"\n=== Stratified {N_FOLDS}-fold split ===")
    folds = stratified_kfold(by_class, N_FOLDS, rng)

    print(f"\n=== Saving folds ===")
    for i, fold_samples in enumerate(folds):
        rng.shuffle(fold_samples)
        fold_name = f'test_fold{i + 1}'
        out_dir = base / fold_name
        save_fold(fold_samples, out_dir, fold_name)
        # Copy metadata so each fold is a self-contained dataset dir
        if meta_src.exists():
            shutil.copy2(meta_src, out_dir / 'metadata.pkl')

    # Report
    print(f"\n=== Summary ===")
    total = sum(len(f) for f in folds)
    print(f"Total samples split: {total:,}  ({len(by_class)} classes, {N_FOLDS} folds)")
    for i, fold in enumerate(folds):
        print(f"  test_fold{i+1}: {len(fold):,}")
    if unlabeled:
        print(f"  Unlabeled (dropped): {len(unlabeled)}")
    print(f"\nDone. Output: {base}/test_fold{{1-{N_FOLDS}}}/")


if __name__ == '__main__':
    main()
