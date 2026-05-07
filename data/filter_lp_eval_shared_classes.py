"""Filter compact_atlas_lp_eval to only keep samples from the 116 classes
present in ALL THREE of train, val, and test.

Usage:
    python3 Lfp2vec_benchmarks/scripts/filter_lp_eval_shared_classes.py \
        --base-dir blind_localization/data/atlas_data/compact_atlas_lp_eval \
        [--dry-run]
"""

import argparse
import collections
import glob
import os
import pickle
import tempfile
from pathlib import Path

SAMPLES_PER_FILE = 5000
SPLITS = ["train", "val", "test", "test_fold1", "test_fold2", "test_fold3",
          "test_fold4", "test_fold5"]


def get_fine_id(sample):
    label_dict = sample[2]
    return label_dict.get("fine_id")


def count_classes(split_dir):
    """Return set of fine_ids present in a split."""
    fine_ids = set()
    for fpath in sorted(glob.glob(os.path.join(split_dir, "samples_*.pkl"))):
        with open(fpath, "rb") as f:
            shard = pickle.load(f)
        for s in shard:
            fid = get_fine_id(s)
            if fid is not None:
                fine_ids.add(fid)
    return fine_ids


def filter_and_rewrite(split_dir, keep_ids, dry_run=False):
    """Stream through shards, keep only samples with fine_id in keep_ids,
    rewrite shards and rebuild compact_index.pkl in place."""
    split_dir = Path(split_dir)
    sample_files = sorted(glob.glob(str(split_dir / "samples_*.pkl")))

    # Stream-filter: buffer up to SAMPLES_PER_FILE then flush to a temp file
    tmp_dir = split_dir / "_tmp_filter"
    if not dry_run:
        tmp_dir.mkdir(exist_ok=True)

    kept_total = 0
    dropped_total = 0
    file_list = []
    cumulative = [0]
    n_files = 0
    buf = []

    def flush_buf():
        nonlocal n_files
        if not buf:
            return
        fname = tmp_dir / f"samples_{n_files:06d}.pkl"
        if not dry_run:
            with open(fname, "wb") as f:
                pickle.dump(buf[:], f, protocol=4)
        file_list.append(str(split_dir / fname.name))
        cumulative.append(cumulative[-1] + len(buf))
        n_files += 1
        buf.clear()

    for fpath in sample_files:
        with open(fpath, "rb") as f:
            shard = pickle.load(f)
        for s in shard:
            fid = get_fine_id(s)
            if fid in keep_ids:
                buf.append(s)
                kept_total += 1
                if len(buf) >= SAMPLES_PER_FILE:
                    flush_buf()
            else:
                dropped_total += 1

    flush_buf()  # flush remainder

    if dry_run:
        print(f"  DRY RUN — would keep {kept_total:,}, drop {dropped_total:,} "
              f"({dropped_total/(kept_total+dropped_total)*100:.1f}%)")
        return

    # Build new compact_index
    # Carry over existing metadata fields from old index
    old_idx_path = split_dir / "compact_index.pkl"
    with open(old_idx_path, "rb") as f:
        old_idx = pickle.load(f)

    new_idx = dict(old_idx)  # preserve all existing fields
    new_idx["n_samples"] = kept_total
    new_idx["n_files"] = n_files
    new_idx["samples_per_file"] = SAMPLES_PER_FILE
    new_idx["file_list"] = file_list
    new_idx["cumulative_counts"] = cumulative
    new_idx["filtered_to_shared_classes"] = True
    new_idx["n_classes_after_filter"] = len(keep_ids)

    # Atomically replace: move new shards into place, remove old ones
    # 1. Move new shards from _tmp_filter/ into split_dir/
    new_files = sorted(tmp_dir.glob("samples_*.pkl"))
    for nf in new_files:
        nf.rename(split_dir / nf.name)

    # 2. Remove old shards that are beyond the new file count
    old_files = sorted(split_dir.glob("samples_*.pkl"))
    new_names = {f"samples_{i:06d}.pkl" for i in range(n_files)}
    for old_f in old_files:
        if old_f.name not in new_names:
            old_f.unlink()

    # 3. Write new compact_index
    with open(old_idx_path, "wb") as f:
        pickle.dump(new_idx, f, protocol=4)

    # 4. Clean up tmp dir
    tmp_dir.rmdir()

    print(f"  kept={kept_total:,}  dropped={dropped_total:,}  "
          f"({dropped_total/(kept_total+dropped_total)*100:.1f}% removed)  "
          f"files={n_files}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir",
                        default="blind_localization/data/atlas_data/compact_atlas_lp_eval")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would happen without writing")
    args = parser.parse_args()

    base = Path(args.base_dir)

    # Step 1: Compute shared fine_ids across train, val, test
    print("=== Computing shared class set (train ∩ val ∩ test) ===")
    sets = {}
    for split in ["train", "val", "test"]:
        sets[split] = count_classes(base / split)
        print(f"  {split}: {len(sets[split])} classes")

    shared = sets["train"] & sets["val"] & sets["test"]
    print(f"\n  Shared: {len(shared)} classes\n")

    # Step 2: Filter each split
    print("=== Filtering splits ===")
    for split in SPLITS:
        split_dir = base / split
        if not split_dir.is_dir():
            print(f"  [{split}] SKIP — directory not found")
            continue
        print(f"  [{split}]", end=" ", flush=True)
        filter_and_rewrite(split_dir, shared, dry_run=args.dry_run)

    print("\nDone.")


if __name__ == "__main__":
    main()
