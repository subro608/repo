#!/usr/bin/env python3
"""Build a small 5K atlas dataset from 75K for fast Ray Tune HP search.

Subsamples 5K train / 5K val / 5K test from compact_atlas_75k,
keeping only classes present in ALL 3 splits. Distributes samples
as evenly as possible across shared classes.

Usage (run inside container):
    singularity exec ${CONTAINER_DIR}/w2v2_cuda_cu128_ray.sif \
        python3 script/build_atlas_5k.py
"""

import os
import pickle
import random
import shutil
import collections
import numpy as np
from pathlib import Path

SEED = 42
TARGET_PER_SPLIT = 5000
SAMPLES_PER_FILE = 5000  # match 75K format

SRC = "blind_localization/data/atlas_data/compact_atlas_75k"
DST = "blind_localization/data/atlas_data/compact_atlas_5k"


def load_all_samples(split_dir):
    """Load all samples from a split directory."""
    files = sorted(f for f in os.listdir(split_dir) if f.startswith("samples_"))
    all_samples = []
    for fn in files:
        with open(os.path.join(split_dir, fn), "rb") as f:
            all_samples.extend(pickle.load(f))
    return all_samples


def get_class_key(sample, depth=9):
    """Get the effective class name for a sample at given depth."""
    hier = sample[2]
    max_d = hier.get("max_depth", 0)
    return hier.get(min(depth, max_d), "unknown")


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    print(f"Source: {SRC}")
    print(f"Destination: {DST}")
    print(f"Target: {TARGET_PER_SPLIT} samples per split")
    print()

    # Load all samples per split
    split_data = {}
    split_classes = {}
    for split in ["train", "val", "test"]:
        print(f"Loading {split}...")
        samples = load_all_samples(os.path.join(SRC, split))
        split_data[split] = samples
        print(f"  {len(samples)} samples loaded")

        # Group by class at depth 9
        by_class = collections.defaultdict(list)
        for i, s in enumerate(samples):
            by_class[get_class_key(s)].append(i)
        split_classes[split] = by_class
        print(f"  {len(by_class)} unique classes")

    # Find shared classes
    shared = (
        set(split_classes["train"].keys())
        & set(split_classes["val"].keys())
        & set(split_classes["test"].keys())
    )
    print(f"\nShared classes across all splits: {len(shared)}")

    # For each split, subsample TARGET_PER_SPLIT from shared classes only
    # Distribute as evenly as possible
    os.makedirs(DST, exist_ok=True)

    for split in ["train", "val", "test"]:
        by_class = split_classes[split]
        samples = split_data[split]

        # Filter to shared classes
        shared_classes = sorted(shared)
        n_classes = len(shared_classes)
        base_per_class = TARGET_PER_SPLIT // n_classes
        remainder = TARGET_PER_SPLIT % n_classes

        selected_indices = []
        class_counts = {}

        for i, cls in enumerate(shared_classes):
            indices = by_class[cls]
            # First `remainder` classes get one extra sample
            target = base_per_class + (1 if i < remainder else 0)
            target = min(target, len(indices))  # can't exceed available
            chosen = random.sample(indices, target)
            selected_indices.extend(chosen)
            class_counts[cls] = len(chosen)

        # If we're short (some classes had fewer than target), fill from largest classes
        deficit = TARGET_PER_SPLIT - len(selected_indices)
        if deficit > 0:
            print(f"  {split}: deficit of {deficit}, filling from largest classes")
            selected_set = set(selected_indices)
            for cls in sorted(shared_classes, key=lambda c: len(by_class[c]), reverse=True):
                remaining = [i for i in by_class[cls] if i not in selected_set]
                take = min(deficit, len(remaining))
                if take > 0:
                    extra = random.sample(remaining, take)
                    selected_indices.extend(extra)
                    selected_set.update(extra)
                    class_counts[cls] += take
                    deficit -= take
                if deficit <= 0:
                    break

        # Shuffle
        random.shuffle(selected_indices)
        selected_samples = [samples[i] for i in selected_indices]

        # Verify class coverage
        final_classes = set()
        for s in selected_samples:
            final_classes.add(get_class_key(s))

        print(f"\n{split}: {len(selected_samples)} samples, {len(final_classes)} classes")
        min_count = min(class_counts.values())
        max_count = max(class_counts.values())
        print(f"  per-class: min={min_count}, max={max_count}, "
              f"mean={np.mean(list(class_counts.values())):.1f}")

        # Save
        split_dir = os.path.join(DST, split)
        os.makedirs(split_dir, exist_ok=True)

        # Write sample files
        file_list = []
        n_files = 0
        for start in range(0, len(selected_samples), SAMPLES_PER_FILE):
            chunk = selected_samples[start : start + SAMPLES_PER_FILE]
            fname = f"samples_{n_files:06d}.pkl"
            with open(os.path.join(split_dir, fname), "wb") as f:
                pickle.dump(chunk, f, protocol=pickle.HIGHEST_PROTOCOL)
            file_list.append(fname)
            n_files += 1

        # Write compact_index.pkl
        cumulative = []
        running = 0
        for start in range(0, len(selected_samples), SAMPLES_PER_FILE):
            chunk_size = min(SAMPLES_PER_FILE, len(selected_samples) - start)
            running += chunk_size
            cumulative.append(running)

        index = {
            "n_samples": len(selected_samples),
            "n_files": n_files,
            "samples_per_file": SAMPLES_PER_FILE,
            "file_list": file_list,
            "cumulative_counts": cumulative,
            "split_name": split,
            "label_type": "atlas_hierarchy",
            "num_classes_by_depth": {},  # filled from metadata
            "has_coordinates": True,
            "coordinate_system": "CCF_v3",
            "coordinate_units": "micrometers",
        }
        with open(os.path.join(split_dir, "compact_index.pkl"), "wb") as f:
            pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"  Saved {n_files} files to {split_dir}/")

    # Copy metadata.pkl from source (same label maps)
    src_meta = os.path.join(SRC, "metadata.pkl")
    dst_meta = os.path.join(DST, "metadata.pkl")
    shutil.copy2(src_meta, dst_meta)
    print(f"\nCopied metadata.pkl from source")

    # Verification
    print("\n=== Verification ===")
    with open(dst_meta, "rb") as f:
        meta = pickle.load(f)
    eff = meta.get("effective_label_maps_by_depth", {})
    for d in sorted(eff.keys()):
        print(f"  depth {d}: {len(eff[d])} classes (from global effective map)")

    for split in ["train", "val", "test"]:
        split_dir = os.path.join(DST, split)
        with open(os.path.join(split_dir, "compact_index.pkl"), "rb") as f:
            idx = pickle.load(f)
        # Quick load check
        with open(os.path.join(split_dir, "samples_000000.pkl"), "rb") as f:
            samps = pickle.load(f)
        print(f"  {split}: {idx['n_samples']} samples, {idx['n_files']} files, "
              f"first file has {len(samps)} samples, "
              f"signal shape={samps[0][0].shape}")

    print("\nDone!")


if __name__ == "__main__":
    main()
