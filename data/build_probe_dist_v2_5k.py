#!/usr/bin/env python3
"""Build compact_atlas_5k_probe_dist_v2 dataset.

Flattens compact_atlas_5k_probe_dist (group format) into individual channel
samples, with a ``probe_groups.pkl`` index for ProbeBatchSampler.

Key design:
  - Each sample = one LFP chunk from a specific channel on a specific probe.
  - Channels from different time windows on the SAME probe are valid in one batch.
  - ``probe_groups.pkl`` maps probe_id -> [sample_indices] so the batch sampler
    can form batches where all samples share a probe.
  - Probes with < MIN_PER_PROBE channels are excluded.
  - Total ~5K samples per split, distributed across probes with ≥ MIN_PER_PROBE
    samples each.

Sample format (5-tuple):
    (signal[3750], meta_str, label, depth_µm, ccf_coords)
    - signal:     np.float32[3750]  — raw LFP @ 1250 Hz
    - meta_str:   str               — session_twin_probe_elec_region
    - label:      dict|-1           — atlas hierarchy dict (seed) or -1 (sibling)
    - depth_µm:   np.float32[1]     — probe_vertical_position in µm
    - ccf_coords: np.float32[3]     — (ap, dv, lr) in µm from Allen CCF

Usage:
    singularity exec ${CONTAINER_DIR}/w2v2_cuda_cu128.sif \\
        python3 script/build_probe_dist_v2_5k.py
"""

import glob
import os
import pickle
import shutil

import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SRC_DIR        = "blind_localization/data/atlas_data/compact_atlas_5k_probe_dist"
DST_DIR        = "blind_localization/data/atlas_data/compact_atlas_5k_probe_dist_v2"
TARGET_SAMPLES = 5000
MIN_PER_PROBE  = 32    # minimum samples per probe (= minimum meaningful batch)
SEED           = 42
rng            = np.random.default_rng(SEED)


# ---------------------------------------------------------------------------
# Extract probe_id from meta_str: "{session}_{twin}_{probe}_{elec}_{region}"
# ---------------------------------------------------------------------------
def get_probe_id(meta_str):
    parts = meta_str.split("_")
    return f"{parts[0]}_{parts[2]}"   # session_probe


# ---------------------------------------------------------------------------
# Process one split
# ---------------------------------------------------------------------------
def process_split(split):
    src = os.path.join(SRC_DIR, split)
    dst = os.path.join(DST_DIR, split)
    os.makedirs(dst, exist_ok=True)

    # Load all groups from this split
    groups = []
    for fp in sorted(glob.glob(os.path.join(src, "samples_*.pkl"))):
        groups.extend(pickle.load(open(fp, "rb")))
    print(f"  {len(groups):,} groups loaded")

    # Flatten all channels from all groups into individual samples,
    # indexed by probe_id
    probe_samples = {}  # probe_id -> list of (signal, meta_str, label, depth, ccf)
    for g in groups:
        K = g["signals"].shape[0]
        for k in range(K):
            signal   = g["signals"][k]
            depth    = np.array([g["depths"][k]], dtype=np.float32)
            ccf      = np.array(g["ccf_coords"][k], dtype=np.float32)  # [3] = (ap, dv, lr)
            label    = g["labels"][k]
            if label is None:
                label = -1
            meta_str = g["meta_strs"][k]
            pid      = get_probe_id(meta_str)
            if pid not in probe_samples:
                probe_samples[pid] = []
            probe_samples[pid].append((signal, meta_str, label, depth, ccf))

    total_channels = sum(len(v) for v in probe_samples.values())
    print(f"  {total_channels:,} total channels across {len(probe_samples)} probes")

    # Filter probes with fewer than MIN_PER_PROBE samples
    eligible = {pid: samps for pid, samps in probe_samples.items()
                if len(samps) >= MIN_PER_PROBE}
    print(f"  {len(eligible)} probes with >= {MIN_PER_PROBE} channels "
          f"({sum(len(v) for v in eligible.values()):,} channels)")

    if not eligible:
        raise RuntimeError(f"No probes with >= {MIN_PER_PROBE} channels in {split}")

    # Cap probes so MIN_PER_PROBE * num_probes <= TARGET_SAMPLES
    max_probes = TARGET_SAMPLES // MIN_PER_PROBE
    probe_ids = sorted(eligible.keys())
    if len(probe_ids) > max_probes:
        # Keep probes with most channels for better batching
        probe_ids = sorted(probe_ids, key=lambda p: len(eligible[p]), reverse=True)
        probe_ids = sorted(probe_ids[:max_probes])
        print(f"  Capped to {len(probe_ids)} probes (max {max_probes} for "
              f"TARGET={TARGET_SAMPLES}, MIN_PER_PROBE={MIN_PER_PROBE})")

    # Distribute TARGET_SAMPLES across selected probes proportionally
    total_eligible = sum(len(eligible[pid]) for pid in probe_ids)

    # Proportional allocation, floored to MIN_PER_PROBE
    allocations = {}
    for pid in probe_ids:
        frac = len(eligible[pid]) / total_eligible
        alloc = max(MIN_PER_PROBE, int(round(frac * TARGET_SAMPLES)))
        alloc = min(alloc, len(eligible[pid]))
        allocations[pid] = alloc

    # Adjust to hit exactly TARGET_SAMPLES
    actual = sum(allocations.values())
    remaining = TARGET_SAMPLES - actual

    if remaining > 0:
        for pid in rng.permutation(probe_ids):
            headroom = len(eligible[pid]) - allocations[pid]
            add = min(remaining, headroom)
            allocations[pid] += add
            remaining -= add
            if remaining <= 0:
                break
    elif remaining < 0:
        sorted_by_alloc = sorted(probe_ids, key=lambda p: allocations[p], reverse=True)
        for pid in sorted_by_alloc:
            excess = allocations[pid] - MIN_PER_PROBE
            remove = min(-remaining, excess)
            allocations[pid] -= remove
            remaining += remove
            if remaining >= 0:
                break

    actual_total = sum(allocations.values())
    print(f"  Allocated {actual_total:,} samples across {len(allocations)} probes")

    # Subsample each probe to its allocation
    all_samples = []
    probe_groups = {}  # probe_id -> [global_sample_indices]
    global_idx = 0

    for pid in probe_ids:
        n_take = allocations[pid]
        pool = eligible[pid]
        if n_take < len(pool):
            chosen = rng.choice(len(pool), size=n_take, replace=False)
            chosen.sort()
            samples = [pool[i] for i in chosen]
        else:
            samples = pool

        indices = list(range(global_idx, global_idx + len(samples)))
        probe_groups[pid] = indices
        all_samples.extend(samples)
        global_idx += len(samples)

    print(f"  {len(all_samples):,} final samples, {len(probe_groups)} probes")

    # Stats
    per_probe_counts = [len(v) for v in probe_groups.values()]
    depths = np.array([float(s[3][0]) for s in all_samples])
    n_labeled = sum(1 for s in all_samples if s[2] != -1 and s[2] is not None)
    print(f"  per-probe: min={min(per_probe_counts)}, max={max(per_probe_counts)}, "
          f"mean={np.mean(per_probe_counts):.1f}")
    print(f"  depth range: {depths.min():.0f} – {depths.max():.0f} µm")
    print(f"  labeled (seed channels): {n_labeled:,} / {len(all_samples):,}")

    # Save samples
    SAMPLES_PER_FILE = 5000
    file_list   = []
    cumulative  = [0]
    running     = 0
    n_files     = 0

    for start in range(0, len(all_samples), SAMPLES_PER_FILE):
        chunk = all_samples[start:start + SAMPLES_PER_FILE]
        fname = f"samples_{n_files:06d}.pkl"
        fpath = os.path.join(dst, fname)
        with open(fpath, "wb") as f:
            pickle.dump(chunk, f, protocol=pickle.HIGHEST_PROTOCOL)
        sz_mb = os.path.getsize(fpath) / 1e6
        running += len(chunk)
        cumulative.append(running)
        file_list.append(os.path.join(DST_DIR, split, fname))
        n_files += 1
        print(f"  saved {fname}: {len(chunk)} samples ({sz_mb:.1f} MB)")

    # Save compact_index.pkl
    idx = {
        "n_samples":         len(all_samples),
        "n_files":           n_files,
        "samples_per_file":  SAMPLES_PER_FILE,
        "file_list":         file_list,
        "cumulative_counts": cumulative,
        "split_name":        split,
        "label_type":        "atlas_hierarchy",
        "has_coordinates":   True,
        "coordinate_system": "probe_depth",
        "coordinate_units":  "micrometers",
        "item_format": (
            "5-tuple: (signal[3750], meta_str, label_dict_or_-1, depth_µm[1], ccf_coords[3]). "
            "depth_µm[0] = probe_vertical_position in µm. "
            "ccf_coords = (ap, dv, lr) in µm from Allen CCF. "
            "label is -1 for sibling channels (no atlas label). "
            "Use probe_groups.pkl for same-probe batching."
        ),
    }
    with open(os.path.join(dst, "compact_index.pkl"), "wb") as f:
        pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Save probe_groups.pkl
    with open(os.path.join(dst, "probe_groups.pkl"), "wb") as f:
        pickle.dump(probe_groups, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  saved probe_groups.pkl ({len(probe_groups)} probes)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Source:      {SRC_DIR}")
    print(f"Destination: {DST_DIR}")
    print(f"Target samples per split: {TARGET_SAMPLES}")
    print(f"Min samples per probe:    {MIN_PER_PROBE}")
    print()

    os.makedirs(DST_DIR, exist_ok=True)

    for split in ["train", "val", "test"]:
        print(f"\n=== {split} ===")
        process_split(split)

    # Copy metadata from probe_dist (same sessions/classes)
    for fname in ["metadata.pkl", "metadata_fixed_105.pkl"]:
        src_f = os.path.join(SRC_DIR, fname)
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(DST_DIR, fname))
    print("\nCopied metadata files")
    print("\nDone!")


if __name__ == "__main__":
    main()
