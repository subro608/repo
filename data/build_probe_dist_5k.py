#!/usr/bin/env python3
"""Build atlas_data/probe_dist_5k dataset.

SSL technique: probe-distance contrastive learning.
  - Each dataset item is a GROUP of K channels recorded simultaneously from
    the same Neuropixels probe at the same time window.
  - During training, batch_size channels are sampled from one group and passed
    through the encoder. The contrastive loss uses |depth_i - depth_j| (µm along
    the probe shank) as the SSL signal: nearby channels → similar embeddings,
    far apart → dissimilar. Distances are within-probe ONLY — never compare
    channels across probes.
  - CCF coords and atlas labels are stored for downstream linear probing ONLY,
    not used in SSL.

Dataset item format (one item = one group):
    {
      'signals':    np.float32[K, 3750]  — K simultaneous channel LFPs
      'depths':     np.float32[K]        — probe_vertical_position µm
      'dist_matrix':np.float32[K, K]     — |depth_i - depth_j| µm (pre-computed)
      'ccf_coords': np.float32[K, 3]     — (ap, dv, lr) µm, linear probing only
      'labels':     list[dict|None]      — atlas label for seed channel only; None for siblings
                                           (siblings weren't in atlas_data/scale_5k)
      'meta_strs':  list[str]            — real meta for seed; "{s}_{t}_{p}_{e}_unknown" for siblings
    }

Built from atlas_data/scale_5k:
  - 5K groups per split (one group per atlas_data/scale_5k sample)
  - 105 depth-9 atlas classes inherited from atlas_data/scale_5k
  - Train/val/test session splits inherited from atlas_data/scale_5k
  - Each group contains the atlas_data/scale_5k channel + all sibling channels
    from the same probe+time_window in the raw pickle, up to MAX_CHANNELS total

Errors are raised immediately — no silent fallbacks.

Usage:
    singularity exec ${CONTAINER_DIR}/${CONTAINER} \\
        python3 script/build_probe_dist_5k.py
"""

import gc
import glob
import os
import pickle
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SRC_DIR      = os.path.expandvars("${DATA_DIR}/atlas_data/scale_5k")
DST_DIR      = os.path.expandvars("${DATA_DIR}/atlas_data/probe_dist_5k")
RAW_DIR      = "data/Allen_w2v2/Allen"
CHANNELS_CSV = "data/channels.csv"
MAX_CHANNELS = 32   # max channels per group (subsample if probe has more)
SEED         = 42
rng          = np.random.default_rng(SEED)


# ---------------------------------------------------------------------------
# Build channel lookup from channels.csv
#   electrode_id -> (probe_vertical_position, ap, dv, lr)
# ---------------------------------------------------------------------------
def build_channel_lookup(channels_csv):
    df = pd.read_csv(channels_csv)
    lookup = {}
    for _, row in df.iterrows():
        eid   = int(row["id"])
        depth = float(row["probe_vertical_position"])
        ap    = float(row["anterior_posterior_ccf_coordinate"]) if not pd.isna(row["anterior_posterior_ccf_coordinate"]) else float("nan")
        dv    = float(row["dorsal_ventral_ccf_coordinate"])     if not pd.isna(row["dorsal_ventral_ccf_coordinate"])     else float("nan")
        lr    = float(row["left_right_ccf_coordinate"])         if not pd.isna(row["left_right_ccf_coordinate"])         else float("nan")
        lookup[eid] = (depth, ap, dv, lr)
    print(f"  channel lookup: {len(lookup):,} entries")
    return lookup


# ---------------------------------------------------------------------------
# Load raw probe pickle, index only the time windows we need
#   returns: {t_win_str: {electrode_id_str: np.float32[3750]}}
# ---------------------------------------------------------------------------
def index_probe(pickle_path, needed_twins):
    with open(pickle_path, "rb") as f:
        recs = pickle.load(f)
    index = defaultdict(dict)
    for signal, meta in recs:
        parts = meta.split("_")
        if len(parts) < 5:
            raise ValueError(f"Malformed meta_str '{meta}' in {pickle_path}")
        t_win, elec = parts[1], parts[3]
        if t_win in needed_twins:
            if elec in index[t_win]:
                raise ValueError(
                    f"Duplicate entry for t_win={t_win} electrode={elec} "
                    f"in {pickle_path}."
                )
            index[t_win][elec] = np.asarray(signal, dtype=np.float32)
    return index


# ---------------------------------------------------------------------------
# Build one group from a atlas_data/scale_5k sample + its probe siblings
# ---------------------------------------------------------------------------
def build_group(seed_sample, t_win, probe_index, ch_lookup, max_channels):
    """
    seed_sample: one atlas_data/scale_5k tuple (signal, meta_str, label, coords)
    Returns a group dict with all simultaneous channels from same probe+time_window.
    Raises on any missing electrode or metadata issue.
    """
    parts = seed_sample[1].split("_")
    if len(parts) < 5:
        raise ValueError(f"Malformed seed meta_str: '{seed_sample[1]}'")

    if t_win not in probe_index:
        raise ValueError(f"Time window {t_win} not found in probe index.")

    seed_elec = parts[3]
    if seed_elec not in probe_index[t_win]:
        raise ValueError(
            f"Seed electrode {seed_elec} not found at t_win={t_win} "
            f"in raw pickle. Cannot build group."
        )

    # Collect ALL channels at this time window (including the seed channel)
    channels = []  # (depth, signal, ccf, label, meta_str, eid)
    for elec_str, sig in probe_index[t_win].items():
        eid = int(elec_str)
        if eid not in ch_lookup:
            if elec_str == seed_elec:
                raise ValueError(
                    f"Seed electrode {eid} at t_win={t_win} not in channels.csv."
                )
            continue
        depth, ap, dv, lr = ch_lookup[eid]
        if np.isnan(depth):
            if elec_str == seed_elec:
                raise ValueError(
                    f"Seed electrode {eid} at t_win={t_win} has NaN probe_vertical_position."
                )
            continue
        # Skip channels with bad signals (all-zero or any NaN)
        if np.any(np.isnan(sig)):
            if elec_str == seed_elec:
                raise ValueError(
                    f"Seed electrode {eid} at t_win={t_win} has NaN signal values."
                )
            continue
        if np.all(sig == 0.0):
            if elec_str == seed_elec:
                raise ValueError(
                    f"Seed electrode {eid} at t_win={t_win} has all-zero signal."
                )
            continue
        # Seed channel gets real label/meta; siblings get None label (SSL doesn't use labels)
        if elec_str == seed_elec:
            label    = seed_sample[2]
            meta_str = seed_sample[1]
        else:
            label    = None
            meta_str = f"{parts[0]}_{t_win}_{parts[2]}_{elec_str}_unknown"
        channels.append((float(depth), sig, (ap, dv, lr), label, meta_str, eid))

    if len(channels) == 0:
        raise ValueError(f"No channels found at t_win={t_win}.")

    # Subsample to max_channels if needed, always keeping the seed channel
    if len(channels) > max_channels:
        seed_ch = next(c for c in channels if str(c[5]) == seed_elec)
        others  = [c for c in channels if str(c[5]) != seed_elec]
        # Uniform coverage across depth range via linspace indices
        others.sort(key=lambda x: x[0])
        n_others = max_channels - 1
        indices  = np.linspace(0, len(others) - 1, n_others, dtype=int)
        others   = [others[i] for i in indices]
        channels = [seed_ch] + others
        rng.shuffle(channels)

    K = len(channels)
    signals      = np.zeros((K, 3750), dtype=np.float32)
    depths       = np.zeros(K,         dtype=np.float32)
    ccf_coords   = np.full((K, 3),     float("nan"), dtype=np.float32)
    labels       = []
    meta_strs    = []

    for k, (depth, sig, (ap, dv, lr), label, meta_str, eid) in enumerate(channels):
        signals[k]    = sig
        depths[k]     = depth
        ccf_coords[k] = [ap, dv, lr]
        labels.append(label)
        meta_strs.append(meta_str)

    dist_matrix = np.abs(depths[:, None] - depths[None, :]).astype(np.float32)

    return {
        "signals":     signals,      # [K, 3750]
        "depths":      depths,       # [K]  probe_vertical_position µm
        "dist_matrix": dist_matrix,  # [K, K]  |depth_i - depth_j| µm
        "ccf_coords":  ccf_coords,   # [K, 3]  linear probing only
        "labels":      labels,       # list[dict|None]  linear probing only
        "meta_strs":   meta_strs,    # list[str]
    }


# ---------------------------------------------------------------------------
# Process one split
# ---------------------------------------------------------------------------
def process_split(split, ch_lookup):
    src = os.path.join(SRC_DIR, split)
    dst = os.path.join(DST_DIR, split)
    os.makedirs(dst, exist_ok=True)

    # Load all atlas_data/scale_5k samples
    samples = []
    for fp in sorted(glob.glob(os.path.join(src, "samples_*.pkl"))):
        samples.extend(pickle.load(open(fp, "rb")))
    print(f"  {len(samples):,} samples (= groups to build)")

    # Validate meta_str format upfront
    for i, s in enumerate(samples):
        parts = s[1].split("_")
        if len(parts) < 5:
            raise ValueError(f"Sample {i} has malformed meta_str: '{s[1]}'")

    # Group by (session, probe) → needed t-windows
    probe_twins   = defaultdict(set)   # (session, probe) -> {t_win, ...}
    probe_indices = defaultdict(list)  # (session, probe) -> [sample_idx, ...]
    for i, s in enumerate(samples):
        p = s[1].split("_")
        probe_twins  [(p[0], p[2])].add(p[1])
        probe_indices[(p[0], p[2])].append(i)

    print(f"  {len(probe_twins)} unique (session, probe) pairs")

    groups = [None] * len(samples)

    for pi, ((session, probe), twins) in enumerate(probe_twins.items()):
        pkl_path = os.path.join(RAW_DIR, f"{session}_{probe}.pickle")

        if (pi + 1) % 20 == 0 or pi == 0:
            print(f"  [{pi+1}/{len(probe_twins)}] {session}_{probe} "
                  f"({len(twins)} t-windows)")

        if not os.path.exists(pkl_path):
            raise FileNotFoundError(
                f"Raw pickle not found: {pkl_path}\n"
                f"  Needed by {len(probe_indices[(session, probe)])} samples."
            )

        pidx = index_probe(pkl_path, twins)

        for i in probe_indices[(session, probe)]:
            s      = samples[i]
            t_win  = s[1].split("_")[1]
            groups[i] = build_group(s, t_win, pidx, ch_lookup, MAX_CHANNELS)

        del pidx
        gc.collect()

    # All groups must be filled
    missing = [i for i, g in enumerate(groups) if g is None]
    if missing:
        raise RuntimeError(
            f"{len(missing)} groups not built in {split}: "
            f"indices {missing[:10]}{'...' if len(missing) > 10 else ''}"
        )

    # Stats
    ksizes = [g["signals"].shape[0] for g in groups]
    print(f"  channels per group: min={min(ksizes)}, max={max(ksizes)}, "
          f"mean={np.mean(ksizes):.1f}")

    # Verify 105 classes (inherited from atlas_data/scale_5k)
    classes = set()
    for g in groups:
        for lbl in g["labels"]:
            if lbl is not None:
                md = lbl.get("max_depth", 0)
                classes.add(lbl.get(min(9, md), "unknown"))
    if len(classes) != 105:
        raise RuntimeError(
            f"Expected exactly 105 depth-9 classes in {split}, got {len(classes)}"
        )
    print(f"  depth-9 classes: {len(classes)} ✓")

    # Save
    SAMPLES_PER_FILE = 5000
    file_list, cumulative = [], [0]
    running = n_files = 0
    for start in range(0, len(groups), SAMPLES_PER_FILE):
        chunk = groups[start:start + SAMPLES_PER_FILE]
        fname = f"samples_{n_files:06d}.pkl"
        fpath = os.path.join(dst, fname)
        with open(fpath, "wb") as f:
            pickle.dump(chunk, f, protocol=pickle.HIGHEST_PROTOCOL)
        sz_mb = os.path.getsize(fpath) / 1e6
        running += len(chunk)
        cumulative.append(running)
        file_list.append(os.path.join(DST_DIR, split, fname))
        n_files += 1
        print(f"  saved {fname}: {len(chunk)} groups ({sz_mb:.0f} MB)")

    idx = {
        "n_samples":        len(groups),
        "n_files":          n_files,
        "samples_per_file": SAMPLES_PER_FILE,
        "file_list":        file_list,
        "cumulative_counts": cumulative,
        "split_name":       split,
        "label_type":       "atlas_hierarchy",
        "has_coordinates":  True,
        "coordinate_system": "CCF_v3",
        "coordinate_units": "micrometers",
        "max_channels":     MAX_CHANNELS,
        "item_format": (
            "dict: signals[K,3750], depths[K], dist_matrix[K,K] "
            "(|depth_i-depth_j| µm within-probe), ccf_coords[K,3], "
            "labels[K], meta_strs[K]. "
            "K <= MAX_CHANNELS. All channels from same probe+time_window. "
            "SSL uses dist_matrix only. CCF/labels for linear probing only."
        ),
    }
    with open(os.path.join(dst, "compact_index.pkl"), "wb") as f:
        pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Source:      {SRC_DIR}")
    print(f"Destination: {DST_DIR}")
    print(f"Max channels per group: {MAX_CHANNELS}")
    print()

    print("Loading channel lookup from channels.csv...")
    ch_lookup = build_channel_lookup(CHANNELS_CSV)
    print()

    os.makedirs(DST_DIR, exist_ok=True)

    for split in ["train", "val", "test"]:
        print(f"\n=== {split} ===")
        process_split(split, ch_lookup)

    shutil.copy2(os.path.join(SRC_DIR, "metadata.pkl"),
                 os.path.join(DST_DIR, "metadata.pkl"))
    for extra in ["metadata_fixed_105.pkl"]:
        src_f = os.path.join(SRC_DIR, extra)
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(DST_DIR, extra))
    print("\nCopied metadata files")
    print("\nDone!")


if __name__ == "__main__":
    main()
