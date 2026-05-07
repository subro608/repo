#!/usr/bin/env python3
"""Filter compact balanced data to exclude specific label IDs.

Creates a new compact data directory with the excluded samples removed.
Does NOT modify the original data.

Usage:
    python filter_compact_data.py \
        --input blind_localization/data/compact_balanced_session_level \
        --output blind_localization/data/compact_balanced_no_misc \
        --exclude-labels 12
"""

import argparse
import os
import pickle
from pathlib import Path


def filter_split(input_dir, output_dir, exclude_labels):
    """Filter one split (train/val/test) of compact data."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load index
    with open(input_dir / "compact_index.pkl", "rb") as f:
        index = pickle.load(f)

    file_list = index["file_list"]
    samples_per_file = 200
    new_file_list = []
    new_cumulative = [0]
    out_file_idx = 0
    buffer = []

    total_kept = 0
    total_removed = 0

    for file_idx in range(len(file_list)):
        filename = Path(file_list[file_idx]).name
        filepath = input_dir / filename
        with open(filepath, "rb") as f:
            samples = pickle.load(f)

        for sample in samples:
            label_id = sample[2]
            if label_id in exclude_labels:
                total_removed += 1
                continue
            buffer.append(sample)
            total_kept += 1

            if len(buffer) >= samples_per_file:
                out_name = f"samples_{out_file_idx:04d}.pkl"
                out_path = output_dir / out_name
                with open(out_path, "wb") as f:
                    pickle.dump(buffer, f)
                new_file_list.append(str(out_path))
                new_cumulative.append(new_cumulative[-1] + len(buffer))
                buffer = []
                out_file_idx += 1

    # Flush remaining
    if buffer:
        out_name = f"samples_{out_file_idx:04d}.pkl"
        out_path = output_dir / out_name
        with open(out_path, "wb") as f:
            pickle.dump(buffer, f)
        new_file_list.append(str(out_path))
        new_cumulative.append(new_cumulative[-1] + len(buffer))

    # Write new index
    new_index = {
        "n_samples": total_kept,
        "file_list": new_file_list,
        "cumulative_counts": new_cumulative,
    }
    with open(output_dir / "compact_index.pkl", "wb") as f:
        pickle.dump(new_index, f)

    return total_kept, total_removed


def main():
    parser = argparse.ArgumentParser(description="Filter compact data to exclude labels")
    parser.add_argument("--input", type=str, required=True, help="Input compact data root")
    parser.add_argument("--output", type=str, required=True, help="Output filtered data root")
    parser.add_argument("--exclude-labels", type=int, nargs="+", required=True,
                        help="Label IDs to exclude (e.g. 12 for Misc)")
    args = parser.parse_args()

    exclude = set(args.exclude_labels)
    print(f"Excluding label IDs: {exclude}")

    for split in ["train", "val", "test"]:
        input_split = os.path.join(args.input, split)
        output_split = os.path.join(args.output, split)
        if not os.path.isdir(input_split):
            print(f"  Skipping {split}: {input_split} not found")
            continue
        kept, removed = filter_split(input_split, output_split, exclude)
        print(f"  {split}: kept={kept}, removed={removed}")

    print(f"\nFiltered data written to: {args.output}")


if __name__ == "__main__":
    main()
