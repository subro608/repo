#!/usr/bin/env python3
"""Recompute nearest-IBL-region per monkey probe using Euclidean distance on centroids.

Reads embeddings.npz; writes nearest_ibl_regions_euclidean.csv + centroid_euclidean.npz
into the same directory.
"""
import argparse
import csv
import os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--top-k", type=int, default=15)
    args = ap.parse_args()

    d = np.load(args.embeddings, allow_pickle=True)
    ibl_emb = d["ibl_embeddings"].astype(np.float64)
    ibl_lab = d["ibl_fine_acr"]
    mky_emb = d["monkey_embeddings"].astype(np.float64)
    mky_lab = d["monkey_probe"]
    mky_area = d["monkey_area"] if "monkey_area" in d.files else None
    print(f"IBL {ibl_emb.shape}, Monkey {mky_emb.shape}")

    ibl_unique = np.unique(ibl_lab)
    ibl_cent = np.stack([ibl_emb[ibl_lab == r].mean(0) for r in ibl_unique])
    ibl_counts = np.array([(ibl_lab == r).sum() for r in ibl_unique])

    mky_unique = np.unique(mky_lab)
    mky_cent = np.stack([mky_emb[mky_lab == p].mean(0) for p in mky_unique])
    print(f"IBL centroids {ibl_cent.shape}, Monkey centroids {mky_cent.shape}")

    # Pairwise Euclidean distance [num_monkey, num_ibl]
    # ||m - i||^2 = ||m||^2 + ||i||^2 - 2 m·i
    m_sq = (mky_cent ** 2).sum(1, keepdims=True)
    i_sq = (ibl_cent ** 2).sum(1, keepdims=True).T
    dist = np.sqrt(np.maximum(m_sq + i_sq - 2 * mky_cent @ ibl_cent.T, 0.0))
    print(f"Distance matrix {dist.shape}  min={dist.min():.3f}  max={dist.max():.3f}")

    # Probe key → area map (for CSV annotation)
    probe_to_area = {}
    if mky_area is not None:
        for p in mky_unique:
            mask = mky_lab == p
            probe_to_area[p] = str(mky_area[mask][0])

    out_dir = os.path.dirname(args.embeddings)
    csv_path = os.path.join(out_dir, "nearest_ibl_regions_euclidean.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fout:
        w = csv.writer(fout)
        w.writerow(["monkey_probe", "monkey_area", "rank",
                    "ibl_fine_acr", "euclidean_dist", "ibl_n"])
        for pi, probe in enumerate(mky_unique):
            order = np.argsort(dist[pi])[:args.top_k]   # ascending: smallest dist first
            area = probe_to_area.get(probe, "?")
            for rank, j in enumerate(order, start=1):
                w.writerow([probe, area, rank, ibl_unique[j],
                            f"{dist[pi, j]:.4f}", int(ibl_counts[j])])
    print(f"Saved {csv_path}")

    npz_path = os.path.join(out_dir, "centroid_euclidean.npz")
    np.savez(npz_path, monkey_probes=mky_unique, ibl_fine_acrs=ibl_unique,
             ibl_counts=ibl_counts, dist=dist)
    print(f"Saved {npz_path}")


if __name__ == "__main__":
    main()
