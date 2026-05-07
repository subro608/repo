#!/usr/bin/env python3
"""For each Allen region, find the top-3 nearest IBL regions by:
  (1) embedding centroid cosine distance
  (2) CCF xyz centroid Euclidean distance (µm)

Inputs:  embeddings.npz from embed_allen_ibl.py
Outputs: centroid_top3_emb.csv, centroid_top3_xyz.csv (both under --out_dir)

Login-node safe: no CompactDataset import — pure numpy/pandas.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd


def group_centroids(vecs, acrs, min_count=1):
    df = pd.DataFrame(vecs)
    df["acr"] = acrs
    g = df.groupby("acr")
    counts = g.size().rename("n")
    cents = g.mean()
    keep = counts[counts >= min_count].index
    return cents.loc[keep].values, list(keep), counts.loc[keep].values


def cosine_dist(a, b):
    a_n = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_n = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return 1.0 - a_n @ b_n.T


def euclid_dist(a, b):
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def topk_table(allen_acrs, ibl_acrs, dist_mat, allen_n, ibl_n, k=3):
    if len(allen_acrs) == 0 or len(ibl_acrs) == 0:
        raise ValueError(
            f"Empty centroid set (allen={len(allen_acrs)}, ibl={len(ibl_acrs)})")
    k = min(k, len(ibl_acrs))
    rows = []
    for i, a_acr in enumerate(allen_acrs):
        order = np.argsort(dist_mat[i])
        row = {"allen_acr": a_acr, "n_allen": int(allen_n[i])}
        for r in range(k):
            j = order[r]
            row[f"top{r+1}_ibl_acr"] = ibl_acrs[j]
            row[f"top{r+1}_dist"] = float(dist_mat[i, j])
            row[f"top{r+1}_n_ibl"] = int(ibl_n[j])
        row["match_top1"] = (row["top1_ibl_acr"] == a_acr)
        if a_acr in ibl_acrs:
            self_idx = ibl_acrs.index(a_acr)
            row["self_rank"] = int(order.tolist().index(self_idx)) + 1
            row["self_dist"] = float(dist_mat[i, self_idx])
        else:
            row["self_rank"] = -1
            row["self_dist"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True,
                    help="Path to embeddings.npz from embed_allen_ibl.py")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_count_allen", type=int, default=10,
                    help="Drop Allen acrs with <N samples")
    ap.add_argument("--min_count_ibl", type=int, default=5,
                    help="Drop IBL acrs with <N samples (sparser)")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[*] Loading {args.embeddings}", flush=True)
    z = np.load(args.embeddings, allow_pickle=True)
    a_emb = z["allen_embeddings"]; a_xyz = z["allen_xyz"]; a_acr = z["allen_fine_acr"]
    i_emb = z["ibl_embeddings"]; i_xyz = z["ibl_xyz"]; i_acr = z["ibl_fine_acr"]
    print(f"    allen={a_emb.shape} ({len(set(a_acr))} acrs)  "
          f"ibl={i_emb.shape} ({len(set(i_acr))} acrs)", flush=True)

    # Drop IBL rows with zero xyz (none expected here, but safe)
    valid_i = i_xyz.sum(1) != 0
    if (~valid_i).any():
        print(f"    dropping {(~valid_i).sum()} IBL rows with zero xyz", flush=True)
    valid_a = a_xyz.sum(1) != 0

    # ---- Embedding centroids ----
    print("[*] Embedding centroids", flush=True)
    a_cent_e, a_acrs_e, a_n_e = group_centroids(a_emb, a_acr, args.min_count_allen)
    i_cent_e, i_acrs_e, i_n_e = group_centroids(i_emb, i_acr, args.min_count_ibl)
    print(f"    allen kept {len(a_acrs_e)} acrs (n>={args.min_count_allen})  "
          f"ibl kept {len(i_acrs_e)} acrs (n>={args.min_count_ibl})", flush=True)
    d_emb = cosine_dist(a_cent_e, i_cent_e)
    df_emb = topk_table(a_acrs_e, i_acrs_e, d_emb, a_n_e, i_n_e, k=args.k)
    df_emb = df_emb.sort_values(["match_top1", "top1_dist"],
                                ascending=[False, True])
    p_emb = os.path.join(args.out_dir, "centroid_top3_emb.csv")
    df_emb.to_csv(p_emb, index=False, float_format="%.4f")
    n_match = int(df_emb["match_top1"].sum())
    print(f"[+] {p_emb}  (top1 exact match: {n_match}/{len(df_emb)} "
          f"= {100*n_match/len(df_emb):.1f}%)", flush=True)

    # ---- XYZ centroids ----
    print("[*] XYZ centroids", flush=True)
    a_cent_x, a_acrs_x, a_n_x = group_centroids(
        a_xyz[valid_a], np.asarray(a_acr)[valid_a], args.min_count_allen)
    i_cent_x, i_acrs_x, i_n_x = group_centroids(
        i_xyz[valid_i], np.asarray(i_acr)[valid_i], args.min_count_ibl)
    d_xyz = euclid_dist(a_cent_x, i_cent_x)
    df_xyz = topk_table(a_acrs_x, i_acrs_x, d_xyz, a_n_x, i_n_x, k=args.k)
    df_xyz = df_xyz.sort_values(["match_top1", "top1_dist"],
                                ascending=[False, True])
    p_xyz = os.path.join(args.out_dir, "centroid_top3_xyz.csv")
    df_xyz.to_csv(p_xyz, index=False, float_format="%.2f")
    n_match_x = int(df_xyz["match_top1"].sum())
    print(f"[+] {p_xyz}  (top1 exact match: {n_match_x}/{len(df_xyz)} "
          f"= {100*n_match_x/len(df_xyz):.1f}%)", flush=True)

    # Summary table
    summary = pd.DataFrame({
        "metric": ["embedding (cosine)", "xyz (euclid µm)"],
        "n_allen_acr": [len(df_emb), len(df_xyz)],
        "top1_match_pct": [100*n_match/len(df_emb),
                           100*n_match_x/len(df_xyz)],
        "median_top1_dist": [float(df_emb["top1_dist"].median()),
                             float(df_xyz["top1_dist"].median())],
    })
    p_sum = os.path.join(args.out_dir, "centroid_alignment_summary.csv")
    summary.to_csv(p_sum, index=False, float_format="%.3f")
    print(f"[+] {p_sum}")
    print("\n=== Summary ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
