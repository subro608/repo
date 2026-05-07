"""add_rigid_to_refined.py

Add `gauss_rigid` and `gauss_wrigid` keys to existing
`refine_posthoc_fullft/refined_predictions.npz` files.

Both stages mirror the rigid Kabsch fit added in
`ray_results/Neurips_2026/recompute_refined_3d_metrics.py`, but adapted to
Allen in-domain test predictions:
  - Per-channel on-probe coordinate is `(probe_horizontal_position, 0,
    probe_vertical_position)` from `data/channels.csv` (real Allen NP1.0
    geometry; no `(ch//2)*20` assumption).
  - Channel consensus is applied first (unweighted for `gauss_rigid`,
    inverse-variance weighted using `stds` for `gauss_wrigid`).
  - Per-probe Kabsch (det=+1 rotation + translation) maps on-probe coords
    to consensus xyz; weights for the weighted variant are
    `1 / mean(||σ||)²` per channel.

Operates on the fullft row only:
  predictions:  <model_dir>/finetune_gaussian_fullft/gaussian_predictions.npz
  npz to edit:  <model_dir>/refine_posthoc_fullft/refined_predictions.npz
"""

import argparse
import os
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ALPHA_ROOT   = Path(os.path.expandvars("${REPO_ROOT}"))
RESULTS_DIR  = Path(os.path.expandvars("${RESULTS_DIR}/Neurips_2026"))
DATASET_DIR  = ALPHA_ROOT / os.path.expandvars("${DATA_DIR}/atlas_data/eval")
CHANNELS_CSV = ALPHA_ROOT / "data" / "channels.csv"

VARIANTS = {
    "probe_dist": "w2v2_{scale}_probe_dist_v2_matched",
    "distc":      "w2v2_{scale}_distc_best",
    "ssl_masked": "w2v2_{scale}_quantizer_best_v3",
}
SCALES = ["5k", "25k", "75k", "240k", "1M"]
GAUSS_SUBDIR  = "finetune_gaussian_fullft"
REFINE_SUBDIR = "refine_posthoc_fullft"


# ── meta + geometry ──────────────────────────────────────────────────────────

def extract_meta_from_dataset(split_name):
    """Return (probe_ids, channel_ids) parallel arrays of strings, in the
    same order samples are concatenated when the npz is built."""
    split_dir = DATASET_DIR / split_name
    files = sorted(f for f in os.listdir(split_dir) if f.startswith("samples_"))
    pids, chans = [], []
    for fname in files:
        with open(split_dir / fname, "rb") as f:
            samples = pickle.load(f)
        for s in samples:
            parts = str(s[1]).split("_")
            pids.append(parts[2])
            chans.append(parts[3])
    return np.asarray(pids), np.asarray(chans)


def load_channel_geometry(channels_csv):
    """channel_id (str) → (probe_horizontal_position_µm, probe_vertical_position_µm)."""
    df = pd.read_csv(
        channels_csv,
        usecols=["id", "probe_horizontal_position", "probe_vertical_position"],
    )
    return {
        str(int(row["id"])): (
            float(row["probe_horizontal_position"]),
            float(row["probe_vertical_position"]),
        )
        for _, row in df.iterrows()
    }


# ── Kabsch + consensus ───────────────────────────────────────────────────────

def kabsch_rigid(P, Q, weights=None):
    """Weighted Kabsch: find R (3×3 rotation, det=+1) and t (3,) minimizing
    Σ_i w_i ‖R·P_i + t − Q_i‖²."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, dtype=np.float64)
    s = w.sum()
    if s <= 0:
        w = np.ones_like(w)
        s = w.sum()
    w = w / s
    p_mean = (w[:, None] * P).sum(0)
    q_mean = (w[:, None] * Q).sum(0)
    P0 = P - p_mean
    Q0 = Q - q_mean
    H = (P0 * w[:, None]).T @ Q0
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    t = q_mean - R @ p_mean
    return R, t


def channel_consensus(pred_xyz, pids, chans, sigmas=None):
    """Per (pid, channel) mean across time windows. Unweighted if sigmas
    is None; else inverse-variance weighted."""
    key_to_idx = defaultdict(list)
    for i, (p, c) in enumerate(zip(pids, chans)):
        key_to_idx[(p, c)].append(i)

    refined = pred_xyz.copy()
    for _, idxs in key_to_idx.items():
        a = np.asarray(idxs, dtype=np.int64)
        if sigmas is None:
            mean = pred_xyz[a].mean(axis=0)
        else:
            ss = sigmas[a]
            ww = 1.0 / (ss ** 2 + 1e-6)
            wn = ww / ww.sum(axis=0, keepdims=True)
            mean = (pred_xyz[a] * wn).sum(axis=0)
        refined[a] = mean
    return refined


def rigid_probe_fit_allen(pred_xyz, pids, chans, ch_geom,
                          sigmas=None, use_weights=False):
    """Per-probe Kabsch on Allen NP geometry.

    Steps:
      1. Channel consensus (weighted if `use_weights and sigmas is not None`).
      2. Group consensus xyz by probe.
      3. For each probe with ≥ 3 channels covered by `ch_geom`, fit Kabsch
         from on-probe coords (x_horiz, 0, depth) → predicted xyz.
      4. Replace every sample's xyz with R · (x_horiz, 0, depth) + t.
    Channels missing from `ch_geom` are left at the consensus value.
    Probes with < 3 covered channels or < 1 µm depth span are skipped
    (kept at consensus xyz).
    """
    base = channel_consensus(
        pred_xyz, pids, chans,
        sigmas=sigmas if (use_weights and sigmas is not None) else None,
    )

    key_to_idx = defaultdict(list)
    for i, (p, c) in enumerate(zip(pids, chans)):
        key_to_idx[(p, c)].append(i)

    probe_entries = defaultdict(list)
    for (pid, ch), idxs in key_to_idx.items():
        if ch not in ch_geom:
            continue
        x_h, d = ch_geom[ch]
        idx_arr = np.asarray(idxs, dtype=np.int64)
        cent = base[idx_arr[0]]  # all idxs share xyz post-consensus
        w = None
        if use_weights and sigmas is not None:
            s = sigmas[idx_arr]
            s_mean = float(np.linalg.norm(s, axis=1).mean())
            w = 1.0 / (s_mean ** 2 + 1e-6)
        probe_entries[pid].append((cent, (x_h, 0.0, d), idx_arr, w))

    refined = base.copy()
    n_ok, n_skip, n_missing_ch = 0, 0, 0
    for pid, entries in probe_entries.items():
        if len(entries) < 3:
            n_skip += 1
            continue
        on_probe = np.array([e[1] for e in entries], dtype=np.float64)
        cents    = np.array([e[0] for e in entries], dtype=np.float64)
        if on_probe[:, 2].max() - on_probe[:, 2].min() < 1.0:
            n_skip += 1
            continue
        weights = None
        if use_weights and sigmas is not None:
            weights = np.array([e[3] for e in entries], dtype=np.float64)
        R, t = kabsch_rigid(on_probe, cents, weights=weights)
        for _, p_op, idx_arr, _ in entries:
            new_xyz = R @ np.asarray(p_op, dtype=np.float64) + t
            refined[idx_arr] = new_xyz
        n_ok += 1
    # Probes with all channels missing from ch_geom never enter probe_entries.
    all_pids = set(pids)
    n_missing_ch = len(all_pids - set(probe_entries.keys()))
    return refined, (n_ok, n_skip, n_missing_ch)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()),
                        choices=list(VARIANTS.keys()))
    parser.add_argument("--scales", nargs="+", default=SCALES, choices=SCALES)
    args = parser.parse_args()

    print("Loading channels.csv ...")
    ch_geom = load_channel_geometry(CHANNELS_CSV)
    print(f"  {len(ch_geom):,} channel entries")

    print("Extracting test fold metadata (once for all models) ...")
    pids_list, chans_list = [], []
    for fold in range(1, 6):
        p, c = extract_meta_from_dataset(f"test_fold{fold}")
        pids_list.append(p)
        chans_list.append(c)
    probes   = np.concatenate(pids_list)
    channels = np.concatenate(chans_list)
    in_geom = sum(1 for c in set(channels) if c in ch_geom)
    print(f"  {len(probes):,} samples, {len(set(probes))} probes, "
          f"{len(set(zip(probes, channels)))} unique channels, "
          f"{in_geom}/{len(set(channels))} channels in channels.csv")

    for vk in args.variants:
        for scale in args.scales:
            mdir  = RESULTS_DIR / VARIANTS[vk].format(scale=scale)
            gpath = mdir / GAUSS_SUBDIR  / "gaussian_predictions.npz"
            rpath = mdir / REFINE_SUBDIR / "refined_predictions.npz"

            if not gpath.exists():
                print(f"[skip] {vk:11s} {scale:>4s}: missing  {gpath}")
                continue
            if not rpath.exists():
                print(f"[skip] {vk:11s} {scale:>4s}: missing  {rpath}  "
                      f"(run refine_xyz_posthoc.py first)")
                continue

            print(f"\n[{vk} {scale}] processing ...")
            with np.load(gpath, allow_pickle=True) as g:
                preds = np.asarray(g["preds"])
                true  = np.asarray(g["true"])
                stds  = np.asarray(g["stds"])
            if len(preds) != len(probes):
                print(f"  [skip] length mismatch: preds={len(preds)} "
                      f"meta={len(probes)}")
                continue

            r_unwt, info_unwt = rigid_probe_fit_allen(
                preds, probes, channels, ch_geom,
                sigmas=None, use_weights=False)
            r_wt, info_wt = rigid_probe_fit_allen(
                preds, probes, channels, ch_geom,
                sigmas=stds, use_weights=True)

            err_raw = float(np.sqrt(((preds   - true) ** 2).sum(1).mean()))
            err_un  = float(np.sqrt(((r_unwt  - true) ** 2).sum(1).mean()))
            err_w   = float(np.sqrt(((r_wt    - true) ** 2).sum(1).mean()))
            print(f"  RMSE raw={err_raw:.0f}  rigid={err_un:.0f}  "
                  f"wrigid={err_w:.0f}  µm")
            print(f"  rigid: probes ok/skip/no-geom = "
                  f"{info_unwt[0]}/{info_unwt[1]}/{info_unwt[2]}")

            with np.load(rpath, allow_pickle=True) as r:
                existing = {k: np.asarray(r[k]) for k in r.files}
            existing["gauss_rigid"]  = r_unwt
            existing["gauss_wrigid"] = r_wt
            np.savez(rpath, **existing)
            print(f"  ✓ wrote keys gauss_rigid + gauss_wrigid → {rpath}")

    print("\nDone.")


if __name__ == "__main__":
    main()
