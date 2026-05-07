#!/usr/bin/env python3
"""Pure-inference runner for the Gaussian XYZ head on RAW Allen session pickles.

Raw layout: `data/Allen_w2v2/Allen/{session_id}_{probe_id}.pickle`, each file
~3-4 GB containing a list of `(signal[3750], meta_str)` 2-tuples — NO coords,
NO atlas labels.

Memory strategy: process ONE pickle at a time end-to-end (load → batch through
GPU → drop). No DataLoader workers, no global cache. With 4 GB pickles and
6 probes per session this stays under ~5 GB resident.

`--sessions all` is INTENTIONALLY rejected — the raw corpus is ~1.3 TB and
this script is designed for one or a few sessions at a time.

Output schema:
    preds       [N, 3]   µm
    stds        [N, 3]   µm
    true        [N, 3]   µm  (zeros where channels.csv has no GT)
    has_gt      [N]      bool
    meta_strs   [N]      str
    session_ids [N]      str
    probe_ids   [N]      str
    channel_ids [N]      str

Usage:
    singularity exec --nv ${CONTAINER_DIR}/w2v2_cuda_cu128_ray.sif \\
        python3 Lfp2vec_benchmarks/scripts/infer_xyz_gaussian_raw.py \\
            --checkpoint <ckpt>/best_gaussian_xyz_model.pt \\
            --config Lfp2vec_benchmarks/configs/wav2vec2_probe_dist_v2_embedonly_full.yaml \\
            --sessions 715093703 \\
            --output-dir <out>/session_715093703/infer_gaussian
"""

import argparse
import gc
import glob
import json
import os
import pickle
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml

from scipy.stats import spearmanr
from sklearn.metrics import r2_score

BENCH_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA_ROOT = os.path.dirname(BENCH_ROOT)
sys.path.insert(0, BENCH_ROOT)
sys.path.insert(0, ALPHA_ROOT)

from backbones import get_backbone
from utils.preprocessing import preprocess_batch

from scripts.finetune_xyz_gaussian import (
    GaussianXYZHead, GaussianXYZFineTuneModel,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_RAW_DIR = os.path.join(ALPHA_ROOT, "data/Allen_w2v2/Allen")
DEFAULT_CHANNELS_CSV = os.path.join(ALPHA_ROOT, "data/channels.csv")
SIGNAL_LEN = 3750  # 3 sec @ 1250 Hz


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ─── Numpy pickle compat shim ──────────────────────────────────────

class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def _safe_pickle_load(path):
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except ModuleNotFoundError:
            f.seek(0)
            return _NumpyCompatUnpickler(f).load()


# ─── Per-file streaming inference ──────────────────────────────────

@torch.no_grad()
def infer_one_file(model, samples, batch_size, y_mean_t, y_std_t, needs_resample):
    """Run one pickle worth of (signal, meta_str) tuples through the model.

    Returns: preds [n, 3], stds [n, 3], meta_strs [n].
    """
    n = len(samples)
    preds = np.empty((n, 3), dtype=np.float32)
    stds = np.empty((n, 3), dtype=np.float32)
    meta_strs = [s[1] for s in samples]

    # Stage signals into a contiguous float32 array, then iterate batches.
    # 3750 floats * 4 bytes = 15 KB/sample → ~3.5 GB for 240k chunks. Fine.
    sig_buf = np.empty((n, SIGNAL_LEN), dtype=np.float32)
    for i, s in enumerate(samples):
        x = np.asarray(s[0], dtype=np.float32)
        if len(x) >= SIGNAL_LEN:
            sig_buf[i] = x[:SIGNAL_LEN]
        else:
            sig_buf[i, :len(x)] = x
            sig_buf[i, len(x):] = 0.0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = torch.from_numpy(sig_buf[start:end]).to(DEVICE, non_blocking=True)
        batch = preprocess_batch(batch, needs_resample)
        mu_n, log_var_n = model(batch)
        mu = mu_n * y_std_t + y_mean_t
        log_var = log_var_n + 2 * torch.log(y_std_t)
        preds[start:end] = mu.cpu().numpy()
        stds[start:end] = np.sqrt(np.exp(log_var.cpu().numpy()))

    del sig_buf
    return preds, stds, meta_strs


# ─── GT lookup from channels.csv ───────────────────────────────────

def build_channel_gt(channels_csv):
    df = pd.read_csv(
        channels_csv,
        usecols=[
            "id",
            "anterior_posterior_ccf_coordinate",
            "dorsal_ventral_ccf_coordinate",
            "left_right_ccf_coordinate",
        ],
    )
    df = df.dropna(subset=[
        "anterior_posterior_ccf_coordinate",
        "dorsal_ventral_ccf_coordinate",
        "left_right_ccf_coordinate",
    ])
    out = {}
    for _, row in df.iterrows():
        out[str(int(row["id"]))] = (
            float(row["anterior_posterior_ccf_coordinate"]),
            float(row["dorsal_ventral_ccf_coordinate"]),
            float(row["left_right_ccf_coordinate"]),
        )
    return out


def maybe_metrics(true, preds, mask):
    if mask.sum() == 0:
        return None
    t = true[mask]
    p = preds[mask]
    r2 = r2_score(t, p, multioutput="uniform_average")
    errors = np.sqrt(((t - p) ** 2).sum(axis=1))
    rhos = [spearmanr(t[:, a], p[:, a])[0] for a in range(3)]
    return {
        "n_evaluated": int(mask.sum()),
        "r2": float(r2),
        "mean_rho": float(np.mean(rhos)),
        "mean_err_um": float(errors.mean()),
        "median_err_um": float(np.median(errors)),
        "p95_err_um": float(np.percentile(errors, 95)),
    }


# ─── Main ──────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Gaussian XYZ inference on raw Allen pickles")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--backbone", default=None)
    p.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    p.add_argument("--sessions", required=True,
                   help="Comma-separated session IDs. 'all' is intentionally not supported.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--channels-csv", default=DEFAULT_CHANNELS_CSV)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    if args.sessions.strip().lower() == "all":
        raise SystemExit(
            "ERROR: --sessions all is not supported (raw corpus is ~1.3 TB). "
            "Pass an explicit comma-sep list of session IDs."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    log(f"Device: {DEVICE}")
    log(f"Output: {args.output_dir}")

    # ── Resolve session list → file paths ──
    sessions_set = [s.strip() for s in args.sessions.split(",") if s.strip()]
    file_paths = []
    for sid in sessions_set:
        matches = sorted(glob.glob(os.path.join(args.raw_dir, f"{sid}_*.pickle")))
        if not matches:
            raise FileNotFoundError(
                f"no pickles found for session {sid} in {args.raw_dir}"
            )
        file_paths.extend(matches)
    log(f"sessions: {sessions_set}  →  {len(file_paths)} probe files")

    # ── Load checkpoint ──
    log(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    y_mean = np.asarray(ckpt["y_mean"], dtype=np.float32)
    y_std = np.asarray(ckpt["y_std"], dtype=np.float32)
    hidden_dim = int(ckpt["hidden_dim"])
    backbone_name = args.backbone or ckpt.get("backbone", "wav2vec2")
    log(f"  backbone={backbone_name}, hidden_dim={hidden_dim}, "
        f"best_epoch={ckpt.get('best_epoch', '?')}")
    log(f"  y_mean={y_mean.tolist()}")
    log(f"  y_std={y_std.tolist()}")

    # ── Build model ──
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["rand_init"] = True  # skip HF pretrained; ckpt overwrites all weights
    backbone = get_backbone(backbone_name, config).to(DEVICE)
    if int(backbone.hidden_dim) != hidden_dim:
        raise RuntimeError(
            f"backbone hidden_dim ({backbone.hidden_dim}) != ckpt hidden_dim ({hidden_dim})"
        )
    head = GaussianXYZHead(input_dim=hidden_dim).to(DEVICE)
    model = GaussianXYZFineTuneModel(backbone, head).to(DEVICE)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint load mismatch: {len(missing)} missing, "
            f"{len(unexpected)} unexpected. "
            f"missing[:5]={missing[:5]} unexpected[:5]={unexpected[:5]}"
        )
    model.eval()
    needs_resample = backbone.needs_resampling

    y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=DEVICE)
    y_std_t = torch.tensor(y_std, dtype=torch.float32, device=DEVICE)

    # ── GT lookup (loaded once) ──
    if args.channels_csv and os.path.isfile(args.channels_csv):
        ch_to_xyz = build_channel_gt(args.channels_csv)
        log(f"Loaded GT for {len(ch_to_xyz):,} channels from channels.csv")
    else:
        ch_to_xyz = {}
        log("WARNING: no channels.csv → GT metrics will be skipped")

    # ── Stream files ──
    all_preds, all_stds = [], []
    all_meta = []
    t_global = time.time()

    for fp in file_paths:
        t_load = time.time()
        log(f"\n[{os.path.basename(fp)}] loading...")
        samples = _safe_pickle_load(fp)
        n = len(samples)
        log(f"  loaded {n:,} chunks ({time.time()-t_load:.1f}s)")

        t_inf = time.time()
        preds, stds, metas = infer_one_file(
            model, samples, args.batch_size, y_mean_t, y_std_t, needs_resample,
        )
        elapsed = time.time() - t_inf
        log(f"  inference: {elapsed:.1f}s ({n/elapsed:.0f} samples/s)")

        all_preds.append(preds)
        all_stds.append(stds)
        all_meta.extend(metas)

        # Drop pickle from memory before next file
        del samples
        gc.collect()

    log(f"\nAll files done in {time.time()-t_global:.0f}s")

    preds = np.concatenate(all_preds, 0)
    stds = np.concatenate(all_stds, 0)
    meta_strs = np.array(all_meta, dtype=object)
    n_total = len(preds)
    log(f"Total chunks: {n_total:,}")

    # ── Per-sample metadata + GT ──
    sess_ids = np.empty(n_total, dtype=object)
    probe_ids = np.empty(n_total, dtype=object)
    chan_ids = np.empty(n_total, dtype=object)
    true = np.zeros((n_total, 3), dtype=np.float32)
    has_gt = np.zeros(n_total, dtype=bool)

    for i, m in enumerate(meta_strs):
        parts = m.split("_")
        sess_ids[i] = parts[0]
        probe_ids[i] = parts[2]
        chan_ids[i] = parts[3]
        xyz = ch_to_xyz.get(parts[3])
        if xyz is not None:
            true[i] = xyz
            has_gt[i] = True

    overall_metrics = maybe_metrics(true, preds, has_gt)
    if overall_metrics:
        log(f"GT coverage: {has_gt.sum():,}/{n_total:,} "
            f"({100*has_gt.mean():.1f}%)")
        log(f"  err={overall_metrics['mean_err_um']:.0f}µm  "
            f"med={overall_metrics['median_err_um']:.0f}µm  "
            f"R²={overall_metrics['r2']:.4f}")

    # ── Save ──
    out_npz = os.path.join(args.output_dir, "gaussian_predictions.npz")
    np.savez(
        out_npz,
        preds=preds,
        stds=stds,
        true=true,
        has_gt=has_gt,
        meta_strs=meta_strs.astype(str),
        session_ids=sess_ids.astype(str),
        probe_ids=probe_ids.astype(str),
        channel_ids=chan_ids.astype(str),
    )
    log(f"Saved predictions → {out_npz}")

    summary = {
        "checkpoint": args.checkpoint,
        "config": args.config,
        "backbone": backbone_name,
        "raw_dir": args.raw_dir,
        "sessions": sessions_set,
        "n_files": len(file_paths),
        "n_chunks": int(n_total),
        "n_unique_probes": int(len(set(probe_ids))),
        "n_unique_channels": int(len(set(zip(probe_ids, chan_ids)))),
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "gt_coverage_frac": float(has_gt.mean()),
        "overall_metrics": overall_metrics,
    }
    with open(os.path.join(args.output_dir, "infer_gaussian_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log("Done.")


if __name__ == "__main__":
    main()
