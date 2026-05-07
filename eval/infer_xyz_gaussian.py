#!/usr/bin/env python3
"""Pure-inference runner for the Gaussian XYZ head.

Loads a trained `best_gaussian_xyz_model.pt` (backbone + Gaussian head + coord
normalization stats) and runs it over one or more CompactDataset splits. No
training, no optimizer — just forward passes.

Output: `gaussian_predictions.npz` matching the schema consumed by
`refine_xyz_posthoc.py`:
    preds  [N, 3]  — µm (denormalized)
    stds   [N, 3]  — µm (denormalized)
    true   [N, 3]  — µm (from CompactDataset coords; zeros if unavailable)
    split_idx [N] — which split each sample came from (string array)

Sample order within each split is preserved (shuffle=False), so the posthoc
refinement can recover probe_id/channel_id by reading the pickle files in the
same order.

Usage:
    singularity exec --nv ${CONTAINER_DIR}/w2v2_cuda_cu128_ray.sif \\
        python3 Lfp2vec_benchmarks/scripts/infer_xyz_gaussian.py \\
            --checkpoint <model_dir>/finetune_gaussian/best_gaussian_xyz_model.pt \\
            --config Lfp2vec_benchmarks/configs/wav2vec2_probe_dist_v2_embedonly_full.yaml \\
            --dataset-dir blind_localization/data/atlas_data/compact_atlas_<session> \\
            --splits test \\
            --output-dir <model_dir>/finetune_gaussian_session
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from scipy.stats import spearmanr
from sklearn.metrics import r2_score

BENCH_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA_ROOT = os.path.dirname(BENCH_ROOT)
sys.path.insert(0, BENCH_ROOT)
sys.path.insert(0, ALPHA_ROOT)

from blind_localization.data.lazyloader_dataset import CompactDataset
from backbones import get_backbone
from utils.preprocessing import preprocess_batch

from scripts.finetune_xyz_gaussian import (
    GaussianXYZHead, GaussianXYZFineTuneModel,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def make_dataloader(split_dir, batch_size, num_workers):
    ds = CompactDataset(
        split_dir, include_labels=True, gpu_resample=True, atlas_depth=9
    )
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return dl, ds


@torch.no_grad()
def infer_split(model, dataloader, y_mean, y_std, needs_resample):
    model.eval()
    y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=DEVICE)
    y_std_t = torch.tensor(y_std, dtype=torch.float32, device=DEVICE)

    mus, logvars, trues = [], [], []
    for batch in dataloader:
        waveforms, _, coords = batch[0], batch[1], batch[2]
        waveforms = waveforms.float().to(DEVICE, non_blocking=True)
        waveforms = preprocess_batch(waveforms, needs_resample)

        mu_n, log_var_n = model(waveforms)
        mu = mu_n * y_std_t + y_mean_t
        log_var = log_var_n + 2 * torch.log(y_std_t)

        mus.append(mu.cpu().numpy())
        logvars.append(log_var.cpu().numpy())
        trues.append(coords.numpy().astype(np.float32))

    preds = np.concatenate(mus, 0)
    logvars = np.concatenate(logvars, 0)
    trues = np.concatenate(trues, 0)
    stds = np.sqrt(np.exp(logvars))
    return preds, stds, trues


def maybe_metrics(preds, trues):
    """Compute spatial metrics only if we actually have ground truth (nonzero)."""
    if np.allclose(trues, 0.0):
        return None
    r2 = r2_score(trues, preds, multioutput="uniform_average")
    errors = np.sqrt(((preds - trues) ** 2).sum(axis=1))
    rhos = [spearmanr(trues[:, a], preds[:, a])[0] for a in range(3)]
    return {
        "r2": float(r2),
        "mean_rho": float(np.mean(rhos)),
        "mean_err_um": float(errors.mean()),
        "median_err_um": float(np.median(errors)),
        "p95_err_um": float(np.percentile(errors, 95)),
    }


def main():
    p = argparse.ArgumentParser(description="Gaussian XYZ inference (no training)")
    p.add_argument("--checkpoint", required=True,
                   help="Path to best_gaussian_xyz_model.pt wrapper")
    p.add_argument("--config", required=True,
                   help="Backbone config YAML (must match training config)")
    p.add_argument("--backbone", default=None,
                   help="Override backbone type (default: from checkpoint)")
    p.add_argument("--dataset-dir", required=True,
                   help="CompactDataset root (contains split subdirs)")
    p.add_argument("--splits", default="test",
                   help="Comma-separated split subdirs (e.g. 'test' or "
                        "'test_fold1,test_fold2,test_fold3,test_fold4,test_fold5')")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log(f"Device: {DEVICE}")
    log(f"Output: {args.output_dir}")

    # ── Load checkpoint wrapper ──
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

    # ── Build backbone + head, load weights ──
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["rand_init"] = True  # skip HF pretrained; ckpt overwrites all weights
    backbone = get_backbone(backbone_name, config).to(DEVICE)
    if int(backbone.hidden_dim) != hidden_dim:
        raise RuntimeError(
            f"backbone hidden_dim ({backbone.hidden_dim}) does not match "
            f"checkpoint hidden_dim ({hidden_dim}). The --config is wrong "
            f"for this checkpoint."
        )
    head = GaussianXYZHead(input_dim=hidden_dim).to(DEVICE)
    model = GaussianXYZFineTuneModel(backbone, head).to(DEVICE)

    # Strict load — pure inference must not silently skip weights.
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint load mismatch: {len(missing)} missing, "
            f"{len(unexpected)} unexpected. "
            f"missing[:5]={missing[:5]} unexpected[:5]={unexpected[:5]}"
        )
    needs_resample = backbone.needs_resampling

    # ── Iterate splits ──
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    all_preds, all_stds, all_true = [], [], []
    all_split_idx = []
    per_split_metrics = {}

    for split in splits:
        split_dir = os.path.join(args.dataset_dir, split)
        if not os.path.isdir(split_dir):
            # Hard-fail: Stage 2 reads exactly the same splits and would
            # otherwise crash on FileNotFoundError mid-pipeline.
            raise FileNotFoundError(
                f"split dir not found: {split_dir}. All splits in --splits "
                f"must exist under --dataset-dir."
            )
        log(f"\nSplit: {split}  ({split_dir})")
        t0 = time.time()
        dl, ds = make_dataloader(split_dir, args.batch_size, args.num_workers)
        log(f"  {len(ds):,} samples  ({len(dl):,} batches)")
        if len(ds) == 0:
            raise RuntimeError(f"split {split} has 0 samples")

        preds, stds, trues = infer_split(model, dl, y_mean, y_std, needs_resample)
        elapsed = time.time() - t0
        log(f"  inference time: {elapsed:.1f}s  ({len(preds)/elapsed:.0f} samples/s)")

        m = maybe_metrics(preds, trues)
        if m is not None:
            log(f"  metrics: err={m['mean_err_um']:.0f}µm  "
                f"med={m['median_err_um']:.0f}µm  "
                f"R²={m['r2']:.4f}  ρ={m['mean_rho']:.4f}")
            per_split_metrics[split] = m
        else:
            log(f"  no ground-truth coords in split (skipping metrics)")

        all_preds.append(preds)
        all_stds.append(stds)
        all_true.append(trues)
        all_split_idx.append(np.full(len(preds), split, dtype=object))

    if not all_preds:
        log("ERROR: no valid splits processed")
        sys.exit(1)

    preds = np.concatenate(all_preds, 0)
    stds = np.concatenate(all_stds, 0)
    trues = np.concatenate(all_true, 0)
    split_idx = np.concatenate(all_split_idx, 0).astype(str)

    out_npz = os.path.join(args.output_dir, "gaussian_predictions.npz")
    np.savez(out_npz, preds=preds, stds=stds, true=trues, split_idx=split_idx)
    log(f"\nSaved {len(preds):,} predictions → {out_npz}")

    summary = {
        "checkpoint": args.checkpoint,
        "config": args.config,
        "backbone": backbone_name,
        "dataset_dir": args.dataset_dir,
        "splits": splits,
        "n_samples": int(len(preds)),
        "per_split_metrics": per_split_metrics,
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
    }
    m_all = maybe_metrics(preds, trues)
    if m_all is not None:
        summary["overall_metrics"] = m_all
        log(f"  overall: err={m_all['mean_err_um']:.0f}µm  "
            f"med={m_all['median_err_um']:.0f}µm  "
            f"R²={m_all['r2']:.4f}")

    with open(os.path.join(args.output_dir, "infer_gaussian_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"Saved summary → {os.path.join(args.output_dir, 'infer_gaussian_results.json')}")


if __name__ == "__main__":
    main()
