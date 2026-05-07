#!/usr/bin/env python3
"""Cross-dataset XYZ prediction evaluator.

Loads an ft_gauss checkpoint (best_gaussian_xyz_model.pt) and runs it on
the test folds of an arbitrary dataset. De-normalizes predictions using
the checkpoint's saved y_mean/y_std (the source training distribution's
stats), computes per-axis + mean metrics against target ground truth.

Intended for 4-way cross-eval:
  - Allen-ckpt  · Allen-test  (in-distribution baseline)
  - Allen-ckpt  · IBL-test    (OOD: Allen → IBL)
  - IBL-ckpt    · Allen-test  (OOD: IBL → Allen)
  - IBL-ckpt    · IBL-test    (in-distribution IBL baseline)

Inputs:
  --ckpt        <path to best_gaussian_xyz_model.pt>
                  Wrapper dict with keys: backbone_state_dict, head_state_dict,
                  y_mean, y_std, hidden_dim, backbone
  --config      <path to backbone config YAML>
  --data-dir    <root of target dataset; auto-detects test_fold naming>
  --output-dir  <output directory for predictions.npz + metrics.json>
  --batch-size  default 32
  --num-workers default 4

Auto-detects test-fold convention:
  Allen-style: test_fold1..test_fold5
  IBL-style:   test_fold_0..test_fold_4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_ROOT = os.path.dirname(SCRIPT_DIR)
ALPHA_ROOT = os.path.dirname(BENCH_ROOT)
sys.path.insert(0, BENCH_ROOT)
sys.path.insert(0, os.path.join(BENCH_ROOT, "pretraining"))
sys.path.insert(0, os.path.join(BENCH_ROOT, "finetune"))
sys.path.insert(0, ALPHA_ROOT)

from data.lazyloader_dataset import CompactDataset  # noqa: E402
from backbones import get_backbone  # noqa: E402
from utils.preprocessing import preprocess_batch  # noqa: E402
from finetune_xyz_gaussian import (  # noqa: E402
    GaussianXYZHead, GaussianXYZFineTuneModel, detect_splits, make_dataloader,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AXIS_NAMES = ["AP", "DV", "ML"]


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


@torch.no_grad()
def infer_fold(model, dataloader, y_mean, y_std, needs_resample):
    """Run inference on one test fold. Returns de-normalized preds + true + stds (µm)."""
    model.eval()
    y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=DEVICE)
    y_std_t = torch.tensor(y_std, dtype=torch.float32, device=DEVICE)

    mus, logvars, trues = [], [], []
    for batch in dataloader:
        waveforms, _, coords = batch[0], batch[1], batch[2]
        waveforms = waveforms.float().to(DEVICE, non_blocking=True)
        waveforms = preprocess_batch(waveforms, needs_resample)
        coords = coords.float().to(DEVICE, non_blocking=True)

        mu_n, log_var_n = model(waveforms)
        # De-normalize: predictions are in z-scored space of the training distribution
        mu = mu_n * y_std_t + y_mean_t
        log_var = log_var_n + 2 * torch.log(y_std_t)

        mus.append(mu.cpu().numpy())
        logvars.append(log_var.cpu().numpy())
        trues.append(coords.cpu().numpy())

    preds = np.concatenate(mus, 0)
    logvars = np.concatenate(logvars, 0)
    true = np.concatenate(trues, 0)
    stds = np.sqrt(np.exp(logvars))
    return preds, true, stds


def compute_metrics(preds: np.ndarray, true: np.ndarray) -> dict:
    """Per-axis + aggregate metrics."""
    errs = np.sqrt(((preds - true) ** 2).sum(axis=1))
    r2_per_axis = {ax: float(r2_score(true[:, i], preds[:, i]))
                   for i, ax in enumerate(AXIS_NAMES)}
    rho_per_axis = {}
    for i, ax in enumerate(AXIS_NAMES):
        r, _ = spearmanr(true[:, i], preds[:, i])
        rho_per_axis[ax] = float(r)
    err_per_axis = {ax: float(np.abs(preds[:, i] - true[:, i]).mean())
                    for i, ax in enumerate(AXIS_NAMES)}
    return {
        "mean_err_3d":    float(errs.mean()),
        "median_err_3d":  float(np.median(errs)),
        "p95_err_3d":     float(np.percentile(errs, 95)),
        "rmse_3d":        float(np.sqrt((errs ** 2).mean())),
        "r2_mean":        float(np.mean(list(r2_per_axis.values()))),
        "rho_mean":       float(np.mean(list(rho_per_axis.values()))),
        "r2_per_axis":    r2_per_axis,
        "rho_per_axis":   rho_per_axis,
        "abs_err_per_axis": err_per_axis,
        "n_samples":      int(len(true)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-dataset XYZ inference + metrics")
    p.add_argument("--ckpt", required=True,
                   help="Path to best_gaussian_xyz_model.pt (wrapper dict with "
                        "backbone_state_dict, head_state_dict, y_mean, y_std, hidden_dim, backbone)")
    p.add_argument("--config", required=True,
                   help="Path to backbone config YAML (must match ckpt's SSL pretraining config)")
    p.add_argument("--data-dir", required=True,
                   help="Target dataset root; auto-detects test-fold naming")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log(f"Device: {DEVICE}")
    log(f"Ckpt:     {args.ckpt}")
    log(f"Config:   {args.config}")
    log(f"Data dir: {args.data_dir}")
    log(f"Output:   {args.output_dir}")

    # ── Load ckpt ──
    raw = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict) or "backbone_state_dict" not in raw:
        raise ValueError(
            f"Ckpt {args.ckpt} is not a ft_gauss wrapper dict "
            f"(missing backbone_state_dict). Got keys: "
            f"{list(raw.keys()) if isinstance(raw, dict) else type(raw).__name__}"
        )
    y_mean = np.asarray(raw["y_mean"], dtype=np.float32)
    y_std = np.asarray(raw["y_std"], dtype=np.float32)
    ckpt_backbone = raw.get("backbone", "wav2vec2")
    hidden_dim = raw.get("hidden_dim", 768)
    log(f"  Source y_mean={y_mean.tolist()}, y_std={y_std.tolist()}")
    log(f"  Backbone={ckpt_backbone}, hidden_dim={hidden_dim}, "
        f"best_epoch={raw.get('best_epoch', '?')}")

    # ── Build model and load weights ──
    # Force rand_init=True: we already have the full backbone in the wrapper ckpt,
    # so skip any HF download/cache dependence (see memory feedback_w2v2_rand_init_inference).
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if isinstance(cfg, dict):
        for sub in (cfg, cfg.get("backbone", {}) if isinstance(cfg.get("backbone", {}), dict) else {},
                    cfg.get("model", {}) if isinstance(cfg.get("model", {}), dict) else {}):
            if isinstance(sub, dict):
                sub["rand_init"] = True
    backbone = get_backbone(ckpt_backbone, cfg)

    # Validate hidden_dim matches the constructed backbone before loading
    bb_hidden = getattr(backbone, "output_dim", None) or getattr(backbone, "hidden_dim", None)
    if bb_hidden is not None and bb_hidden != hidden_dim:
        raise RuntimeError(
            f"hidden_dim mismatch: ckpt={hidden_dim} but backbone built with {bb_hidden} "
            f"(config drift between SSL and cross-eval?)"
        )
    missing_b, unexpected_b = backbone.load_state_dict(raw["backbone_state_dict"], strict=False)
    # Hard-fail if the checkpoint didn't actually populate the backbone
    total_ckpt_keys = len(raw["backbone_state_dict"])
    loaded_keys = total_ckpt_keys - len(unexpected_b)
    if loaded_keys == 0:
        raise RuntimeError(
            f"Backbone load populated 0 keys (ckpt had {total_ckpt_keys}). "
            f"Unexpected keys (first 3): {unexpected_b[:3]}"
        )
    if missing_b:
        log(f"  WARNING backbone: {len(missing_b)} missing keys (first 3: {missing_b[:3]})")
    if unexpected_b:
        log(f"  WARNING backbone: {len(unexpected_b)} unexpected keys (first 3: {unexpected_b[:3]})")

    head = GaussianXYZHead(input_dim=hidden_dim)
    missing_h, unexpected_h = head.load_state_dict(raw["head_state_dict"], strict=True)
    if missing_h or unexpected_h:
        raise RuntimeError(f"Head load mismatch: missing={missing_h}, unexpected={unexpected_h}")
    model = GaussianXYZFineTuneModel(backbone, head).to(DEVICE)
    needs_resample = backbone.needs_resampling

    # ── Iterate target test folds ──
    _, _, test_prefix, test_indices = detect_splits(args.data_dir)
    log(f"\n  Test folds: {test_prefix}{{{test_indices[0]}..{test_indices[-1]}}}")

    all_preds, all_true, all_stds, per_fold = [], [], [], []
    for fold in test_indices:
        fold_dir = os.path.join(args.data_dir, f"{test_prefix}{fold}")
        if not os.path.isdir(fold_dir):
            raise RuntimeError(
                f"Expected test fold directory missing: {fold_dir}. "
                f"Refusing to publish partial 'overall' metrics."
            )
        t0 = time.time()
        test_dl, _ = make_dataloader(fold_dir, args.batch_size, args.num_workers, shuffle=False)
        preds, true, stds = infer_fold(model, test_dl, y_mean, y_std, needs_resample)
        fold_m = compute_metrics(preds, true)
        log(f"  {test_prefix}{fold}: N={fold_m['n_samples']:,}  "
            f"err={fold_m['mean_err_3d']:.0f}µm (med={fold_m['median_err_3d']:.0f})  "
            f"R²={fold_m['r2_mean']:.4f}  ρ={fold_m['rho_mean']:.4f}  "
            f"[{time.time()-t0:.0f}s]")
        per_fold.append({"fold": f"{test_prefix}{fold}", **fold_m})
        all_preds.append(preds)
        all_true.append(true)
        all_stds.append(stds)

    if not all_preds:
        raise RuntimeError(f"No test folds found under {args.data_dir}")

    preds = np.concatenate(all_preds, 0)
    true = np.concatenate(all_true, 0)
    stds = np.concatenate(all_stds, 0)
    overall = compute_metrics(preds, true)
    log(f"\n  OVERALL: N={overall['n_samples']:,}  "
        f"err={overall['mean_err_3d']:.1f}µm  "
        f"RMSE={overall['rmse_3d']:.1f}µm  "
        f"R²={overall['r2_mean']:.4f}  ρ={overall['rho_mean']:.4f}")
    log(f"  Per axis err (µm): "
        f"AP={overall['abs_err_per_axis']['AP']:.0f}  "
        f"DV={overall['abs_err_per_axis']['DV']:.0f}  "
        f"ML={overall['abs_err_per_axis']['ML']:.0f}")
    log(f"  Per axis R²:       "
        f"AP={overall['r2_per_axis']['AP']:.4f}  "
        f"DV={overall['r2_per_axis']['DV']:.4f}  "
        f"ML={overall['r2_per_axis']['ML']:.4f}")

    # ── Save ──
    np.savez(
        os.path.join(args.output_dir, "predictions.npz"),
        preds=preds, true=true, stds=stds,
        y_mean=y_mean, y_std=y_std,
    )
    summary = {
        "ckpt": args.ckpt,
        "config": args.config,
        "data_dir": args.data_dir,
        "source_y_mean": y_mean.tolist(),
        "source_y_std": y_std.tolist(),
        "ckpt_best_epoch": raw.get("best_epoch", None),
        "overall": overall,
        "per_fold": per_fold,
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"\n  Wrote {args.output_dir}/predictions.npz")
    log(f"  Wrote {args.output_dir}/metrics.json")


if __name__ == "__main__":
    main()
