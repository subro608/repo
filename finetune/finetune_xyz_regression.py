#!/usr/bin/env python3
"""Fine-tune full wav2vec2 backbone for XYZ coordinate regression.

End-to-end training: backbone.encode(waveform) → XYZ head → (AP, DV, ML) coords.
Unlike the frozen-embedding MLP approach (~782µm error), this unfreezes the backbone
to learn XYZ-relevant features directly.

Usage:
    python3 finetune_xyz_regression.py \
        --backbone wav2vec2 \
        --config configs/wav2vec2_probe_dist_v2_embedonly_full.yaml \
        --checkpoint /path/to/ssl_wav2vec2_best_valloss.pt \
        --output-dir /path/to/output/
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from scipy.stats import spearmanr
from sklearn.metrics import r2_score

import yaml

# Project imports
BENCH_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA_ROOT = os.path.dirname(BENCH_ROOT)
sys.path.insert(0, BENCH_ROOT)
sys.path.insert(0, ALPHA_ROOT)

from blind_localization.data.lazyloader_dataset import CompactDataset
from backbones import get_backbone
from utils.preprocessing import preprocess_batch

# ── Constants ──
LP_EVAL_DIR = os.path.join(
    ALPHA_ROOT, "blind_localization/data/atlas_data/compact_atlas_lp_eval"
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AXIS_NAMES = ["AP", "DV", "ML"]


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════
# XYZ Regression Head
# ═══════════════════════════════════════════════════════════════════

class XYZHead(nn.Module):
    """MLP head for XYZ regression on top of backbone embeddings."""

    def __init__(self, input_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        return self.net(x)


class XYZFineTuneModel(nn.Module):
    """Backbone + XYZ head for end-to-end fine-tuning."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, waveforms):
        emb = self.backbone.encode(waveforms)
        return self.head(emb)


# ═══════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════

def make_dataloader(split_dir, batch_size, num_workers, shuffle):
    ds = CompactDataset(
        split_dir, include_labels=True, gpu_resample=True, atlas_depth=9
    )
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return dl, ds


# ═══════════════════════════════════════════════════════════════════
# Training Loop
# ═══════════════════════════════════════════════════════════════════

def train_one_epoch(model, dataloader, optimizer, scheduler, criterion,
                    y_mean, y_std, needs_resample):
    model.train()
    total_loss = 0.0
    n_samples = 0

    y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=DEVICE)
    y_std_t = torch.tensor(y_std, dtype=torch.float32, device=DEVICE)

    for batch in dataloader:
        waveforms, labels, coords = batch[0], batch[1], batch[2]
        waveforms = waveforms.float().to(DEVICE, non_blocking=True)
        waveforms = preprocess_batch(waveforms, needs_resample)
        coords = coords.float().to(DEVICE, non_blocking=True)

        # Normalize targets
        coords_n = (coords - y_mean_t) / y_std_t

        pred = model(waveforms)
        loss = criterion(pred, coords_n)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        bs = waveforms.shape[0]
        total_loss += loss.item() * bs
        n_samples += bs

    return total_loss / max(n_samples, 1)


@torch.no_grad()
def evaluate(model, dataloader, y_mean, y_std, needs_resample):
    model.eval()
    all_preds = []
    all_true = []

    y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=DEVICE)
    y_std_t = torch.tensor(y_std, dtype=torch.float32, device=DEVICE)

    for batch in dataloader:
        waveforms, labels, coords = batch[0], batch[1], batch[2]
        waveforms = waveforms.float().to(DEVICE, non_blocking=True)
        waveforms = preprocess_batch(waveforms, needs_resample)
        coords = coords.float().to(DEVICE, non_blocking=True)

        pred_n = model(waveforms)
        # De-normalize
        pred = pred_n * y_std_t + y_mean_t

        all_preds.append(pred.cpu().numpy())
        all_true.append(coords.cpu().numpy())

    preds = np.concatenate(all_preds, 0)
    true = np.concatenate(all_true, 0)

    # Metrics
    r2 = r2_score(true, preds, multioutput="uniform_average")
    errors = np.sqrt(((preds - true) ** 2).sum(axis=1))
    mean_err = errors.mean()
    median_err = np.median(errors)
    p95_err = np.percentile(errors, 95)

    rho_vals = []
    for ax in range(3):
        rho, _ = spearmanr(true[:, ax], preds[:, ax])
        rho_vals.append(rho)
    mean_rho = np.mean(rho_vals)

    return {
        "r2": r2,
        "mean_rho": mean_rho,
        "mean_err": mean_err,
        "median_err": median_err,
        "p95_err": p95_err,
        "preds": preds,
        "true": true,
    }


# ═══════════════════════════════════════════════════════════════════
# Frozen Baseline (for comparison)
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_embeddings_for_split(backbone, split_dir, batch_size, num_workers,
                                  needs_resample):
    dl, ds = make_dataloader(split_dir, batch_size, num_workers, shuffle=False)
    backbone.eval()
    all_emb, all_coords = [], []
    for batch in dl:
        waveforms, labels, coords = batch[0], batch[1], batch[2]
        waveforms = waveforms.float().to(DEVICE, non_blocking=True)
        waveforms = preprocess_batch(waveforms, needs_resample)
        emb = backbone.encode(waveforms)
        all_emb.append(emb.cpu().numpy())
        all_coords.append(coords.numpy())
    return np.concatenate(all_emb, 0), np.concatenate(all_coords, 0)


def train_frozen_mlp(X_train, Y_train, X_val, Y_val, epochs=200, lr=1e-3):
    """Train MLP on frozen embeddings (baseline comparison)."""
    y_mean = Y_train.mean(axis=0)
    y_std = Y_train.std(axis=0)
    Y_train_n = (Y_train - y_mean) / y_std
    Y_val_n = (Y_val - y_mean) / y_std

    from torch.utils.data import TensorDataset
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(Y_train_n))
    train_dl = DataLoader(train_ds, batch_size=1024, shuffle=True, drop_last=True)

    head = XYZHead(input_dim=X_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.SmoothL1Loss()

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        head.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = head(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        head.eval()
        with torch.no_grad():
            xv = torch.tensor(X_val).to(DEVICE)
            yv = torch.tensor(Y_val_n).to(DEVICE)
            val_loss = criterion(head(xv), yv).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 15:
            log(f"  Frozen MLP early stop at epoch {epoch+1}")
            break

    head.load_state_dict(best_state)
    head.to(DEVICE).eval()

    # Evaluate
    def predict(X):
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), 4096):
                xb = torch.tensor(X[i:i+4096]).to(DEVICE)
                out = head(xb).cpu().numpy()
                preds.append(out * y_std + y_mean)
        return np.concatenate(preds, 0)

    return predict


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="wav2vec2")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3,
                        help="Learning rate for XYZ head")
    parser.add_argument("--lr-backbone", type=float, default=5e-6,
                        help="Learning rate for backbone encoder")
    parser.add_argument("--lr-cnn", type=float, default=0.0,
                        help="Learning rate for CNN feature extractor (0=frozen)")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--skip-frozen-baseline", action="store_true")
    parser.add_argument("--loss", type=str, default="smoothl1",
                        choices=["smoothl1", "mse"],
                        help="Loss function: smoothl1 (default) or mse")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log(f"Device: {DEVICE}")
    log(f"Output: {args.output_dir}")

    # ── Load config and backbone ──
    with open(args.config) as f:
        config = yaml.safe_load(f)

    log(f"Loading backbone: {args.backbone}")
    log(f"Config: {args.config}")
    log(f"Checkpoint: {args.checkpoint}")

    backbone = get_backbone(args.backbone, config)
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "backbone_state_dict" in raw:
        state = raw["backbone_state_dict"]
        log(f"Loaded backbone_state_dict from wrapper (epoch={raw.get('epoch', '?')})")
    elif isinstance(raw, dict) and "model_state_dict" in raw:
        state = raw["model_state_dict"]
        log(f"Loaded model_state_dict from wrapper")
    else:
        state = raw
        log(f"Loaded raw state_dict")
    missing, unexpected = backbone.load_state_dict(state, strict=False)
    if missing:
        log(f"  WARNING: {len(missing)} missing keys (first 3: {missing[:3]})")
    if unexpected:
        log(f"  WARNING: {len(unexpected)} unexpected keys (first 3: {unexpected[:3]})")
    backbone = backbone.to(DEVICE)
    needs_resample = backbone.needs_resampling
    hidden_dim = backbone.hidden_dim

    log(f"Backbone loaded: hidden_dim={hidden_dim}, "
        f"params={backbone.get_num_params(trainable_only=False)/1e6:.1f}M")

    # ── Step 1: Frozen baseline ──
    if not args.skip_frozen_baseline:
        log("\n" + "=" * 70)
        log("  FROZEN BASELINE (for comparison)")
        log("=" * 70)

        t0 = time.time()
        X_train, Y_train = extract_embeddings_for_split(
            backbone, os.path.join(LP_EVAL_DIR, "train"),
            batch_size=64, num_workers=args.num_workers,
            needs_resample=needs_resample,
        )
        X_val, Y_val = extract_embeddings_for_split(
            backbone, os.path.join(LP_EVAL_DIR, "val"),
            batch_size=64, num_workers=args.num_workers,
            needs_resample=needs_resample,
        )
        log(f"  Extracted embeddings: train={X_train.shape}, val={X_val.shape}")

        predict_fn = train_frozen_mlp(X_train, Y_train, X_val, Y_val)

        # Evaluate on test folds
        frozen_errors = []
        for fold in range(1, 6):
            fold_dir = os.path.join(LP_EVAL_DIR, f"test_fold{fold}")
            if not os.path.isdir(fold_dir):
                continue
            X_test, Y_test = extract_embeddings_for_split(
                backbone, fold_dir, batch_size=64,
                num_workers=args.num_workers, needs_resample=needs_resample,
            )
            preds = predict_fn(X_test)
            errs = np.sqrt(((preds - Y_test) ** 2).sum(axis=1))
            r2 = r2_score(Y_test, preds, multioutput="uniform_average")
            frozen_errors.append(errs.mean())
            log(f"  test_fold{fold}: R²={r2:.4f} err={errs.mean():.0f}µm")

        frozen_mean = np.mean(frozen_errors) if frozen_errors else 0
        log(f"  FROZEN BASELINE MEAN: err={frozen_mean:.0f}µm "
            f"({time.time()-t0:.0f}s)")
        del X_train, Y_train, X_val, Y_val  # free memory

    # ── Step 2: End-to-end fine-tuning ──
    log("\n" + "=" * 70)
    log("  END-TO-END FINE-TUNING")
    log("=" * 70)

    # Build model
    head = XYZHead(input_dim=hidden_dim)
    model = XYZFineTuneModel(backbone, head).to(DEVICE)

    # Optimizer with discriminative LR
    param_groups = []

    # CNN feature extractor (lowest LR or frozen)
    cnn_params = []
    for name, p in model.backbone.named_parameters():
        if "model.wav2vec2.feature_extractor" in name or \
           "model.wav2vec2.feature_projection" in name:
            if args.lr_cnn > 0:
                p.requires_grad = True
                cnn_params.append(p)
            else:
                p.requires_grad = False

    if cnn_params:
        param_groups.append({"params": cnn_params, "lr": args.lr_cnn})
        log(f"  CNN params: {sum(p.numel() for p in cnn_params)/1e6:.1f}M, lr={args.lr_cnn}")
    else:
        log(f"  CNN: frozen (lr=0)")

    # Transformer encoder
    encoder_params = []
    for name, p in model.backbone.named_parameters():
        if "model.wav2vec2.encoder" in name:
            p.requires_grad = True
            encoder_params.append(p)
    param_groups.append({"params": encoder_params, "lr": args.lr_backbone})
    log(f"  Encoder params: {sum(p.numel() for p in encoder_params)/1e6:.1f}M, lr={args.lr_backbone}")

    # XYZ head (highest LR)
    head_params = list(model.head.parameters())
    param_groups.append({"params": head_params, "lr": args.lr_head})
    log(f"  Head params: {sum(p.numel() for p in head_params)/1e3:.1f}K, lr={args.lr_head}")

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"  Total trainable: {total_trainable/1e6:.1f}M")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    criterion = nn.MSELoss() if args.loss == "mse" else nn.SmoothL1Loss()
    log(f"  Loss: {args.loss}")

    # Create dataloaders
    train_dl, _ = make_dataloader(
        os.path.join(LP_EVAL_DIR, "train"),
        args.batch_size, args.num_workers, shuffle=True,
    )
    val_dl, _ = make_dataloader(
        os.path.join(LP_EVAL_DIR, "val"),
        args.batch_size, args.num_workers, shuffle=False,
    )

    # Compute normalization stats from first pass through train
    log("  Computing coord normalization stats...")
    all_coords = []
    for batch in train_dl:
        all_coords.append(batch[2].numpy())
    all_coords = np.concatenate(all_coords, 0)
    y_mean = all_coords.mean(axis=0).astype(np.float32)
    y_std = all_coords.std(axis=0).astype(np.float32)
    log(f"  y_mean={y_mean}, y_std={y_std}")
    del all_coords

    # LR scheduler: warmup + cosine
    steps_per_epoch = len(train_dl)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    warmup_sched = LinearLR(
        optimizer, start_factor=0.01, total_iters=warmup_steps
    )
    cosine_sched = CosineAnnealingLR(
        optimizer, T_max=total_steps - warmup_steps, eta_min=1e-7
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_steps],
    )

    # Training loop
    best_val_err = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(args.epochs):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_dl, optimizer, scheduler, criterion,
            y_mean, y_std, needs_resample,
        )

        val_result = evaluate(model, val_dl, y_mean, y_std, needs_resample)
        elapsed = time.time() - t0

        cur_lr = optimizer.param_groups[-1]["lr"]  # head LR
        log(f"  Epoch {epoch+1:3d}/{args.epochs}: "
            f"train_loss={train_loss:.4f}  "
            f"val_R²={val_result['r2']:.4f}  "
            f"val_err={val_result['mean_err']:.0f}µm  "
            f"val_med={val_result['median_err']:.0f}µm  "
            f"lr={cur_lr:.2e}  "
            f"time={elapsed:.0f}s")

        if val_result["mean_err"] < best_val_err:
            best_val_err = val_result["mean_err"]
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            log(f"    *** New best: {best_val_err:.0f}µm (epoch {best_epoch})")
        else:
            no_improve += 1

        if no_improve >= args.patience:
            log(f"  Early stopping at epoch {epoch+1} (patience={args.patience})")
            break

    # Load best model
    model.load_state_dict(best_state)
    model.to(DEVICE)

    # ── Step 3: Test evaluation ──
    log(f"\n  Best model from epoch {best_epoch} (val_err={best_val_err:.0f}µm)")
    log("  Evaluating on test folds...")

    test_results = []
    for fold in range(1, 6):
        fold_dir = os.path.join(LP_EVAL_DIR, f"test_fold{fold}")
        if not os.path.isdir(fold_dir):
            continue
        test_dl, _ = make_dataloader(
            fold_dir, args.batch_size, args.num_workers, shuffle=False
        )
        result = evaluate(model, test_dl, y_mean, y_std, needs_resample)
        test_results.append(result)
        log(f"  test_fold{fold}: R²={result['r2']:.4f}  "
            f"ρ={result['mean_rho']:.4f}  "
            f"err={result['mean_err']:.0f}µm (med={result['median_err']:.0f})")

    if test_results:
        mean_r2 = np.mean([r["r2"] for r in test_results])
        mean_rho = np.mean([r["mean_rho"] for r in test_results])
        mean_err = np.mean([r["mean_err"] for r in test_results])
        mean_p95 = np.mean([r["p95_err"] for r in test_results])
        log(f"\n  TEST MEAN: R²={mean_r2:.4f}  ρ={mean_rho:.4f}  "
            f"err={mean_err:.0f}µm  p95={mean_p95:.0f}µm")

        # Compare with frozen baseline
        if not args.skip_frozen_baseline:
            improvement = frozen_mean - mean_err
            pct = (improvement / frozen_mean) * 100 if frozen_mean > 0 else 0
            log(f"\n  IMPROVEMENT over frozen baseline: "
                f"{frozen_mean:.0f}µm → {mean_err:.0f}µm "
                f"({improvement:+.0f}µm, {pct:+.1f}%)")

    # Save results
    summary = {
        "backbone": args.backbone,
        "config": args.config,
        "checkpoint": args.checkpoint,
        "best_epoch": best_epoch,
        "best_val_err": float(best_val_err),
        "lr_head": args.lr_head,
        "lr_backbone": args.lr_backbone,
        "lr_cnn": args.lr_cnn,
        "loss": args.loss,
        "batch_size": args.batch_size,
        "epochs_trained": epoch + 1,
        "test_mean_r2": float(mean_r2) if test_results else None,
        "test_mean_rho": float(mean_rho) if test_results else None,
        "test_mean_err": float(mean_err) if test_results else None,
        "test_mean_p95": float(mean_p95) if test_results else None,
        "frozen_baseline_err": float(frozen_mean) if not args.skip_frozen_baseline else None,
    }
    out_path = os.path.join(args.output_dir, "finetune_xyz_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    log(f"\n  Results saved to {out_path}")

    # Save model
    model_path = os.path.join(args.output_dir, "best_xyz_model.pt")
    torch.save(best_state, model_path)
    log(f"  Model saved to {model_path}")


if __name__ == "__main__":
    main()
