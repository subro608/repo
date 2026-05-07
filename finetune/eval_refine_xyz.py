#!/usr/bin/env python3
"""
Refinement MLP: takes SSL embedding (768-dim) + ft_gauss prediction (µ,σ → 6-dim)
and predicts refined 3D coordinates with Gaussian NLL loss.

Key idea: instead of going through a lossy voxel grid, directly condition on
the ft_gauss output. A deep residual MLP can learn to correct the initial
prediction using information from the embedding that the linear Gaussian
head couldn't exploit.

Usage:
    python3 eval_refine_xyz.py \
        --model-dir w2v2_240k_probe_dist_v2_matched \
        --predictions /path/to/gaussian_predictions.npz
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import spearmanr

RESULTS_BASE = Path(os.path.expandvars("${RESULTS_DIR}/Neurips_2026"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LOG_VAR_MIN = -10.0
LOG_VAR_MAX = 10.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════
# Deep Residual Refinement MLP
# ═══════════════════════════════════════════════════════════════════

class ResBlock(nn.Module):
    """Pre-activation residual block."""

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class RefinementMLP(nn.Module):
    """Deep residual MLP that refines ft_gauss predictions using SSL embeddings.

    Input: concat(embedding[768], µ_pred[3], σ_pred[3]) = 774-dim
    Output: refined (µ[3], log_σ²[3])

    The model learns a residual correction to the initial prediction,
    initialized near identity (predict µ_pred with σ_pred).
    """

    def __init__(self, emb_dim=768, pred_dim=6, hidden_dim=512, n_blocks=6,
                 dropout=0.15):
        super().__init__()
        input_dim = emb_dim + pred_dim  # 774

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.blocks = nn.Sequential(
            *[ResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)]
        )

        self.mu_head = nn.Linear(hidden_dim, 3)
        self.logvar_head = nn.Linear(hidden_dim, 3)

        # Initialize mu_head to output near-zero (residual starts as identity)
        nn.init.zeros_(self.mu_head.weight)
        nn.init.zeros_(self.mu_head.bias)

    def forward(self, emb, mu_pred, sigma_pred):
        """
        Args:
            emb: (B, 768) SSL embedding
            mu_pred: (B, 3) ft_gauss predicted µ (normalized)
            sigma_pred: (B, 3) ft_gauss predicted σ (normalized)
        Returns:
            mu_refined: (B, 3) refined mean
            log_var: (B, 3) refined log-variance
        """
        x = torch.cat([emb, mu_pred, sigma_pred], dim=-1)
        h = self.input_proj(x)
        h = self.blocks(h)

        # Residual prediction: refined µ = initial µ + learned correction
        mu_correction = self.mu_head(h)
        mu_refined = mu_pred + mu_correction

        log_var = self.logvar_head(h)
        log_var = log_var.clamp(LOG_VAR_MIN, LOG_VAR_MAX)

        return mu_refined, log_var


# ═══════════════════════════════════════════════════════════════════
# Loss
# ═══════════════════════════════════════════════════════════════════

def gaussian_nll_loss(mu, log_var, target):
    """Gaussian NLL: 0.5 * mean[ sum_d( log_var_d + (y - µ)² / exp(log_var_d) ) ]"""
    return 0.5 * (log_var + (target - mu) ** 2 / torch.exp(log_var)).sum(dim=-1).mean()


# ═══════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════

def load_embeddings(model_dir):
    """Load train/val/test embeddings and coordinates."""
    emb_dir = RESULTS_BASE / model_dir / "eval_valloss" / "embeddings"

    train = np.load(emb_dir / "train_emb.npz", allow_pickle=True)
    val = np.load(emb_dir / "val_emb.npz", allow_pickle=True)

    test_z, test_y = [], []
    for fold in range(1, 6):
        f = emb_dir / f"test_test_fold{fold}_emb.npz"
        if f.exists():
            d = np.load(f, allow_pickle=True)
            test_z.append(d["embeddings"])
            test_y.append(d["coords"])

    return {
        "train_z": train["embeddings"], "train_y": train["coords"],
        "val_z": val["embeddings"], "val_y": val["coords"],
        "test_z": np.concatenate(test_z), "test_y": np.concatenate(test_y),
    }


# ═══════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════

def train_refiner(model, train_z, train_mu, train_sigma, train_y,
                  val_z, val_mu, val_sigma, val_y, y_std,
                  epochs=100, batch_size=256, lr=1e-3, patience=15):
    """Train the refinement MLP with early stopping on val error (µm)."""
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(
        torch.tensor(train_z, dtype=torch.float32),
        torch.tensor(train_mu, dtype=torch.float32),
        torch.tensor(train_sigma, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32),
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                        num_workers=4, pin_memory=True)

    val_z_t = torch.tensor(val_z, dtype=torch.float32).to(DEVICE)
    val_mu_t = torch.tensor(val_mu, dtype=torch.float32).to(DEVICE)
    val_sigma_t = torch.tensor(val_sigma, dtype=torch.float32).to(DEVICE)
    val_y_t = torch.tensor(val_y, dtype=torch.float32).to(DEVICE)
    # For converting val error to µm
    y_std_t = torch.tensor(y_std, dtype=torch.float32).to(DEVICE)

    best_val_err = float('inf')
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        for z_b, mu_b, sig_b, y_b in loader:
            z_b = z_b.to(DEVICE, non_blocking=True)
            mu_b = mu_b.to(DEVICE, non_blocking=True)
            sig_b = sig_b.to(DEVICE, non_blocking=True)
            y_b = y_b.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            mu_ref, log_var = model(z_b, mu_b, sig_b)
            loss = gaussian_nll_loss(mu_ref, log_var, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        scheduler.step()

        # Validation — compute error in µm (denormalize before L2)
        model.eval()
        with torch.no_grad():
            mu_ref_v, _ = model(val_z_t, val_mu_t, val_sigma_t)
            # Denormalize: pred_um = pred_norm * y_std
            diff_um = (mu_ref_v - val_y_t) * y_std_t  # (B, 3) in µm
            val_err = torch.sqrt((diff_um ** 2).sum(dim=-1)).mean().item()

        avg_loss = total_loss / n_batches
        if (epoch + 1) % 10 == 0 or epoch == 0:
            log(f"  Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}  "
                f"val_err={val_err:.1f}µm  lr={scheduler.get_last_lr()[0]:.2e}")

        if val_err < best_val_err:
            best_val_err = val_err
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                log(f"  Early stopping at epoch {epoch+1} (patience={patience})")
                break

    model.load_state_dict(best_state)
    log(f"  Best val_err: {best_val_err:.1f}µm")
    return model, best_val_err


# ═══════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model, test_z, test_mu, test_sigma, test_y_raw,
             y_mean, y_std):
    """Evaluate on test set, report errors in µm."""
    model.eval()
    model = model.to(DEVICE)

    all_mu = []
    all_sigma = []
    batch_size = 2048
    for i in range(0, len(test_z), batch_size):
        z_b = torch.tensor(test_z[i:i+batch_size], dtype=torch.float32).to(DEVICE)
        mu_b = torch.tensor(test_mu[i:i+batch_size], dtype=torch.float32).to(DEVICE)
        sig_b = torch.tensor(test_sigma[i:i+batch_size], dtype=torch.float32).to(DEVICE)
        mu_ref, log_var = model(z_b, mu_b, sig_b)
        all_mu.append(mu_ref.cpu().numpy())
        all_sigma.append(torch.exp(0.5 * log_var).cpu().numpy())

    pred_norm = np.concatenate(all_mu)
    pred_sigma_norm = np.concatenate(all_sigma)

    # Denormalize
    pred_um = pred_norm * y_std + y_mean
    pred_sigma_um = pred_sigma_norm * y_std

    errors = np.sqrt(((pred_um - test_y_raw) ** 2).sum(axis=1))
    mean_err = errors.mean()
    median_err = np.median(errors)
    p95_err = np.percentile(errors, 95)

    r2_per_axis = []
    rho_per_axis = []
    axis_names = ["AP", "DV", "ML"]
    for dim in range(3):
        ss_res = ((pred_um[:, dim] - test_y_raw[:, dim]) ** 2).sum()
        ss_tot = ((test_y_raw[:, dim] - test_y_raw[:, dim].mean()) ** 2).sum()
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        r2_per_axis.append(float(r2))

        r, _ = spearmanr(pred_um[:, dim], test_y_raw[:, dim])
        rho_per_axis.append(float(r))

    # Calibration
    within_1sigma = (np.abs(pred_um - test_y_raw) < pred_sigma_um).all(axis=1).mean()
    within_2sigma = (np.abs(pred_um - test_y_raw) < 2 * pred_sigma_um).all(axis=1).mean()

    return {
        "mean_error_um": float(mean_err),
        "median_error_um": float(median_err),
        "p95_error_um": float(p95_err),
        "r2_mean": float(np.mean(r2_per_axis)),
        "r2_per_axis": r2_per_axis,
        "rho_mean": float(np.mean(rho_per_axis)),
        "rho_per_axis": rho_per_axis,
        "mean_sigma_um": [float(x) for x in pred_sigma_um.mean(axis=0)],
        "calibration_1sigma": float(within_1sigma),
        "calibration_2sigma": float(within_2sigma),
    }


def main():
    parser = argparse.ArgumentParser(description="Refinement MLP: embedding + ft_gauss → refined XYZ")
    parser.add_argument("--model-dir", type=str, default="w2v2_240k_probe_dist_v2_matched")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to gaussian_predictions.npz")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--n-blocks", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--dropout", type=float, default=0.15)
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else \
        RESULTS_BASE / args.model_dir / "eval_refine_xyz"
    os.makedirs(output_dir, exist_ok=True)

    # ── Load embeddings ──
    log(f"Loading embeddings from {args.model_dir}...")
    data = load_embeddings(args.model_dir)
    log(f"  Train: {data['train_z'].shape}, Val: {data['val_z'].shape}, "
        f"Test: {data['test_z'].shape}")

    # ── Load ft_gauss predictions (test only) ──
    log(f"Loading ft_gauss predictions...")
    pred_data = np.load(args.predictions, allow_pickle=True)
    test_pred_coords = pred_data["preds"]   # µm
    test_pred_stds = pred_data["stds"]      # µm
    test_pred_true = pred_data["true"]      # µm

    # Verify alignment
    coord_diff = np.abs(test_pred_true - data["test_y"]).max()
    assert coord_diff < 1.0, f"Fold mismatch: max diff = {coord_diff:.1f}µm"
    log(f"  Fold alignment OK (diff={coord_diff:.4f}µm)")

    # ── Normalize all coordinates to z-score space ──
    # Use train stats for normalization (same as ft_gauss)
    y_mean = data["train_y"].mean(axis=0).astype(np.float32)
    y_std = data["train_y"].std(axis=0).astype(np.float32)
    log(f"  y_mean={y_mean}, y_std={y_std}")

    train_y_norm = ((data["train_y"] - y_mean) / y_std).astype(np.float32)
    val_y_norm = ((data["val_y"] - y_mean) / y_std).astype(np.float32)
    test_y_norm = ((data["test_y"] - y_mean) / y_std).astype(np.float32)

    # Normalize predictions to same space
    test_mu_norm = ((test_pred_coords - y_mean) / y_std).astype(np.float32)
    test_sigma_norm = (test_pred_stds / y_std).astype(np.float32)

    # For train/val: we don't have ft_gauss predictions, so we need to
    # create synthetic "predictions" for training the refiner.
    # Strategy: add noise to true coords to simulate ft_gauss-quality predictions.
    # The noise level should match ft_gauss test error (~695µm).
    rng = np.random.RandomState(42)

    # Train: noisy predictions
    # ft_gauss has ~695µm mean 3D L2 error. For 3D Gaussian noise,
    # E[||x||] ≈ σ * sqrt(3) * Γ(2)/Γ(1.5) ≈ σ * 1.60
    # So per-axis σ ≈ 695 / 1.60 ≈ 435µm
    noise_std_um = 435.0  # per-axis, gives ~695µm mean L2 error
    noise_std_norm = noise_std_um / y_std
    # Generate per-sample noise with varying magnitude, and set sigma to
    # reflect the actual noise added (so the model learns sigma is informative)
    sigma_percentiles = np.percentile(test_sigma_norm, [10, 90], axis=0)

    # Train: sample per-sample sigma, then add noise proportional to it
    train_sigma_norm = rng.uniform(
        sigma_percentiles[0], sigma_percentiles[1],
        size=train_y_norm.shape).astype(np.float32)
    train_noise = rng.randn(*train_y_norm.shape).astype(np.float32) * train_sigma_norm
    train_mu_norm = train_y_norm + train_noise

    # Val: same approach
    val_sigma_norm = rng.uniform(
        sigma_percentiles[0], sigma_percentiles[1],
        size=val_y_norm.shape).astype(np.float32)
    val_noise = rng.randn(*val_y_norm.shape).astype(np.float32) * val_sigma_norm
    val_mu_norm = val_y_norm + val_noise

    log(f"  Train µ noise: {noise_std_um:.0f}µm per axis")
    log(f"  Test µ range: [{test_mu_norm.min():.2f}, {test_mu_norm.max():.2f}]")

    # ── Build and train model ──
    model = RefinementMLP(
        emb_dim=data["train_z"].shape[1],
        pred_dim=6,
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters())
    log(f"\nRefinement MLP: {n_params:,} params "
        f"(hidden={args.hidden_dim}, blocks={args.n_blocks})")

    log(f"Training (epochs={args.epochs}, lr={args.lr}, batch={args.batch_size})...")
    model, best_val_err = train_refiner(
        model,
        data["train_z"], train_mu_norm, train_sigma_norm, train_y_norm,
        data["val_z"], val_mu_norm, val_sigma_norm, val_y_norm,
        y_std=y_std,
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, patience=args.patience,
    )

    # ── Evaluate on test ──
    log(f"\nEvaluating on test set...")
    results = evaluate(model, data["test_z"], test_mu_norm, test_sigma_norm,
                       data["test_y"], y_mean, y_std)

    # ft_gauss baseline for comparison
    ft_err = np.sqrt(((test_pred_coords - data["test_y"]) ** 2).sum(axis=1)).mean()

    log(f"\n{'='*60}")
    log(f"  RESULTS")
    log(f"{'='*60}")
    log(f"  Mean error:   {results['mean_error_um']:.1f} µm")
    log(f"  Median error: {results['median_error_um']:.1f} µm")
    log(f"  P95 error:    {results['p95_error_um']:.1f} µm")
    log(f"  R² (mean):    {results['r2_mean']:.4f}")
    log(f"  R² (per axis): AP={results['r2_per_axis'][0]:.4f}  "
        f"DV={results['r2_per_axis'][1]:.4f}  ML={results['r2_per_axis'][2]:.4f}")
    log(f"  ρ (mean):     {results['rho_mean']:.4f}")
    log(f"  σ (mean/axis): AP={results['mean_sigma_um'][0]:.0f}µm  "
        f"DV={results['mean_sigma_um'][1]:.0f}µm  ML={results['mean_sigma_um'][2]:.0f}µm")
    log(f"  Calibration:  {results['calibration_1sigma']:.1%} within 1σ  "
        f"{results['calibration_2sigma']:.1%} within 2σ")
    log(f"\n  ft_gauss baseline: {ft_err:.1f} µm")
    delta = results['mean_error_um'] - ft_err
    log(f"  Refiner vs ft_gauss: {'+' if delta > 0 else ''}{delta:.1f} µm")

    results["ft_gauss_baseline_um"] = float(ft_err)
    results["n_params"] = n_params
    results["config"] = {
        "hidden_dim": args.hidden_dim,
        "n_blocks": args.n_blocks,
        "dropout": args.dropout,
        "lr": args.lr,
        "epochs_trained": args.epochs,
        "best_val_err": float(best_val_err),
    }

    # Save
    results_path = output_dir / "refine_xyz_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log(f"\n  Results saved: {results_path}")

    model_path = output_dir / "refine_xyz_model.pt"
    torch.save(model.state_dict(), model_path)
    log(f"  Model saved:  {model_path}")


if __name__ == "__main__":
    main()
