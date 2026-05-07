#!/usr/bin/env python3
"""XYZ coordinate prediction eval — predict 3D brain coordinates from SSL embeddings.

Separate from region classification (eval_whisper_region.py). Same 4 eval modes:
  1. linear:        Frozen encoder → Linear(D, 3)
  2. mlp:           Frozen encoder → LayerNorm → MLP → Linear(3)
  3. finetune:      Unfreeze last N encoder layers + MLP head
  4. full_finetune: Unfreeze ALL encoder layers + MLP head

Metrics: Euclidean error (µm), R² per axis, per-region error.

Usage:
    python eval_whisper_xyz.py \
        --compact_data_path /path/to/atlas_data/scale_25k \
        --ssl_checkpoint /path/to/checkpoint.pt \
        --backbone whisper_distill \
        --mode linear mlp finetune full_finetune \
        --output_dir /scratch/$USER/results/xyz_eval
"""

import argparse
import json
import os
import sys
import time
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
REPO_ROOT_DIR = PROJECT_ROOT.parent
sys.path.insert(0, str(REPO_ROOT_DIR))

from backbones.whisper_backbone import WhisperBackbone
from backbones.whisper_distill_backbone import WhisperDistillBackbone
from backbones.whisper_distpred_backbone import WhisperDistPredBackbone
from backbones.wav2vec2_backbone import Wav2Vec2Backbone
from utils.preprocessing import preprocess_batch

try:
    import wandb
except ImportError:
    wandb = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _wandb_log(d, **kwargs):
    if wandb is not None and wandb.run is not None:
        wandb.log(d, **kwargs)


def _wandb_image(path, key):
    if wandb is not None and wandb.run is not None and os.path.exists(path):
        wandb.log({key: wandb.Image(path)})


# ===================== Heads ===================== #

class LinearXYZHead(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 3)

    def forward(self, x):
        return self.linear(x)


class MLPXYZHead(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        return self.net(x)


class FineTuneXYZModel(nn.Module):
    def __init__(self, backbone, hidden_dim, head=None, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.head = head if head is not None else MLPXYZHead(hidden_dim, dropout=dropout)

    def forward(self, input_values):
        emb = self.backbone.encode(input_values)
        return self.head(emb)


# ===================== Backbone loading ===================== #

def build_backbone(backbone_type, config, device, ssl_checkpoint):
    if backbone_type == "whisper_distill":
        bb = WhisperDistillBackbone(config).to(device)
    elif backbone_type == "whisper_distpred":
        bb = WhisperDistPredBackbone(config).to(device)
    elif backbone_type == "wav2vec2":
        bb = Wav2Vec2Backbone(config).to(device)
    else:
        bb = WhisperBackbone(config).to(device)

    if ssl_checkpoint and backbone_type in ("whisper_distill", "whisper_distpred", "wav2vec2"):
        ckpt = torch.load(ssl_checkpoint, map_location=device, weights_only=False)
        state_dict = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
        bb.load_state_dict(state_dict, strict=False)
        log(f"Loaded SSL checkpoint: {ssl_checkpoint}")

    return bb


# ===================== Embedding extraction ===================== #

def extract_embeddings(backbone, dataloader, device):
    """Extract frozen embeddings + labels + coords."""
    backbone.eval()
    all_emb, all_labels, all_coords = [], [], []

    for batch in dataloader:
        waveforms, labels = batch[0], batch[1]
        coords = batch[2] if len(batch) > 2 else None

        waveforms = waveforms.float().to(device, non_blocking=True)
        waveforms = preprocess_batch(waveforms, backbone.needs_resampling)

        with torch.no_grad(), torch.amp.autocast("cuda"):
            emb = backbone.encode(waveforms)
        emb = emb.float()

        # Filter label == -1
        if not torch.is_tensor(labels):
            labels = torch.tensor(labels)
        valid = labels >= 0

        if not valid.all():
            valid_gpu = valid.to(emb.device)
            emb = emb[valid_gpu]
            labels = labels[valid]
            if coords is not None:
                coords = coords[valid] if torch.is_tensor(coords) else torch.tensor(coords)[valid]

        all_emb.append(emb.cpu())
        all_labels.append(labels)
        if coords is not None:
            all_coords.append(coords if torch.is_tensor(coords) else torch.tensor(coords))

    coords_out = torch.cat(all_coords, 0) if all_coords else None
    return torch.cat(all_emb, 0), torch.cat(all_labels, 0), coords_out


# ===================== Metrics ===================== #

def compute_xyz_metrics(pred, true, region_labels=None, region_names=None):
    """Compute XYZ prediction metrics.

    Args:
        pred: (N, 3) predicted coordinates in original scale (µm)
        true: (N, 3) true coordinates in original scale (µm)
        region_labels: (N,) int region label per sample (optional)
        region_names: dict mapping label_id → name (optional)

    Returns:
        dict with all metrics
    """
    errors = torch.norm(pred - true, dim=1)  # Euclidean distance per sample
    errors_np = errors.numpy()
    pred_np = pred.numpy()
    true_np = true.numpy()

    metrics = {
        "mean_error_um": float(errors_np.mean()),
        "median_error_um": float(np.median(errors_np)),
        "std_error_um": float(errors_np.std()),
        "p90_error_um": float(np.percentile(errors_np, 90)),
        "p95_error_um": float(np.percentile(errors_np, 95)),
        "r2_x": float(r2_score(true_np[:, 0], pred_np[:, 0])),
        "r2_y": float(r2_score(true_np[:, 1], pred_np[:, 1])),
        "r2_z": float(r2_score(true_np[:, 2], pred_np[:, 2])),
        "r2_mean": float(np.mean([
            r2_score(true_np[:, 0], pred_np[:, 0]),
            r2_score(true_np[:, 1], pred_np[:, 1]),
            r2_score(true_np[:, 2], pred_np[:, 2]),
        ])),
    }

    # Per-axis MAE
    for i, axis in enumerate(["x", "y", "z"]):
        metrics[f"mae_{axis}_um"] = float(np.abs(pred_np[:, i] - true_np[:, i]).mean())

    # Per-region error
    if region_labels is not None:
        region_labels_np = region_labels.numpy() if torch.is_tensor(region_labels) else region_labels
        per_region = {}
        for rid in np.unique(region_labels_np):
            mask = region_labels_np == rid
            name = region_names.get(int(rid), str(rid)) if region_names else str(rid)
            per_region[name] = {
                "mean_error_um": float(errors_np[mask].mean()),
                "median_error_um": float(np.median(errors_np[mask])),
                "count": int(mask.sum()),
            }
        metrics["per_region"] = per_region

    return metrics


# ===================== Plots ===================== #

def plot_scatter_per_axis(pred, true, output_dir, mode_name, split):
    """Predicted vs true scatter for each axis."""
    pred_np = pred.numpy()
    true_np = true.numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, axis in enumerate(["X (AP)", "Y (DV)", "Z (ML)"]):
        ax = axes[i]
        ax.scatter(true_np[:, i], pred_np[:, i], alpha=0.05, s=2, rasterized=True)
        lims = [min(true_np[:, i].min(), pred_np[:, i].min()),
                max(true_np[:, i].max(), pred_np[:, i].max())]
        ax.plot(lims, lims, 'r--', lw=1, label='y=x')
        r2 = r2_score(true_np[:, i], pred_np[:, i])
        ax.set_title(f"{axis}  R²={r2:.3f}")
        ax.set_xlabel("True (µm)")
        ax.set_ylabel("Predicted (µm)")
        ax.legend(fontsize=8)
    plt.suptitle(f"{mode_name} — {split}", fontsize=12)
    plt.tight_layout()
    path = os.path.join(output_dir, f"scatter_{mode_name}_{split}.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    _wandb_image(path, f"scatter_{mode_name}_{split}")


def plot_error_histogram(errors, output_dir, mode_name, split):
    """Histogram of Euclidean errors."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(errors, bins=100, edgecolor='black', linewidth=0.3, alpha=0.7)
    mean_e = errors.mean()
    median_e = np.median(errors)
    ax.axvline(mean_e, color='red', linestyle='--', label=f'Mean={mean_e:.0f}µm')
    ax.axvline(median_e, color='blue', linestyle='--', label=f'Median={median_e:.0f}µm')
    ax.set_xlabel("Euclidean error (µm)")
    ax.set_ylabel("Count")
    ax.set_title(f"{mode_name} — {split} error distribution")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, f"error_hist_{mode_name}_{split}.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    _wandb_image(path, f"error_hist_{mode_name}_{split}")


def plot_per_region_error(metrics, output_dir, mode_name, split):
    """Horizontal bar chart of per-region mean error."""
    per_region = metrics.get("per_region", {})
    if not per_region:
        return
    names = sorted(per_region.keys(), key=lambda k: per_region[k]["mean_error_um"])
    errors = [per_region[n]["mean_error_um"] for n in names]

    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.18)))
    ax.barh(range(len(names)), errors, color='steelblue', edgecolor='black', linewidth=0.3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("Mean Euclidean error (µm)")
    ax.set_title(f"{mode_name} — {split} per-region error")
    plt.tight_layout()
    path = os.path.join(output_dir, f"region_error_{mode_name}_{split}.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    _wandb_image(path, f"region_error_{mode_name}_{split}")


# ===================== Probe training ===================== #

def train_xyz_probe(train_emb, train_coords, val_emb, val_coords,
                    head, device, epochs=80, lr=1e-3, mode_name="linear"):
    """Train XYZ probe on frozen embeddings. Returns best head state."""
    # Z-score normalize targets
    coord_mean = train_coords.mean(dim=0)
    coord_std = train_coords.std(dim=0).clamp(min=1e-6)

    train_targets = (train_coords - coord_mean) / coord_std
    val_targets = (val_coords - coord_mean) / coord_std

    head = head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(train_emb.to(device), train_targets.to(device))
    train_loader = DataLoader(train_ds, batch_size=1024, shuffle=True)
    val_emb_d = val_emb.to(device)
    val_targets_d = val_targets.to(device)

    best_val_loss = float('inf')
    best_state = None

    for epoch in range(epochs):
        head.train()
        epoch_loss = 0.0
        for emb_batch, target_batch in train_loader:
            optimizer.zero_grad()
            pred = head(emb_batch)
            loss = F.mse_loss(pred, target_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        # Validate
        head.eval()
        with torch.no_grad():
            val_pred = head(val_emb_d)
            val_loss = F.mse_loss(val_pred, val_targets_d).item()

        # Denormalize for Euclidean error
        val_pred_orig = val_pred.cpu() * coord_std + coord_mean
        val_error = torch.norm(val_pred_orig - val_coords, dim=1).mean().item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in head.state_dict().items()}

        if (epoch + 1) % 10 == 0 or epoch == 0:
            log(f"  [{mode_name}] ep {epoch+1}/{epochs}: train_mse={epoch_loss/len(train_loader):.4f} "
                f"val_mse={val_loss:.4f} val_error={val_error:.0f}µm (best_mse={best_val_loss:.4f})")

        _wandb_log({
            f"xyz/{mode_name}/train_mse": epoch_loss / len(train_loader),
            f"xyz/{mode_name}/val_mse": val_loss,
            f"xyz/{mode_name}/val_error_um": val_error,
        })

    head.load_state_dict(best_state)
    return head, coord_mean, coord_std


# ===================== Fine-tune training ===================== #

def finetune_xyz(backbone, train_loader, val_loader, device, hidden_dim,
                 coord_mean, coord_std, unfreeze_layers=4, epochs=30,
                 lr_head=1e-3, lr_backbone=1e-5, mode_name="finetune"):
    """End-to-end XYZ fine-tuning."""
    encoder_layers = backbone.encoder.layers
    n_layers = len(encoder_layers)

    if unfreeze_layers >= n_layers:
        for p in backbone.parameters():
            p.requires_grad_(True)
    else:
        for p in backbone.parameters():
            p.requires_grad_(False)
        if unfreeze_layers > 0:
            for layer in list(encoder_layers)[-unfreeze_layers:]:
                for p in layer.parameters():
                    p.requires_grad_(True)

    unfrozen = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    total = sum(p.numel() for p in backbone.parameters())
    desc = "ALL" if unfreeze_layers >= n_layers else f"last {unfreeze_layers}"
    log(f"  Unfroze {desc}/{n_layers} layers: {unfrozen:,}/{total:,} trainable ({100*unfrozen/total:.1f}%)")

    if hasattr(backbone, 'encoder') and hasattr(backbone.encoder, 'gradient_checkpointing_enable'):
        backbone.encoder.gradient_checkpointing_enable()

    model = FineTuneXYZModel(backbone, hidden_dim).to(device)

    backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    coord_mean_d = coord_mean.to(device)
    coord_std_d = coord_std.to(device)

    best_val_loss = float('inf')
    best_state = None

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            waveforms = batch[0].float().to(device, non_blocking=True)
            coords = batch[2].float().to(device, non_blocking=True)
            targets = (coords - coord_mean_d) / coord_std_d

            waveforms = preprocess_batch(waveforms, backbone.needs_resampling)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                pred = model(waveforms)
                loss = F.mse_loss(pred, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        # Validate
        model.eval()
        val_loss = 0.0
        val_preds, val_true = [], []
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                waveforms = batch[0].float().to(device, non_blocking=True)
                coords = batch[2].float().to(device, non_blocking=True)
                targets = (coords - coord_mean_d) / coord_std_d

                waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                with torch.amp.autocast("cuda"):
                    pred = model(waveforms)
                    loss = F.mse_loss(pred, targets)
                val_loss += loss.item()
                n_val += 1

                pred_orig = pred.float().cpu() * coord_std + coord_mean
                val_preds.append(pred_orig)
                val_true.append(batch[2])

        avg_val_loss = val_loss / max(n_val, 1)
        val_preds_cat = torch.cat(val_preds, 0)
        val_true_cat = torch.cat(val_true, 0)
        val_error = torch.norm(val_preds_cat - val_true_cat, dim=1).mean().item()

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0 or epoch == 0:
            log(f"  [{mode_name}] ep {epoch+1}/{epochs}: train_mse={epoch_loss/n_batches:.4f} "
                f"val_mse={avg_val_loss:.4f} val_error={val_error:.0f}µm (best_mse={best_val_loss:.4f})")

        _wandb_log({
            f"xyz/{mode_name}/train_mse": epoch_loss / n_batches,
            f"xyz/{mode_name}/val_mse": avg_val_loss,
            f"xyz/{mode_name}/val_error_um": val_error,
        })

    model.load_state_dict(best_state)
    return model


# ===================== Evaluate on a split ===================== #

def eval_split_probe(head, emb, coords, coord_mean, coord_std, device):
    """Evaluate probe head on a split, return predictions in original scale."""
    head.eval()
    with torch.no_grad():
        pred_norm = head(emb.to(device))
    pred = pred_norm.cpu() * coord_std + coord_mean
    return pred


def eval_split_finetune(model, dataloader, coord_mean, coord_std, device, backbone):
    """Evaluate finetune model on a split, return predictions + true coords."""
    model.eval()
    all_preds, all_true, all_labels = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            waveforms = batch[0].float().to(device, non_blocking=True)
            waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
            with torch.amp.autocast("cuda"):
                pred = model(waveforms)
            pred = pred.float().cpu() * coord_std + coord_mean
            all_preds.append(pred)
            all_true.append(batch[2])
            all_labels.append(batch[1])
    return torch.cat(all_preds, 0), torch.cat(all_true, 0), torch.cat(all_labels, 0)


# ===================== Main ===================== #

def main():
    parser = argparse.ArgumentParser(description="XYZ coordinate prediction eval")
    parser.add_argument("--compact_data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_id", type=str, default="openai/whisper-base")
    parser.add_argument("--backbone", type=str, default="whisper_distill",
                        choices=["whisper", "whisper_distill", "whisper_distpred", "wav2vec2"])
    parser.add_argument("--ssl_checkpoint", type=str, default=None)
    parser.add_argument("--mode", type=str, nargs="+", default=["all"],
                        choices=["linear", "mlp", "finetune", "full_finetune", "all"])
    parser.add_argument("--probe_epochs", type=int, default=80)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--finetune_epochs", type=int, default=30)
    parser.add_argument("--finetune_lr_head", type=float, default=1e-3)
    parser.add_argument("--finetune_lr_backbone", type=float, default=1e-5)
    parser.add_argument("--unfreeze_layers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--finetune_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--atlas_depth", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- Resolve modes ---- #
    if "all" in args.mode:
        run_modes = ["linear", "mlp", "finetune", "full_finetune"]
    else:
        run_modes = args.mode

    # ---- Resume support ---- #
    progress_path = os.path.join(args.output_dir, "xyz_eval_progress.pt")
    all_results = {}
    completed_modes = set()
    if os.path.exists(progress_path):
        progress = torch.load(progress_path, map_location="cpu", weights_only=False)
        all_results = progress.get("all_results", {})
        completed_modes = set(progress.get("completed_modes", []))
        log(f"Resuming — completed modes: {completed_modes}")

    def save_progress():
        torch.save({
            "all_results": all_results,
            "completed_modes": list(completed_modes),
        }, progress_path)
        log(f"Progress saved ({len(completed_modes)} modes done)")

    def mode_done(mode_name):
        completed_modes.add(mode_name)
        save_progress()

    # ---- W&B ---- #
    if wandb is not None:
        ckpt_name = Path(args.ssl_checkpoint).parent.parent.name if args.ssl_checkpoint else "pretrained"
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", os.path.expandvars("${WANDB_PROJECT}")),
            entity=os.environ.get("WANDB_ENTITY", None),
            name=f"xyz_{ckpt_name}_{'_'.join(run_modes)}_{args.backbone}",
            config=vars(args),
            tags=["xyz_eval"],
        )

    # ---- Load dataset ---- #
    from data.lazyloader_dataset import CompactDataset

    ds_kwargs = dict(
        include_labels=True,
        gpu_resample=True,
        atlas_depth=args.atlas_depth,
    )
    train_ds = CompactDataset(os.path.join(args.compact_data_path, "train"), **ds_kwargs)
    val_ds = CompactDataset(os.path.join(args.compact_data_path, "val"), **ds_kwargs)
    test_ds = CompactDataset(os.path.join(args.compact_data_path, "test"), **ds_kwargs)
    log(f"Dataset: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # ---- Load region names from metadata ---- #
    import pickle
    region_names = {}
    meta_path = os.path.join(args.compact_data_path, "metadata.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)
        if args.atlas_depth is not None:
            label_maps = metadata.get("effective_label_maps_by_depth", {})
            if args.atlas_depth in label_maps:
                region_names = {v: k for k, v in label_maps[args.atlas_depth].items()}
                log(f"Loaded {len(region_names)} region names at depth {args.atlas_depth}")

    # ---- Build backbone ---- #
    backbone_config = {"pretrained_model": args.model_id, "rand_init": False}
    backbone = build_backbone(args.backbone, backbone_config, device, args.ssl_checkpoint)
    backbone.eval()
    hidden_dim = backbone._hidden_dim
    log(f"Backbone: {args.backbone}, hidden_dim={hidden_dim}")

    # ---- Extract embeddings (for linear + mlp modes) ---- #
    frozen_modes = {"linear", "mlp"}
    need_embeddings = bool(frozen_modes.intersection(set(run_modes)) - completed_modes)

    emb_cache_path = os.path.join(args.output_dir, "xyz_embeddings_cache.pt")
    if need_embeddings and os.path.exists(emb_cache_path):
        log("Loading cached embeddings...")
        cache = torch.load(emb_cache_path, map_location="cpu", weights_only=False)
        train_emb, train_labels, train_coords = cache["train_emb"], cache["train_labels"], cache["train_coords"]
        val_emb, val_labels, val_coords = cache["val_emb"], cache["val_labels"], cache["val_coords"]
        test_emb, test_labels, test_coords = cache["test_emb"], cache["test_labels"], cache["test_coords"]
    elif need_embeddings:
        log("Extracting embeddings...")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)

        train_emb, train_labels, train_coords = extract_embeddings(backbone, train_loader, device)
        val_emb, val_labels, val_coords = extract_embeddings(backbone, val_loader, device)
        test_emb, test_labels, test_coords = extract_embeddings(backbone, test_loader, device)

        torch.save({
            "train_emb": train_emb, "train_labels": train_labels, "train_coords": train_coords,
            "val_emb": val_emb, "val_labels": val_labels, "val_coords": val_coords,
            "test_emb": test_emb, "test_labels": test_labels, "test_coords": test_coords,
        }, emb_cache_path)
        log(f"Cached embeddings to {emb_cache_path}")
        log(f"  train={train_emb.shape}, val={val_emb.shape}, test={test_emb.shape}")
    else:
        train_emb = val_emb = test_emb = None
        train_labels = val_labels = test_labels = None
        train_coords = val_coords = test_coords = None

    # ---- Linear probe ---- #
    if "linear" in run_modes and "linear" not in completed_modes:
        log("=" * 40 + " LINEAR XYZ PROBE " + "=" * 40)
        head = LinearXYZHead(hidden_dim)
        head, coord_mean, coord_std = train_xyz_probe(
            train_emb, train_coords, val_emb, val_coords,
            head, device, epochs=args.probe_epochs, lr=args.probe_lr, mode_name="linear")

        result = {}
        for split_name, emb, coords, labels in [
            ("train", train_emb, train_coords, train_labels),
            ("val", val_emb, val_coords, val_labels),
            ("test", test_emb, test_coords, test_labels),
        ]:
            pred = eval_split_probe(head, emb, coords, coord_mean, coord_std, device)
            m = compute_xyz_metrics(pred, coords, labels, region_names)
            result[f"{split_name}_metrics"] = m
            result[f"{split_name}_pred"] = pred.numpy()
            result[f"{split_name}_true"] = coords.numpy()
            log(f"  {split_name}: mean_error={m['mean_error_um']:.0f}µm  median={m['median_error_um']:.0f}µm  "
                f"R²=({m['r2_x']:.3f}, {m['r2_y']:.3f}, {m['r2_z']:.3f})")

        # Plots
        for split_name, emb, coords in [("val", val_emb, val_coords), ("test", test_emb, test_coords)]:
            pred = eval_split_probe(head, emb, coords, coord_mean, coord_std, device)
            plot_scatter_per_axis(pred, coords, args.output_dir, "linear", split_name)
            plot_error_histogram(torch.norm(pred - coords, dim=1).numpy(), args.output_dir, "linear", split_name)
            plot_per_region_error(result[f"{split_name}_metrics"], args.output_dir, "linear", split_name)

        torch.save({"state_dict": head.state_dict(), "coord_mean": coord_mean, "coord_std": coord_std},
                   os.path.join(args.output_dir, "best_linear_xyz_head.pt"))
        all_results["linear"] = result
        mode_done("linear")
        log(f"Linear: test_mean_error={result['test_metrics']['mean_error_um']:.0f}µm  "
            f"R²_mean={result['test_metrics']['r2_mean']:.3f}")

    elif "linear" in completed_modes:
        log("Skipping linear probe (already completed)")

    # ---- MLP probe ---- #
    if "mlp" in run_modes and "mlp" not in completed_modes:
        log("=" * 40 + " MLP XYZ PROBE " + "=" * 40)
        head = MLPXYZHead(hidden_dim)
        head, coord_mean, coord_std = train_xyz_probe(
            train_emb, train_coords, val_emb, val_coords,
            head, device, epochs=args.probe_epochs, lr=args.probe_lr, mode_name="mlp")

        result = {}
        for split_name, emb, coords, labels in [
            ("train", train_emb, train_coords, train_labels),
            ("val", val_emb, val_coords, val_labels),
            ("test", test_emb, test_coords, test_labels),
        ]:
            pred = eval_split_probe(head, emb, coords, coord_mean, coord_std, device)
            m = compute_xyz_metrics(pred, coords, labels, region_names)
            result[f"{split_name}_metrics"] = m
            result[f"{split_name}_pred"] = pred.numpy()
            result[f"{split_name}_true"] = coords.numpy()
            log(f"  {split_name}: mean_error={m['mean_error_um']:.0f}µm  median={m['median_error_um']:.0f}µm  "
                f"R²=({m['r2_x']:.3f}, {m['r2_y']:.3f}, {m['r2_z']:.3f})")

        for split_name, emb, coords in [("val", val_emb, val_coords), ("test", test_emb, test_coords)]:
            pred = eval_split_probe(head, emb, coords, coord_mean, coord_std, device)
            plot_scatter_per_axis(pred, coords, args.output_dir, "mlp", split_name)
            plot_error_histogram(torch.norm(pred - coords, dim=1).numpy(), args.output_dir, "mlp", split_name)
            plot_per_region_error(result[f"{split_name}_metrics"], args.output_dir, "mlp", split_name)

        torch.save({"state_dict": head.state_dict(), "coord_mean": coord_mean, "coord_std": coord_std},
                   os.path.join(args.output_dir, "best_mlp_xyz_head.pt"))
        all_results["mlp"] = result
        mode_done("mlp")
        log(f"MLP: test_mean_error={result['test_metrics']['mean_error_um']:.0f}µm  "
            f"R²_mean={result['test_metrics']['r2_mean']:.3f}")

    elif "mlp" in completed_modes:
        log("Skipping MLP probe (already completed)")

    # ---- Finetune ---- #
    if "finetune" in run_modes and "finetune" not in completed_modes:
        log("=" * 40 + " FINETUNE XYZ " + "=" * 40)
        torch.cuda.empty_cache()

        # Compute coord normalization from training data
        ft_train_loader = DataLoader(train_ds, batch_size=args.finetune_batch_size, shuffle=True,
                                     num_workers=args.num_workers, pin_memory=True)
        ft_val_loader = DataLoader(val_ds, batch_size=args.finetune_batch_size, shuffle=False,
                                   num_workers=args.num_workers, pin_memory=True)
        ft_test_loader = DataLoader(test_ds, batch_size=args.finetune_batch_size, shuffle=False,
                                    num_workers=args.num_workers, pin_memory=True)

        # Need coord stats from cached embeddings or compute
        if train_coords is not None:
            coord_mean = train_coords.mean(dim=0)
            coord_std = train_coords.std(dim=0).clamp(min=1e-6)
        else:
            # Quick pass to compute stats
            all_c = []
            for batch in ft_train_loader:
                all_c.append(batch[2])
            all_c = torch.cat(all_c, 0)
            coord_mean = all_c.mean(dim=0)
            coord_std = all_c.std(dim=0).clamp(min=1e-6)

        # Reload backbone fresh for finetune
        backbone_ft = build_backbone(args.backbone, backbone_config, device, args.ssl_checkpoint)

        model = finetune_xyz(backbone_ft, ft_train_loader, ft_val_loader, device, hidden_dim,
                             coord_mean, coord_std, unfreeze_layers=args.unfreeze_layers,
                             epochs=args.finetune_epochs, lr_head=args.finetune_lr_head,
                             lr_backbone=args.finetune_lr_backbone, mode_name="finetune")

        result = {}
        for split_name, loader in [("train", ft_train_loader), ("val", ft_val_loader), ("test", ft_test_loader)]:
            pred, true, labels = eval_split_finetune(model, loader, coord_mean, coord_std, device, backbone_ft)
            m = compute_xyz_metrics(pred, true, labels, region_names)
            result[f"{split_name}_metrics"] = m
            result[f"{split_name}_pred"] = pred.numpy()
            result[f"{split_name}_true"] = true.numpy()
            log(f"  {split_name}: mean_error={m['mean_error_um']:.0f}µm  median={m['median_error_um']:.0f}µm  "
                f"R²=({m['r2_x']:.3f}, {m['r2_y']:.3f}, {m['r2_z']:.3f})")

        for split_name, loader in [("val", ft_val_loader), ("test", ft_test_loader)]:
            pred, true, labels = eval_split_finetune(model, loader, coord_mean, coord_std, device, backbone_ft)
            plot_scatter_per_axis(pred, true, args.output_dir, "finetune", split_name)
            plot_error_histogram(torch.norm(pred - true, dim=1).numpy(), args.output_dir, "finetune", split_name)
            plot_per_region_error(result[f"{split_name}_metrics"], args.output_dir, "finetune", split_name)

        torch.save({"state_dict": model.state_dict(), "coord_mean": coord_mean, "coord_std": coord_std},
                   os.path.join(args.output_dir, "best_finetune_xyz.pt"))
        all_results["finetune"] = result
        mode_done("finetune")
        log(f"Finetune: test_mean_error={result['test_metrics']['mean_error_um']:.0f}µm  "
            f"R²_mean={result['test_metrics']['r2_mean']:.3f}")

        del model, backbone_ft
        torch.cuda.empty_cache()

    elif "finetune" in completed_modes:
        log("Skipping finetune (already completed)")

    # ---- Full finetune ---- #
    if "full_finetune" in run_modes and "full_finetune" not in completed_modes:
        log("=" * 40 + " FULL FINETUNE XYZ " + "=" * 40)
        torch.cuda.empty_cache()

        ft_train_loader = DataLoader(train_ds, batch_size=args.finetune_batch_size, shuffle=True,
                                     num_workers=args.num_workers, pin_memory=True)
        ft_val_loader = DataLoader(val_ds, batch_size=args.finetune_batch_size, shuffle=False,
                                   num_workers=args.num_workers, pin_memory=True)
        ft_test_loader = DataLoader(test_ds, batch_size=args.finetune_batch_size, shuffle=False,
                                    num_workers=args.num_workers, pin_memory=True)

        if train_coords is not None:
            coord_mean = train_coords.mean(dim=0)
            coord_std = train_coords.std(dim=0).clamp(min=1e-6)
        else:
            all_c = []
            for batch in ft_train_loader:
                all_c.append(batch[2])
            all_c = torch.cat(all_c, 0)
            coord_mean = all_c.mean(dim=0)
            coord_std = all_c.std(dim=0).clamp(min=1e-6)

        backbone_ff = build_backbone(args.backbone, backbone_config, device, args.ssl_checkpoint)
        n_layers = len(backbone_ff.encoder.layers)

        model = finetune_xyz(backbone_ff, ft_train_loader, ft_val_loader, device, hidden_dim,
                             coord_mean, coord_std, unfreeze_layers=n_layers,
                             epochs=args.finetune_epochs, lr_head=args.finetune_lr_head,
                             lr_backbone=args.finetune_lr_backbone, mode_name="full_finetune")

        result = {}
        for split_name, loader in [("train", ft_train_loader), ("val", ft_val_loader), ("test", ft_test_loader)]:
            pred, true, labels = eval_split_finetune(model, loader, coord_mean, coord_std, device, backbone_ff)
            m = compute_xyz_metrics(pred, true, labels, region_names)
            result[f"{split_name}_metrics"] = m
            result[f"{split_name}_pred"] = pred.numpy()
            result[f"{split_name}_true"] = true.numpy()
            log(f"  {split_name}: mean_error={m['mean_error_um']:.0f}µm  median={m['median_error_um']:.0f}µm  "
                f"R²=({m['r2_x']:.3f}, {m['r2_y']:.3f}, {m['r2_z']:.3f})")

        for split_name, loader in [("val", ft_val_loader), ("test", ft_test_loader)]:
            pred, true, labels = eval_split_finetune(model, loader, coord_mean, coord_std, device, backbone_ff)
            plot_scatter_per_axis(pred, true, args.output_dir, "full_finetune", split_name)
            plot_error_histogram(torch.norm(pred - true, dim=1).numpy(), args.output_dir, "full_finetune", split_name)
            plot_per_region_error(result[f"{split_name}_metrics"], args.output_dir, "full_finetune", split_name)

        torch.save({"state_dict": model.state_dict(), "coord_mean": coord_mean, "coord_std": coord_std},
                   os.path.join(args.output_dir, "best_full_finetune_xyz.pt"))
        all_results["full_finetune"] = result
        mode_done("full_finetune")
        log(f"Full finetune: test_mean_error={result['test_metrics']['mean_error_um']:.0f}µm  "
            f"R²_mean={result['test_metrics']['r2_mean']:.3f}")

        del model, backbone_ff
        torch.cuda.empty_cache()

    elif "full_finetune" in completed_modes:
        log("Skipping full finetune (already completed)")

    # ---- Save final results ---- #
    log("=" * 40 + " SUMMARY " + "=" * 40)

    summary = {"metadata": vars(args), "results": {}}
    for mode_name, res in all_results.items():
        test_m = res.get("test_metrics", {})
        val_m = res.get("val_metrics", res.get("val_metrics", {}))
        summary["results"][mode_name] = {
            "test": test_m,
            "val": res.get("val_metrics", {}),
        }
        log(f"  {mode_name:16s}: test_error={test_m.get('mean_error_um', 0):.0f}µm  "
            f"R²_mean={test_m.get('r2_mean', 0):.3f}  "
            f"median={test_m.get('median_error_um', 0):.0f}µm")

        # Save predictions
        for split in ["train", "val", "test"]:
            pred_key = f"{split}_pred"
            true_key = f"{split}_true"
            if pred_key in res:
                np.savez(os.path.join(args.output_dir, f"xyz_predictions_{mode_name}_{split}.npz"),
                         pred=res[pred_key], true=res[true_key])

    # Write JSON (without numpy arrays)
    json_summary = {"metadata": vars(args), "results": {}}
    for mode_name, res in all_results.items():
        json_summary["results"][mode_name] = {}
        for split in ["train", "val", "test"]:
            m = res.get(f"{split}_metrics", {})
            # Remove per_region from JSON (too large), save separately
            m_clean = {k: v for k, v in m.items() if k != "per_region"}
            json_summary["results"][mode_name][split] = m_clean

        # Save per-region as separate JSON
        for split in ["val", "test"]:
            m = res.get(f"{split}_metrics", {})
            if "per_region" in m:
                per_region_path = os.path.join(args.output_dir, f"xyz_per_region_{mode_name}_{split}.json")
                with open(per_region_path, "w") as f:
                    json.dump(m["per_region"], f, indent=2)

    with open(os.path.join(args.output_dir, "xyz_results.json"), "w") as f:
        json.dump(json_summary, f, indent=2)
    log(f"Results saved to {args.output_dir}")

    if wandb is not None and wandb.run is not None:
        wandb.finish()

    log("Done.")


if __name__ == "__main__":
    main()
