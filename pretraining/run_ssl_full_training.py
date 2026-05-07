#!/usr/bin/env python3
"""
Standalone SSL training script for wav2vec2 on Allen Brain LFP data.

Uses the best hyperparameters from Ray Tune HP search v2 (job 1936820, 500 trials).
Best stable trial bae49661 achieved val_loss=375.5 with living gradients.

Trains for 200 epochs with:
  - W&B logging (loss curves, region metrics, PCA visualizations)
  - Best-val-loss checkpointing (model.save_pretrained + optimizer state)
  - PCA visualization every 25 epochs + final epoch
  - LR warmup (linear) + optional cosine LR decay

Usage:
  # Without cosine decay
  python run_ssl_full_training.py --compact-data /path/to/compact_balanced_session_level

  # With cosine decay
  python run_ssl_full_training.py --compact-data /path/to/compact_balanced_session_level --cosine-decay
"""

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# WandB (safe import)
try:
    import wandb
except Exception:
    wandb = None

# Plotly (safe import for PCA)
try:
    import plotly.graph_objects as go
except Exception:
    go = None

# Project imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from blind_localization.data.lazyloader_dataset import CompactDataset  # noqa: E402

from wav2vec_incremental_multi_gpu import (  # noqa: E402
    build_wav2vec2_config,
    ssl_train_epoch,
    ssl_validate_epoch_with_region_stats,
    REGION_ID_TO_NAME,
    unwrap_model,
)

# Also import extract_embeddings_and_plot_pca from Ray Tune script
from wav2vec_incremental_multi_gpu_raytunessl import (  # noqa: E402
    extract_embeddings_and_plot_pca,
)

from transformers import Wav2Vec2ForPreTraining  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_now_ts()}] {msg}", flush=True)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_dataloader(
    dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    prefetch_factor: int,
) -> DataLoader:
    """Create a DataLoader (no DDP, no balanced sampling)."""
    kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        # Cap worker threads
        def _worker_init_fn(worker_id: int) -> None:
            import os as _os
            import torch as _torch
            _os.environ["OMP_NUM_THREADS"] = "1"
            _os.environ["MKL_NUM_THREADS"] = "1"
            _os.environ["OPENBLAS_NUM_THREADS"] = "1"
            _os.environ["NUMEXPR_NUM_THREADS"] = "1"
            _os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
            _os.environ["TORCH_NUM_THREADS"] = "1"
            _torch.set_num_threads(1)

        kwargs["prefetch_factor"] = int(prefetch_factor)
        kwargs["worker_init_fn"] = _worker_init_fn

    return DataLoader(dataset, **kwargs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Full SSL training with best HP config")

    # Data
    p.add_argument("--compact-data", type=str, required=True,
                    help="Path to compact balanced data dir (with train/ and val/ subdirs)")

    # Training
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.000467)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--amp", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weight-decay", type=float, default=0.061838)

    # HP overrides (best stable trial bae49661 from HP search v2, job 1936820)
    p.add_argument("--mask-time-prob", type=float, default=0.4099)
    p.add_argument("--mask-time-length", type=int, default=56)
    p.add_argument("--num-negatives", type=int, default=100)
    p.add_argument("--hidden-dropout", type=float, default=0.2266)
    p.add_argument("--attention-dropout", type=float, default=0.2495)
    p.add_argument("--final-dropout", type=float, default=0.1926)

    # LR schedule
    p.add_argument("--warmup-steps", type=int, default=203,
                    help="Number of optimizer steps for linear LR warmup (~1 epoch)")
    p.add_argument("--warmup-start-factor", type=float, default=0.008755,
                    help="Warmup starts at lr * this factor")
    p.add_argument("--cosine-decay", action="store_true", default=False,
                    help="Use cosine annealing LR decay after warmup")
    p.add_argument("--cosine-eta-min", type=float, default=1e-6,
                    help="Minimum LR for cosine decay")

    # Checkpointing
    p.add_argument("--checkpoint-dir", type=str, default=None,
                    help="Dir to save best model (default: auto-generated)")
    p.add_argument("--save-every", type=int, default=25,
                    help="Save periodic checkpoint every N epochs (0 to disable)")

    # PCA visualization
    p.add_argument("--pca-every", type=int, default=25,
                    help="Generate PCA visualization every N epochs")

    # W&B
    p.add_argument("--wandb-run-name", type=str, default="ssl_full_200ep")
    p.add_argument("--wandb-project", type=str, default="lfp2vec_training")
    p.add_argument("--wandb-entity", type=str, default="${WANDB_ENTITY}")

    # DataLoader
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--prefetch-factor", type=int, default=20)

    # Model init
    p.add_argument("--rand-init", action="store_true", default=False,
                    help="Use random init instead of pretrained (default: pretrained)")

    # Grad clipping (0 = disabled, matching HP search v2)
    p.add_argument("--grad-clip-norm", type=float, default=0.0)

    # Resume from checkpoint
    p.add_argument("--resume-from", type=str, default=None,
                    help="Path to checkpoint dir to resume from (loads best_model/ + best_checkpoint.pt)")

    args = p.parse_args()

    # Auto-generate checkpoint dir if not provided
    if args.checkpoint_dir is None:
        user = os.environ.get("USER", "unknown")
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        date_str = datetime.now().strftime("%Y-%m-%d")
        args.checkpoint_dir = f"/scratch/{user}/checkpoints/ssl_full_{date_str}_{job_id}"

    return args


# ---------------------------------------------------------------------------
# PCA helper
# ---------------------------------------------------------------------------

def run_pca_and_log(
    model: nn.Module,
    train_loader_with_regions: DataLoader,
    val_loader_with_regions: DataLoader,
    device: torch.device,
    epoch: int,
    checkpoint_dir: str,
) -> None:
    """Run PCA on train and val embeddings, log to W&B."""
    pca_dir = os.path.join(checkpoint_dir, "pca_plots")
    os.makedirs(pca_dir, exist_ok=True)

    for split_name, loader in [("train", train_loader_with_regions), ("val", val_loader_with_regions)]:
        save_path = os.path.join(pca_dir, f"pca_3d_{split_name}_epoch{epoch:03d}.png")
        _log(f"Generating PCA for {split_name} at epoch {epoch}...")

        try:
            result = extract_embeddings_and_plot_pca(
                model=model,
                dataloader_with_labels=loader,
                device=device,
                save_path=save_path,
                max_samples=13000,
                region_id_to_name=REGION_ID_TO_NAME,
            )

            if result and wandb is not None and wandb.run is not None:
                # Log static PNG
                wandb.log({
                    f"pca/{split_name}": wandb.Image(save_path),
                }, commit=False)

                # Log interactive Plotly
                plotly_fig = result.get("plotly_fig")
                if plotly_fig is not None and go is not None:
                    wandb.log({
                        f"pca_3d/{split_name}": wandb.Plotly(plotly_fig),
                    }, commit=False)

                _log(f"PCA {split_name}: variance_explained={result.get('pca_total_variance_explained', 0):.3f}, "
                     f"n_samples={result.get('n_samples', 0)}")
        except Exception as e:
            _log(f"[WARN] PCA for {split_name} failed: {e}")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    _log("=" * 60)
    _log("SSL Full Training — Best HP Config")
    _log("=" * 60)

    # Seed
    _seed_all(args.seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Device: {device}")
    if torch.cuda.is_available():
        _log(f"GPU: {torch.cuda.get_device_name(0)}")
        free_b, total_b = torch.cuda.mem_get_info(device)
        _log(f"GPU Memory: {free_b / 1e9:.1f}GB free / {total_b / 1e9:.1f}GB total")

    # Create checkpoint dir
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    _log(f"Checkpoint dir: {args.checkpoint_dir}")

    # -----------------------------------------------------------------------
    # Datasets
    # -----------------------------------------------------------------------
    compact_kwargs = dict(
        include_labels=False,
        dataset=None,
        verbose=True,
        already_resampled=False,
        gpu_resample=True,
        input_sr=1250,
        model_sr=16000,
        super_regions=True,
    )

    train_dir = os.path.join(args.compact_data, "train")
    val_dir = os.path.join(args.compact_data, "val")

    _log(f"Loading train dataset from {train_dir}...")
    train_dataset = CompactDataset(compact_dir=train_dir, **compact_kwargs)
    _log(f"Train dataset: {len(train_dataset)} samples")

    _log(f"Loading val dataset from {val_dir}...")
    val_dataset = CompactDataset(compact_dir=val_dir, **compact_kwargs)
    _log(f"Val dataset: {len(val_dataset)} samples")

    # Datasets with region IDs (for region-level loss tracking + PCA)
    _log("Creating datasets with region IDs...")
    train_dataset_with_regions = CompactDataset(
        compact_dir=train_dir,
        **{**compact_kwargs, "return_region_id": True},
    )
    val_dataset_with_regions = CompactDataset(
        compact_dir=val_dir,
        **{**compact_kwargs, "return_region_id": True},
    )
    _log(f"Region datasets: train={len(train_dataset_with_regions)}, val={len(val_dataset_with_regions)}")

    # -----------------------------------------------------------------------
    # DataLoaders
    # -----------------------------------------------------------------------
    train_loader = _make_dataloader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
    )
    val_loader_with_regions = _make_dataloader(
        val_dataset_with_regions, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
    )
    train_loader_with_regions = _make_dataloader(
        train_dataset_with_regions, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
    )

    _log(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader_with_regions)}")

    # -----------------------------------------------------------------------
    # Model
    # -----------------------------------------------------------------------
    start_epoch = 1
    resumed_best_val_loss = float("inf")
    resumed_best_epoch = -1

    config = build_wav2vec2_config(args)

    if args.resume_from:
        # Resume from previous checkpoint
        # Support both top-level checkpoint dir and epoch-specific dirs:
        #   --resume-from /path/to/ssl_full_cosine_.../          → uses best_model/ + best_checkpoint.pt
        #   --resume-from /path/to/ssl_full_cosine_.../epoch_175 → uses model files + checkpoint.pt
        resume_dir = args.resume_from
        epoch_ckpt_path = os.path.join(resume_dir, "checkpoint.pt")
        best_ckpt_path = os.path.join(resume_dir, "best_checkpoint.pt")

        if os.path.exists(epoch_ckpt_path):
            # Resuming from a periodic epoch checkpoint (e.g., epoch_175/)
            resume_model_dir = resume_dir  # model.safetensors + config.json are here
            resume_ckpt_path = epoch_ckpt_path
            _log(f"Resuming from epoch checkpoint: {resume_dir}")
        else:
            # Resuming from top-level checkpoint dir (uses best_model/)
            resume_model_dir = os.path.join(resume_dir, "best_model")
            resume_ckpt_path = best_ckpt_path
            _log(f"Resuming from best checkpoint: {resume_dir}")

        _log(f"  Loading model from {resume_model_dir}")
        model = Wav2Vec2ForPreTraining.from_pretrained(resume_model_dir, config=config)

        # Load checkpoint metadata
        if os.path.exists(resume_ckpt_path):
            ckpt = torch.load(resume_ckpt_path, map_location="cpu")
            start_epoch = ckpt["epoch"] + 1
            resumed_best_val_loss = ckpt.get("val_loss", float("inf"))
            resumed_best_epoch = ckpt.get("epoch", -1)
            _log(f"  Resuming from epoch {ckpt['epoch']} (best val_loss={resumed_best_val_loss:.4f})")
        else:
            _log(f"  [WARN] No checkpoint.pt found, starting from epoch 1")
    elif args.rand_init:
        _log("Initializing model from scratch (random init)")
        model = Wav2Vec2ForPreTraining(config)
    else:
        _log("Loading pretrained facebook/wav2vec2-base weights")
        model = Wav2Vec2ForPreTraining.from_pretrained(
            "facebook/wav2vec2-base", config=config
        )
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _log(f"Model: {n_params:,} params ({n_trainable:,} trainable)")

    # -----------------------------------------------------------------------
    # Optimizer + LR scheduler
    # -----------------------------------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    if args.resume_from:
        # When resuming, load optimizer state and skip warmup (already done)
        if os.path.exists(resume_ckpt_path) and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            # Move optimizer states to device
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(device)
            _log(f"  Loaded optimizer state from checkpoint")

        # No warmup needed when resuming — use constant LR or cosine from here
        if args.cosine_decay:
            batches_per_epoch = len(train_loader)
            remaining_epochs = args.epochs - start_epoch + 1
            total_remaining_steps = remaining_epochs * batches_per_epoch
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_remaining_steps,
                eta_min=args.cosine_eta_min,
            )
            _log(f"LR schedule (resume): cosine decay over {remaining_epochs} remaining epochs "
                 f"to {args.cosine_eta_min:.1e}")
        else:
            # Constant LR — create a dummy scheduler that does nothing
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
            _log(f"LR schedule (resume): constant LR = {args.lr:.2e}")
    else:
        # Fresh training — normal warmup + optional cosine decay
        # LR warmup scheduler (linear warmup from warmup_start_factor*lr to lr)
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=args.warmup_start_factor,
            end_factor=1.0,
            total_iters=args.warmup_steps,
        )

        if args.cosine_decay:
            # Warmup then cosine decay
            batches_per_epoch = len(train_loader)
            total_steps = args.epochs * batches_per_epoch
            cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_steps - args.warmup_steps,
                eta_min=args.cosine_eta_min,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[args.warmup_steps],
            )
            _log(f"LR schedule: warmup {args.warmup_start_factor*args.lr:.2e} -> {args.lr:.2e} over {args.warmup_steps} steps"
                 f", then cosine decay to {args.cosine_eta_min:.1e}")
        else:
            # Warmup only, then constant LR
            scheduler = warmup_scheduler
            _log(f"LR schedule: warmup {args.warmup_start_factor*args.lr:.2e} -> {args.lr:.2e} over {args.warmup_steps} steps"
                 f", then constant")

    # -----------------------------------------------------------------------
    # W&B init
    # -----------------------------------------------------------------------
    if wandb is not None:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            group="ssl_full_training",
            config={
                "lr_ssl": args.lr,
                "mask_time_prob": args.mask_time_prob,
                "mask_time_length": args.mask_time_length,
                "num_negatives": args.num_negatives,
                "hidden_dropout": args.hidden_dropout,
                "attention_dropout": args.attention_dropout,
                "final_dropout": args.final_dropout,
                "weight_decay": args.weight_decay,
                "batch_size_ssl": args.batch_size,
                "ssl_epochs": args.epochs,
                "amp": args.amp,
                "seed": args.seed,
                "grad_clip_norm": args.grad_clip_norm,
                "rand_init": args.rand_init,
                "warmup_steps": args.warmup_steps,
                "warmup_start_factor": args.warmup_start_factor,
                "cosine_decay": args.cosine_decay,
                "cosine_eta_min": args.cosine_eta_min if args.cosine_decay else None,
                "hp_source_trial": "bae49661 (job 1936820)",
                "resume_from": args.resume_from,
                "start_epoch": start_epoch,
                "n_params": n_params,
                "n_trainable": n_trainable,
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
            },
            reinit=True,
        )
        _log(f"W&B run: {wandb.run.name} ({wandb.run.url})")
    else:
        _log("[WARN] wandb not available, skipping W&B logging")

    # -----------------------------------------------------------------------
    # Training config summary
    # -----------------------------------------------------------------------
    _log("-" * 60)
    _log(f"HP source:         trial bae49661 (job 1936820)")
    _log(f"Epochs:            {args.epochs}")
    _log(f"Batch size:        {args.batch_size}")
    _log(f"Learning rate:     {args.lr}")
    _log(f"Weight decay:      {args.weight_decay}")
    _log(f"AMP:               {args.amp}")
    _log(f"Grad clip norm:    {args.grad_clip_norm} ({'disabled' if args.grad_clip_norm == 0 else 'enabled'})")
    _log(f"Init:              {'random' if args.rand_init else 'pretrained (facebook/wav2vec2-base)'}")
    _log(f"Warmup:            {args.warmup_start_factor*args.lr:.2e} -> {args.lr:.2e} over {args.warmup_steps} steps")
    _log(f"Cosine decay:      {args.cosine_decay}" + (f" (eta_min={args.cosine_eta_min})" if args.cosine_decay else ""))
    _log(f"mask_time_prob:    {args.mask_time_prob}")
    _log(f"mask_time_length:  {args.mask_time_length}")
    _log(f"num_negatives:     {args.num_negatives}")
    _log(f"hidden_dropout:    {args.hidden_dropout}")
    _log(f"attention_dropout: {args.attention_dropout}")
    _log(f"final_dropout:     {args.final_dropout}")
    _log(f"PCA every:         {args.pca_every} epochs")
    _log("-" * 60)

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------
    best_val_loss = resumed_best_val_loss
    best_epoch = resumed_best_epoch
    mask_factor = args.mask_time_prob * args.mask_time_length

    if start_epoch > 1:
        _log(f"Resuming training from epoch {start_epoch} to {args.epochs}")
        _log(f"  Previous best val_loss: {best_val_loss:.4f} at epoch {best_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        _log(f"===== Epoch {epoch}/{args.epochs} =====")

        # --- Train ---
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, grad_norm = ssl_train_epoch(
            model_any=model,
            data_loader=train_loader,
            optimizer=optimizer,
            device=device,
            world_size=1,
            use_amp=args.amp,
            scaler=scaler,
            perf_log_every=50,
            grad_clip_norm=args.grad_clip_norm,
            fail_on_nonfinite=False,
            scheduler=scheduler,
        )
        _log(f"  Train loss: {train_loss:.4f}, grad_norm: {grad_norm:.4f}, lr: {current_lr:.2e}")

        # --- Validate with region stats ---
        val_loss, region_stats = ssl_validate_epoch_with_region_stats(
            model_any=model,
            data_loader=val_loader_with_regions,
            device=device,
            world_size=1,
            use_amp=args.amp,
            perf_log_every=50,
            fail_on_nonfinite=False,
        )
        loss_per_mask = val_loss / mask_factor if mask_factor > 0 else val_loss
        _log(f"  Val loss: {val_loss:.4f}, loss_per_mask: {loss_per_mask:.4f}")

        epoch_time = time.time() - epoch_start
        _log(f"  Epoch time: {epoch_time:.1f}s")

        # --- W&B logging ---
        if wandb is not None and wandb.run is not None:
            log_dict: Dict[str, Any] = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "loss_per_mask": loss_per_mask,
                "grad_norm": grad_norm,
                "learning_rate": current_lr,
                "epoch": epoch,
                "epoch_time_sec": epoch_time,
            }

            # Region summary stats
            region_loss_cv = region_stats.get("region_loss_cv", float("nan"))
            max_min_ratio = region_stats.get("region_loss_max_min_ratio", float("nan"))
            log_dict["region_loss_cv"] = region_loss_cv
            log_dict["max_min_ratio"] = max_min_ratio

            # Per-region losses
            for rid in range(13):
                region_name = REGION_ID_TO_NAME.get(rid, f"region_{rid}")
                loss_key = f"loss_{region_name}"
                if loss_key in region_stats:
                    log_dict[f"region_loss/{region_name}"] = region_stats[loss_key]

            wandb.log(log_dict)

        # --- Checkpoint if val_loss improves ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            _log(f"  ** New best val_loss: {best_val_loss:.4f} at epoch {best_epoch} **")

            # Save model
            model_save_dir = os.path.join(args.checkpoint_dir, "best_model")
            model.save_pretrained(model_save_dir)
            _log(f"  Saved model to {model_save_dir}")

            # Save optimizer + metadata
            ckpt_path = os.path.join(args.checkpoint_dir, "best_checkpoint.pt")
            torch.save({
                "epoch": epoch,
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "loss_per_mask": loss_per_mask,
                "train_loss": train_loss,
                "config": {
                    "lr": args.lr,
                    "mask_time_prob": args.mask_time_prob,
                    "mask_time_length": args.mask_time_length,
                    "num_negatives": args.num_negatives,
                    "hidden_dropout": args.hidden_dropout,
                    "attention_dropout": args.attention_dropout,
                    "final_dropout": args.final_dropout,
                    "weight_decay": args.weight_decay,
                    "batch_size": args.batch_size,
                    "amp": args.amp,
                    "seed": args.seed,
                    "rand_init": args.rand_init,
                    "warmup_steps": args.warmup_steps,
                    "cosine_decay": args.cosine_decay,
                },
            }, ckpt_path)

            if wandb is not None and wandb.run is not None:
                wandb.run.summary["best_val_loss"] = best_val_loss
                wandb.run.summary["best_epoch"] = best_epoch
                wandb.run.summary["best_loss_per_mask"] = loss_per_mask

        # --- Periodic checkpoint ---
        is_save_epoch = (args.save_every > 0 and epoch % args.save_every == 0)
        if is_save_epoch or (epoch == args.epochs):
            periodic_dir = os.path.join(args.checkpoint_dir, f"epoch_{epoch:03d}")
            model.save_pretrained(periodic_dir)
            torch.save({
                "epoch": epoch,
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "loss_per_mask": loss_per_mask,
                "train_loss": train_loss,
            }, os.path.join(periodic_dir, "checkpoint.pt"))
            _log(f"  Periodic checkpoint saved: {periodic_dir}")

        # --- PCA visualization ---
        is_pca_epoch = (args.pca_every > 0 and epoch % args.pca_every == 0)
        is_final_epoch = (epoch == args.epochs)
        if is_pca_epoch or is_final_epoch:
            run_pca_and_log(
                model=model,
                train_loader_with_regions=train_loader_with_regions,
                val_loader_with_regions=val_loader_with_regions,
                device=device,
                epoch=epoch,
                checkpoint_dir=args.checkpoint_dir,
            )
            # Commit the PCA log entries
            if wandb is not None and wandb.run is not None:
                wandb.log({}, commit=True)

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    _log("=" * 60)
    _log("Training complete!")
    _log(f"  Best val_loss: {best_val_loss:.4f} at epoch {best_epoch}")
    _log(f"  Best loss_per_mask: {best_val_loss / mask_factor:.4f}" if mask_factor > 0 else "")
    _log(f"  Checkpoint dir: {args.checkpoint_dir}")
    _log("=" * 60)

    # Save training summary
    summary = {
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "best_loss_per_mask": best_val_loss / mask_factor if mask_factor > 0 else None,
        "total_epochs": args.epochs,
        "config": vars(args),
    }
    summary_path = os.path.join(args.checkpoint_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    _log(f"Saved training summary to {summary_path}")

    if wandb is not None and wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
