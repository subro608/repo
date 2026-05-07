#!/usr/bin/env python3
"""
Multi-GPU SSL training script for wav2vec2 on Allen Brain LFP data.

Same as run_ssl_full_training.py but with DDP (DistributedDataParallel) support
for training across multiple GPUs. Launched via torchrun.

Uses the best hyperparameters from Ray Tune HP search (job 1699556, 500 trials).
Best trial 7a7e2774 achieved loss_per_mask=17.09.

Usage:
  torchrun --standalone --nproc_per_node=4 run_ssl_full_training_multigpu.py \
    --compact-data /path/to/compact_balanced_session_level
"""

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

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

from wav2vec_incremental_multi_gpu_raytunessl import (  # noqa: E402
    extract_embeddings_and_plot_pca,
)

from transformers import Wav2Vec2ForPreTraining  # noqa: E402


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

def ddp_setup() -> Tuple[int, int, int]:
    """Initialize DDP. Returns (rank, world_size, local_rank)."""
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    return rank, world_size, local_rank


def ddp_cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def is_rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    """Log only on rank 0."""
    if is_rank0():
        print(f"[{_now_ts()}] {msg}", flush=True)


def _seed_all(seed: int, rank: int = 0) -> None:
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)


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


def _make_ddp_dataloader(
    dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    prefetch_factor: int,
    world_size: int,
    rank: int,
) -> Tuple[DataLoader, DistributedSampler]:
    """Create a DataLoader with DistributedSampler."""
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=shuffle,
    )
    kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=False,  # sampler handles shuffling
        num_workers=num_workers,
        pin_memory=True,
        sampler=sampler,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)
        kwargs["worker_init_fn"] = _worker_init_fn

    return DataLoader(dataset, **kwargs), sampler


def _make_dataloader_noddp(
    dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    prefetch_factor: int,
) -> DataLoader:
    """Create a non-DDP DataLoader (for PCA on rank 0 only)."""
    kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)
        kwargs["worker_init_fn"] = _worker_init_fn

    return DataLoader(dataset, **kwargs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-GPU full SSL training with best HP config")

    # Data
    p.add_argument("--compact-data", type=str, required=True,
                    help="Path to compact balanced data dir (with train/ and val/ subdirs)")

    # Training
    p.add_argument("--epochs", type=int, default=5000)
    p.add_argument("--lr", type=float, default=0.000403)
    p.add_argument("--batch-size", type=int, default=64,
                    help="Batch size PER GPU")
    p.add_argument("--amp", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)

    # HP overrides (best trial 7a7e2774 defaults)
    p.add_argument("--mask-time-prob", type=float, default=0.402)
    p.add_argument("--mask-time-length", type=int, default=51)
    p.add_argument("--num-negatives", type=int, default=100)
    p.add_argument("--hidden-dropout", type=float, default=0.249)
    p.add_argument("--attention-dropout", type=float, default=0.277)
    p.add_argument("--final-dropout", type=float, default=0.104)

    # Checkpointing
    p.add_argument("--checkpoint-dir", type=str, default=None,
                    help="Dir to save best model (default: auto-generated)")
    p.add_argument("--save-every", type=int, default=25,
                    help="Save periodic checkpoint every N epochs (0 to disable)")

    # PCA visualization
    p.add_argument("--pca-every", type=int, default=25,
                    help="Generate PCA visualization every N epochs")

    # W&B
    p.add_argument("--wandb-run-name", type=str, default="ssl_full_200ep_multigpu")
    p.add_argument("--wandb-project", type=str, default="lfp2vec_training")
    p.add_argument("--wandb-entity", type=str, default="${WANDB_ENTITY}")

    # DataLoader
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--prefetch-factor", type=int, default=20)

    # Model init
    p.add_argument("--rand-init", action="store_true", default=False,
                    help="Random init (default True for SSL)")

    # Grad clipping
    p.add_argument("--grad-clip-norm", type=float, default=1.0)

    # Weight decay
    p.add_argument("--weight-decay", type=float, default=0.01,
                    help="AdamW weight decay (default: 0.01)")

    args = p.parse_args()

    # Auto-generate checkpoint dir if not provided
    if args.checkpoint_dir is None:
        user = os.environ.get("USER", "unknown")
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        date_str = datetime.now().strftime("%Y-%m-%d")
        args.checkpoint_dir = f"/scratch/{user}/checkpoints/ssl_full_multigpu_{date_str}_{job_id}"

    return args


# ---------------------------------------------------------------------------
# PCA helper (rank 0 only)
# ---------------------------------------------------------------------------

def run_pca_and_log(
    model: nn.Module,
    train_loader_with_regions: DataLoader,
    val_loader_with_regions: DataLoader,
    device: torch.device,
    epoch: int,
    checkpoint_dir: str,
) -> None:
    """Run PCA on train and val embeddings, log to W&B. Rank 0 only."""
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
                wandb.log({
                    f"pca/{split_name}": wandb.Image(save_path),
                }, commit=False)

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

    # DDP setup
    rank, world_size, local_rank = ddp_setup()
    device = torch.device(f"cuda:{local_rank}")

    _log("=" * 60)
    _log("SSL Full Training — Multi-GPU (DDP)")
    _log("=" * 60)
    _log(f"World size: {world_size}, Rank: {rank}, Local rank: {local_rank}")

    # Seed (offset per rank for data diversity)
    _seed_all(args.seed, rank=rank)

    if is_rank0():
        if torch.cuda.is_available():
            _log(f"GPU: {torch.cuda.get_device_name(local_rank)}")
            free_b, total_b = torch.cuda.mem_get_info(device)
            _log(f"GPU Memory: {free_b / 1e9:.1f}GB free / {total_b / 1e9:.1f}GB total")

    # Create checkpoint dir (rank 0 only, then barrier)
    if is_rank0():
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        _log(f"Checkpoint dir: {args.checkpoint_dir}")
    dist.barrier()

    # -----------------------------------------------------------------------
    # Datasets
    # -----------------------------------------------------------------------
    compact_kwargs = dict(
        include_labels=False,
        dataset=None,
        verbose=(rank == 0),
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
    val_dataset_with_regions = CompactDataset(
        compact_dir=val_dir,
        **{**compact_kwargs, "return_region_id": True},
    )
    _log(f"Val dataset (with regions): {len(val_dataset_with_regions)} samples")

    # -----------------------------------------------------------------------
    # DataLoaders (DDP)
    # -----------------------------------------------------------------------
    train_loader, train_sampler = _make_ddp_dataloader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
        world_size=world_size, rank=rank,
    )
    val_loader_with_regions, val_sampler = _make_ddp_dataloader(
        val_dataset_with_regions, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
        world_size=world_size, rank=rank,
    )

    _log(f"Train batches/GPU: {len(train_loader)}, Val batches/GPU: {len(val_loader_with_regions)}")
    _log(f"Effective batch size: {args.batch_size * world_size}")

    # PCA dataloaders (rank 0 only, no DDP sampler)
    if is_rank0():
        train_dataset_with_regions = CompactDataset(
            compact_dir=train_dir,
            **{**compact_kwargs, "return_region_id": True},
        )
        val_dataset_with_regions_pca = CompactDataset(
            compact_dir=val_dir,
            **{**compact_kwargs, "return_region_id": True},
        )
        pca_train_loader = _make_dataloader_noddp(
            train_dataset_with_regions, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
        )
        pca_val_loader = _make_dataloader_noddp(
            val_dataset_with_regions_pca, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
        )

    # -----------------------------------------------------------------------
    # Model
    # -----------------------------------------------------------------------
    config = build_wav2vec2_config(args)
    if args.rand_init:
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

    # Wrap in DDP
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    # -----------------------------------------------------------------------
    # Optimizer
    # -----------------------------------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    # -----------------------------------------------------------------------
    # W&B init (rank 0 only)
    # -----------------------------------------------------------------------
    if is_rank0() and wandb is not None:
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
                "batch_size_per_gpu": args.batch_size,
                "effective_batch_size": args.batch_size * world_size,
                "ssl_epochs": args.epochs,
                "amp": args.amp,
                "seed": args.seed,
                "grad_clip_norm": args.grad_clip_norm,
                "weight_decay": args.weight_decay,
                "n_params": n_params,
                "n_trainable": n_trainable,
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset_with_regions),
                "world_size": world_size,
            },
            reinit=True,
        )
        _log(f"W&B run: {wandb.run.name} ({wandb.run.url})")
    elif is_rank0():
        _log("[WARN] wandb not available, skipping W&B logging")

    # -----------------------------------------------------------------------
    # Training config summary
    # -----------------------------------------------------------------------
    _log("-" * 60)
    _log(f"GPUs:              {world_size}")
    _log(f"Epochs:            {args.epochs}")
    _log(f"Batch size/GPU:    {args.batch_size}")
    _log(f"Effective batch:   {args.batch_size * world_size}")
    _log(f"Learning rate:     {args.lr}")
    _log(f"AMP:               {args.amp}")
    _log(f"Grad clip norm:    {args.grad_clip_norm}")
    _log(f"Weight decay:      {args.weight_decay}")
    _log(f"mask_time_prob:    {args.mask_time_prob}")
    _log(f"mask_time_length:  {args.mask_time_length}")
    _log(f"num_negatives:     {args.num_negatives}")
    _log(f"hidden_dropout:    {args.hidden_dropout}")
    _log(f"attention_dropout: {args.attention_dropout}")
    _log(f"final_dropout:     {args.final_dropout}")
    _log(f"PCA every:         {args.pca_every} epochs")
    _log(f"Save every:        {args.save_every} epochs")
    _log("-" * 60)

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------
    best_val_loss = float("inf")
    best_epoch = -1
    mask_factor = args.mask_time_prob * args.mask_time_length

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        _log(f"===== Epoch {epoch}/{args.epochs} =====")

        # Set epoch on samplers (important for shuffling across epochs)
        train_sampler.set_epoch(epoch)
        val_sampler.set_epoch(epoch)

        # --- Train ---
        train_loss, grad_norm = ssl_train_epoch(
            model_any=model,
            data_loader=train_loader,
            optimizer=optimizer,
            device=device,
            world_size=world_size,
            use_amp=args.amp,
            scaler=scaler,
            perf_log_every=50,
            grad_clip_norm=args.grad_clip_norm,
            fail_on_nonfinite=False,
        )
        _log(f"  Train loss: {train_loss:.4f}, grad_norm: {grad_norm:.4f}")

        # --- Validate with region stats ---
        val_loss, region_stats = ssl_validate_epoch_with_region_stats(
            model_any=model,
            data_loader=val_loader_with_regions,
            device=device,
            world_size=world_size,
            use_amp=args.amp,
            perf_log_every=50,
            fail_on_nonfinite=False,
        )
        loss_per_mask = val_loss / mask_factor if mask_factor > 0 else val_loss
        _log(f"  Val loss: {val_loss:.4f}, loss_per_mask: {loss_per_mask:.4f}")

        epoch_time = time.time() - epoch_start
        _log(f"  Epoch time: {epoch_time:.1f}s")

        # --- W&B logging (rank 0 only) ---
        if is_rank0() and wandb is not None and wandb.run is not None:
            log_dict: Dict[str, Any] = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "loss_per_mask": loss_per_mask,
                "grad_norm": grad_norm,
                "learning_rate": args.lr,
                "epoch": epoch,
                "epoch_time_sec": epoch_time,
            }

            region_loss_cv = region_stats.get("region_loss_cv", float("nan"))
            max_min_ratio = region_stats.get("region_loss_max_min_ratio", float("nan"))
            log_dict["region_loss_cv"] = region_loss_cv
            log_dict["max_min_ratio"] = max_min_ratio

            for rid in range(13):
                region_name = REGION_ID_TO_NAME.get(rid, f"region_{rid}")
                loss_key = f"loss_{region_name}"
                if loss_key in region_stats:
                    log_dict[f"region_loss/{region_name}"] = region_stats[loss_key]

            wandb.log(log_dict)

        # --- Checkpoint if val_loss improves (rank 0 only) ---
        if is_rank0() and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            _log(f"  ** New best val_loss: {best_val_loss:.4f} at epoch {best_epoch} **")

            model_save_dir = os.path.join(args.checkpoint_dir, "best_model")
            unwrap_model(model).save_pretrained(model_save_dir)
            _log(f"  Saved model to {model_save_dir}")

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
                    "batch_size_per_gpu": args.batch_size,
                    "world_size": world_size,
                    "amp": args.amp,
                    "seed": args.seed,
                },
            }, ckpt_path)

            if wandb is not None and wandb.run is not None:
                wandb.run.summary["best_val_loss"] = best_val_loss
                wandb.run.summary["best_epoch"] = best_epoch
                wandb.run.summary["best_loss_per_mask"] = loss_per_mask

        # --- Periodic checkpoint (rank 0 only) ---
        is_save_epoch = (args.save_every > 0 and epoch % args.save_every == 0)
        if is_rank0() and (is_save_epoch or epoch == args.epochs):
            periodic_dir = os.path.join(args.checkpoint_dir, f"epoch_{epoch:03d}")
            unwrap_model(model).save_pretrained(periodic_dir)
            torch.save({
                "epoch": epoch,
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "loss_per_mask": loss_per_mask,
                "train_loss": train_loss,
            }, os.path.join(periodic_dir, "checkpoint.pt"))
            _log(f"  Periodic checkpoint saved: {periodic_dir}")

        # --- PCA visualization (rank 0 only) ---
        is_pca_epoch = (args.pca_every > 0 and epoch % args.pca_every == 0)
        is_final_epoch = (epoch == args.epochs)
        if is_rank0() and (is_pca_epoch or is_final_epoch):
            # Use unwrapped model for PCA
            run_pca_and_log(
                model=unwrap_model(model),
                train_loader_with_regions=pca_train_loader,
                val_loader_with_regions=pca_val_loader,
                device=device,
                epoch=epoch,
                checkpoint_dir=args.checkpoint_dir,
            )
            if wandb is not None and wandb.run is not None:
                wandb.log({}, commit=True)

        # Barrier to keep all ranks in sync
        dist.barrier()

    # -----------------------------------------------------------------------
    # Final summary (rank 0)
    # -----------------------------------------------------------------------
    if is_rank0():
        _log("=" * 60)
        _log("Training complete!")
        _log(f"  Best val_loss: {best_val_loss:.4f} at epoch {best_epoch}")
        _log(f"  Best loss_per_mask: {best_val_loss / mask_factor:.4f}" if mask_factor > 0 else "")
        _log(f"  Checkpoint dir: {args.checkpoint_dir}")
        _log("=" * 60)

        summary = {
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "best_loss_per_mask": best_val_loss / mask_factor if mask_factor > 0 else None,
            "total_epochs": args.epochs,
            "world_size": world_size,
            "config": vars(args),
        }
        summary_path = os.path.join(args.checkpoint_dir, "training_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        _log(f"Saved training summary to {summary_path}")

        if wandb is not None and wandb.run is not None:
            wandb.finish()

    ddp_cleanup()


if __name__ == "__main__":
    main()
