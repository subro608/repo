#!/usr/bin/env python3
"""
Multi-GPU DDP SSL pretraining script for Lfp2vec multi-backbone benchmark.

Same as train_ssl.py but with DistributedDataParallel support for training
across multiple GPUs. Launched via torchrun.

Supports: wav2vec2, whisper, whisper_distill, wavlm, data2vec, patchtst, moment, ttm

Usage:
    torchrun --standalone --nproc_per_node=4 train_ssl_ddp.py \
        --backbone whisper_distill --config ../configs/whisper_distill_atlas_xyz.yaml \
        --compact_data_path /path/to/compact_atlas_1M
"""

import argparse
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import yaml

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Also add repo for CompactDataset import
ALPHABRAIN_ROOT = PROJECT_ROOT.parent / "repo"
sys.path.insert(0, str(ALPHABRAIN_ROOT))

from backbones import get_backbone
from utils.preprocessing import preprocess_batch

# Reuse helpers from train_ssl.py
from scripts.train_ssl import (
    REGION_ID_TO_NAME,
    _log_region_bar_chart,
    _quick_linear_probe,
    ssl_train_epoch,
    ssl_validate_epoch_with_region_stats,
)

try:
    import wandb
except ImportError:
    wandb = None


# ===================== DDP Helpers ===================== #

def ddp_setup() -> Tuple[int, int, int]:
    """Initialize DDP. Returns (rank, world_size, local_rank)."""
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    return rank, world_size, local_rank


def ddp_cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def log(msg: str):
    """Log only on rank 0."""
    if is_rank0():
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_all(seed: int, rank: int = 0):
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)


def _worker_init_fn(worker_id: int):
    import os as _os
    import torch as _torch
    _os.environ["OMP_NUM_THREADS"] = "1"
    _os.environ["MKL_NUM_THREADS"] = "1"
    _os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _os.environ["NUMEXPR_NUM_THREADS"] = "1"
    _os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _os.environ["TORCH_NUM_THREADS"] = "1"
    _torch.set_num_threads(1)


def make_ddp_dataloader(
    dataset,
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
    kwargs = dict(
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


def make_dataloader_rank0(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    prefetch_factor: int,
) -> DataLoader:
    """Create a non-DDP DataLoader (for probes/embeddings on rank 0 only)."""
    kwargs = dict(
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


def unwrap_model(model):
    """Unwrap DDP model to get the raw module."""
    if isinstance(model, DDP):
        return model.module
    return model


# ===================== CLI ===================== #

def parse_args():
    parser = argparse.ArgumentParser(description="DDP SSL pretraining for Lfp2vec benchmark")
    parser.add_argument("--backbone", required=True,
                        choices=["wav2vec2", "wavlm", "wavlm_native", "data2vec", "data2vec_native",
                                 "patchtst", "moment", "ttm", "whisper", "whisper_distill"])
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--compact_data_path", type=str, default="")
    parser.add_argument("--lr_ssl", type=float, default=None)
    parser.add_argument("--ssl_epochs", type=int, default=None)
    parser.add_argument("--batch_size_ssl", type=int, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--results_dir", type=str, default="")
    parser.add_argument("--embed_interval", type=int, default=0,
                        help="Save raw embeddings (.npz) every N epochs (0 = disabled)")
    return parser.parse_args()


# ===================== Main ===================== #

def main():
    args = parse_args()

    # DDP init
    rank, world_size, local_rank = ddp_setup()
    device = torch.device(f"cuda:{local_rank}")

    log(f"DDP initialized: rank={rank}/{world_size}, local_rank={local_rank}")

    # Load config from YAML
    config = {}
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)

    # CLI overrides YAML
    config["backbone"] = args.backbone
    if args.compact_data_path:
        config["compact_data_path"] = args.compact_data_path
    if args.lr_ssl is not None:
        config["lr_ssl"] = args.lr_ssl
    if args.ssl_epochs is not None:
        config["ssl_epochs"] = args.ssl_epochs
    if args.batch_size_ssl is not None:
        config["batch_size_ssl"] = args.batch_size_ssl
    if args.amp:
        config["amp"] = True
    config["seed"] = args.seed
    if args.num_workers is not None:
        config["num_workers"] = args.num_workers
    if args.results_dir:
        config["results_dir"] = args.results_dir
    if args.embed_interval > 0:
        config["embed_interval"] = args.embed_interval

    backbone_name = config["backbone"]
    seed_all(config["seed"], rank)

    # Build backbone
    log(f"Building backbone: {backbone_name}")
    backbone = get_backbone(backbone_name, config).to(device)
    log(f"Backbone loaded: {backbone.get_num_params():,} trainable params, "
        f"hidden_dim={backbone.hidden_dim}, needs_resampling={backbone.needs_resampling}")

    # Wrap in DDP
    backbone = DDP(backbone, device_ids=[local_rank], find_unused_parameters=True)
    log(f"Wrapped in DDP (world_size={world_size})")

    # W&B (rank 0 only)
    _wandb_ok = False
    if is_rank0() and wandb is not None:
        try:
            wandb.init(
                project=os.environ.get("WANDB_PROJECT", "lfp2vec_training"),
                entity=os.environ.get("WANDB_ENTITY", None),
                group=f"ssl_ddp_{backbone_name}",
                name=f"ssl_ddp_{backbone_name}_{world_size}gpu",
                config=config,
            )
            _wandb_ok = True
            log("W&B initialized")
        except Exception as e:
            log(f"[WARN] wandb init failed: {e}")

    # Optimizer (operates on DDP-wrapped parameters)
    lr_ssl = float(config.get("lr_ssl", 1e-4))
    weight_decay = float(config.get("weight_decay", 0.01))
    raw_backbone = unwrap_model(backbone)
    optimizer = torch.optim.AdamW(raw_backbone.get_optimizer_params(lr_ssl), weight_decay=weight_decay)

    use_amp = bool(config.get("amp", False))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    grad_clip_norm = float(config.get("grad_clip_norm", 0.0))

    # LR warmup
    warmup_steps = int(config.get("warmup_steps", 203))
    warmup_start_factor = float(config.get("warmup_start_factor", 0.01))

    # Datasets
    compact_data_path = config.get("compact_data_path", "") or os.environ.get("COMPACT_DATA_PATH", "")
    if not compact_data_path or not os.path.isdir(compact_data_path):
        raise RuntimeError(f"Compact data not found at: {compact_data_path}")

    # Atlas config
    atlas_depth = config.get("atlas_depth", None)
    if atlas_depth is not None:
        atlas_depth = int(atlas_depth)

    from blind_localization.data.lazyloader_dataset import CompactDataset

    tile_to_length = config.get("tile_to_length", None)
    if tile_to_length is not None:
        tile_to_length = int(tile_to_length)
        log(f"Tiling signals to {tile_to_length} samples ({tile_to_length/1250:.1f}s @ 1250 Hz)")

    compact_kwargs = dict(
        include_labels=False,
        dataset=config.get("data", "Allen"),
        verbose=(rank == 0),
        already_resampled=False,
        gpu_resample=True,
        input_sr=1250,
        model_sr=16000 if raw_backbone.needs_resampling else 1250,
        super_regions=True,
        tile_to_length=tile_to_length,
        atlas_depth=atlas_depth,
    )

    train_dataset = CompactDataset(
        compact_dir=os.path.join(compact_data_path, "train"), **compact_kwargs
    )
    val_dataset = CompactDataset(
        compact_dir=os.path.join(compact_data_path, "val"), **compact_kwargs
    )

    # Labeled datasets for linear probe + embeddings (rank 0 only, but all ranks build
    # them so set_atlas_depth works consistently)
    compact_kwargs_labeled = {**compact_kwargs, "include_labels": True}
    train_dataset_labeled = CompactDataset(
        compact_dir=os.path.join(compact_data_path, "train"), **compact_kwargs_labeled
    )
    val_dataset_labeled = CompactDataset(
        compact_dir=os.path.join(compact_data_path, "val"), **compact_kwargs_labeled
    )

    log(f"CompactDataset: train={len(train_dataset)}, val={len(val_dataset)}, "
        f"train_labeled={len(train_dataset_labeled)}, val_labeled={len(val_dataset_labeled)}")

    # Build atlas region map
    atlas_region_id_to_name = None
    if atlas_depth is not None and train_dataset_labeled._atlas_label_maps:
        label_map = train_dataset_labeled.effective_label_map  # global intersection map, contiguous 0..N-1
        atlas_region_id_to_name = {v: k for k, v in label_map.items()}
        log(f"Atlas region map (depth {atlas_depth}, global intersection): {len(atlas_region_id_to_name)} classes "
            f"(cumulative had {len(train_dataset_labeled.cumulative_label_map)})")
        # Verify train and val use the same global label map source
        train_src = train_dataset_labeled.global_label_map_source
        val_src = val_dataset_labeled.global_label_map_source
        log(f"Label map source: train={train_src}, val={val_src}")
        if train_src != val_src:
            raise RuntimeError(
                f"Train and val datasets use different global label maps! "
                f"train={train_src}, val={val_src}. "
                f"All datasets must use the same label map family."
            )

    # DataLoaders
    batch_size = int(config.get("batch_size_ssl", 64))
    num_workers = int(config.get("num_workers", 4))
    prefetch_factor = int(config.get("prefetch_factor", 20))

    # DDP loaders for training (distributed sampler)
    train_loader, train_sampler = make_ddp_dataloader(
        train_dataset, batch_size, shuffle=True,
        num_workers=num_workers, prefetch_factor=prefetch_factor,
        world_size=world_size, rank=rank,
    )
    val_loader, val_sampler = make_ddp_dataloader(
        val_dataset, batch_size, shuffle=False,
        num_workers=num_workers, prefetch_factor=prefetch_factor,
        world_size=world_size, rank=rank,
    )

    # Labeled loaders for validation region stats (DDP for all-rank validation)
    val_loader_labeled, val_labeled_sampler = make_ddp_dataloader(
        val_dataset_labeled, batch_size, shuffle=False,
        num_workers=num_workers, prefetch_factor=prefetch_factor,
        world_size=world_size, rank=rank,
    )

    # Non-DDP loaders for rank-0-only probes/embeddings
    if is_rank0():
        train_loader_labeled_r0 = make_dataloader_rank0(
            train_dataset_labeled, batch_size, shuffle=False,
            num_workers=num_workers, prefetch_factor=prefetch_factor,
        )
        val_loader_labeled_r0 = make_dataloader_rank0(
            val_dataset_labeled, batch_size, shuffle=False,
            num_workers=num_workers, prefetch_factor=prefetch_factor,
        )

    # LR scheduler
    ssl_epochs = int(config.get("ssl_epochs", 200))
    steps_per_epoch = len(train_loader)
    total_steps = ssl_epochs * steps_per_epoch

    if warmup_steps > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=warmup_start_factor, end_factor=1.0,
            total_iters=warmup_steps,
        )
        decay_steps = max(total_steps - warmup_steps, 1)
        decay_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=decay_steps, eta_min=0,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_steps],
        )
        log(f"LR schedule: warmup {lr_ssl*warmup_start_factor:.2e} → {lr_ssl:.2e} "
            f"over {warmup_steps} steps, then cosine decay → 0 over {decay_steps} steps "
            f"(total {total_steps} steps, {ssl_epochs} epochs × {steps_per_epoch} steps/epoch)")
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=0,
        )
        log(f"LR schedule: cosine decay {lr_ssl:.2e} → 0 over {total_steps} steps (no warmup)")

    # Results dir
    results_dir = config.get("results_dir", "") or os.environ.get(
        "RAY_RESULTS_DIR",
        f"/scratch/{os.environ.get('USER', 'user')}/ray_results/benchmarks"
    )

    # Mask factor for loss normalization
    mask_time_prob = float(config.get("mask_time_prob", 0.0))
    mask_time_length = int(config.get("mask_time_length", 0))
    mask_ratio = float(config.get("mask_ratio", 0.0))

    if backbone_name == "data2vec_native":
        mask_factor = 1.0
    elif mask_time_prob > 0 and mask_time_length > 0:
        mask_factor = mask_time_prob * mask_time_length
    elif mask_ratio > 0:
        mask_factor = mask_ratio
    else:
        mask_factor = 1.0

    log(f"Mask factor: {mask_factor:.4f}")

    # Training loop
    best_val_loss = float("inf")
    best_probe_acc = 0.0
    t_start = time.time()

    for epoch in range(ssl_epochs):
        t0 = time.time()

        # Set epoch for distributed sampler (ensures different shuffling each epoch)
        train_sampler.set_epoch(epoch)
        val_sampler.set_epoch(epoch)
        val_labeled_sampler.set_epoch(epoch)

        # Train epoch (all ranks)
        train_loss, grad_norm = ssl_train_epoch(
            backbone, train_loader, optimizer, device, use_amp, scaler, grad_clip_norm,
            scheduler=scheduler,
        )

        # NaN check
        if not np.isfinite(train_loss) or not np.isfinite(grad_norm):
            log(f"Epoch {epoch}: NaN detected, stopping")
            break

        # Validation (all ranks, DDP-distributed)
        val_loss, region_stats = ssl_validate_epoch_with_region_stats(
            backbone, val_loader_labeled, device, use_amp,
            region_id_to_name=atlas_region_id_to_name,
        )

        if not np.isfinite(val_loss):
            log(f"Epoch {epoch}: NaN val_loss, stopping")
            break

        # Aggregate losses across ranks (average)
        loss_tensor = torch.tensor([train_loss, val_loss, grad_norm], device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
        train_loss, val_loss, grad_norm = loss_tensor.tolist()

        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]
        loss_per_mask = val_loss / mask_factor if mask_factor > 0 else float("inf")

        log(f"Epoch {epoch}/{ssl_epochs}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} loss_per_mask={loss_per_mask:.4f} "
            f"grad_norm={grad_norm:.4f} lr={current_lr:.2e} time={elapsed:.1f}s")

        if region_stats and is_rank0():
            cv = region_stats.get("region_loss_cv", float("nan"))
            ratio = region_stats.get("region_loss_max_min_ratio", float("nan"))
            log(f"Epoch {epoch}: region_loss_cv={cv:.4f}, max_min_ratio={ratio:.4f}")

        # ===== Rank 0 only: probes, checkpointing, W&B =====
        if is_rank0():
            report_dict = {
                "val_loss": val_loss,
                "train_loss": train_loss,
                "grad_norm": grad_norm,
                "loss_per_mask": loss_per_mask,
                "mask_factor": mask_factor,
                "lr": current_lr,
                "epoch": epoch,
                "elapsed_sec": time.time() - t_start,
                "backbone": backbone_name,
                "num_params": raw_backbone.get_num_params(),
                "world_size": world_size,
            }

            if region_stats:
                report_dict.update(region_stats)

            # Log region bar chart
            if _wandb_ok:
                _log_region_bar_chart(region_stats, epoch, region_id_to_name=atlas_region_id_to_name)

            # Periodic logging interval (for confusion matrices, etc.)
            log_interval = max(ssl_epochs // 5, 1)
            is_final_epoch = (epoch == ssl_epochs - 1)
            is_log_epoch = (epoch % log_interval == 0) or is_final_epoch

            # Save embeddings
            embed_interval = int(config.get("embed_interval", 0))
            if embed_interval > 0 and (epoch % embed_interval == 0 or is_final_epoch):
                try:
                    embed_dir = os.path.join(results_dir, "embeddings")
                    os.makedirs(embed_dir, exist_ok=True)
                    raw_backbone.eval()
                    all_emb, all_labels = [], []
                    with torch.no_grad():
                        for batch in val_loader_labeled_r0:
                            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                                waveforms, batch_labels = batch[0], batch[1]
                            else:
                                continue
                            waveforms = waveforms.float().to(device, non_blocking=True)
                            waveforms = preprocess_batch(waveforms, raw_backbone.needs_resampling)
                            pooled = raw_backbone.encode(waveforms)
                            all_emb.append(pooled.cpu().numpy())
                            all_labels.append(batch_labels.cpu().numpy() if torch.is_tensor(batch_labels) else np.array(batch_labels))
                    all_emb = np.concatenate(all_emb, axis=0)
                    all_labels = np.concatenate(all_labels, axis=0)
                    save_path = os.path.join(embed_dir, f"embeddings_ep{epoch:04d}.npz")
                    np.savez_compressed(save_path, embeddings=all_emb, labels=all_labels)
                    log(f"Saved embeddings ({all_emb.shape}) to {save_path}")
                    raw_backbone.train()
                except Exception as e:
                    log(f"Warning: Failed to save embeddings: {e}")

            # Quick linear probe (rank 0 only, uses non-DDP loaders)
            probe_acc = None
            try:
                probe_num_classes = None
                if hasattr(train_dataset_labeled, 'num_effective_classes'):
                    probe_num_classes = train_dataset_labeled.num_effective_classes

                result = _quick_linear_probe(
                    raw_backbone, train_loader_labeled_r0, val_loader_labeled_r0, device,
                    epoch_count=int(config.get("probe_epochs", 20)),
                    num_classes=probe_num_classes,
                    max_probe_samples=int(config.get("max_probe_samples", 0)),
                )
                if result is not None:
                    depth_acc, depth_bal_acc, val_preds, val_true, label_remap = result
                    val_preds = val_preds.cpu()
                    val_true = val_true.cpu()
                    probe_acc = depth_acc
                    report_dict["probe_acc"] = depth_acc
                    report_dict["probe_bal_acc"] = depth_bal_acc
                    report_dict["linear_probe_acc"] = depth_acc
                    report_dict["linear_probe_bal_acc"] = depth_bal_acc

                    if _wandb_ok:
                        wandb.log({
                            "probe_acc": depth_acc,
                            "probe_bal_acc": depth_bal_acc,
                            "epoch": epoch,
                        })

                        n_cls = int(val_true.max().item()) + 1
                        remap_inv = {v: k for k, v in label_remap.items()}
                        if atlas_depth is not None and hasattr(train_dataset_labeled, 'effective_label_map') and train_dataset_labeled.effective_label_map:
                            orig_id_to_name = {v: k for k, v in train_dataset_labeled.effective_label_map.items()}
                        else:
                            orig_id_to_name = atlas_region_id_to_name or REGION_ID_TO_NAME
                        class_names = [orig_id_to_name.get(remap_inv.get(i, -1), f"Class {i}") for i in range(n_cls)]

                        for cls_idx in range(n_cls):
                            cls_mask = val_true == cls_idx
                            if cls_mask.sum() > 0:
                                cls_acc = (val_preds[cls_mask] == cls_idx).float().mean().item()
                                wandb.log({
                                    f"class_acc/{class_names[cls_idx]}": cls_acc,
                                    "epoch": epoch,
                                })

                        if is_log_epoch:
                            wandb.log({"linear_probe/confusion_matrix": wandb.plot.confusion_matrix(
                                y_true=val_true.numpy().tolist(),
                                preds=val_preds.numpy().tolist(),
                                class_names=class_names,
                                title=f"Probe CM (Epoch {epoch})",
                            ), "epoch": epoch})
            except Exception as e:
                log(f"[WARN] Linear probe failed at epoch {epoch}: {e}")

            # Save best probe checkpoint
            if probe_acc is not None and probe_acc > best_probe_acc:
                best_probe_acc = probe_acc
                ckpt_dir = os.path.join(results_dir, "checkpoints")
                os.makedirs(ckpt_dir, exist_ok=True)
                probe_ckpt_path = os.path.join(ckpt_dir, f"ssl_{backbone_name}_best.pt")
                torch.save({
                    "backbone_state_dict": raw_backbone.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "loss_per_mask": loss_per_mask,
                    "probe_acc": probe_acc,
                }, probe_ckpt_path)
                log(f"Best PROBE checkpoint: {probe_ckpt_path} "
                    f"(epoch {epoch}, probe_acc={probe_acc:.4f}, val_loss={val_loss:.4f})")

            # Save best val_loss checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt_dir = os.path.join(results_dir, "checkpoints")
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_dir, f"ssl_{backbone_name}_best_valloss.pt")
                torch.save({
                    "backbone_state_dict": raw_backbone.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "loss_per_mask": loss_per_mask,
                }, ckpt_path)
                log(f"Best val_loss checkpoint: {ckpt_path} (epoch {epoch}, val_loss={val_loss:.4f})")

            # W&B logging
            if _wandb_ok:
                wandb.log(report_dict)

        # Sync all ranks before next epoch
        dist.barrier()

    # Cleanup
    if is_rank0() and _wandb_ok and wandb is not None and wandb.run is not None:
        wandb.finish()

    ddp_cleanup()
    log("DDP training complete.")


if __name__ == "__main__":
    main()
