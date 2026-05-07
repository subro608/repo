#!/usr/bin/env python3
import os

# Set HuggingFace cache directory BEFORE importing transformers
# This ensures models are cached in the user's scratch directory
_user = os.environ.get("USER", "user")
os.environ.setdefault("HF_HOME", f"/scratch/{_user}/.cache/huggingface")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import time
import json
import random
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler
import wandb

import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch
from ray.air.integrations.wandb import WandbLoggerCallback
import ray.train


class SafeWandbLoggerCallback(WandbLoggerCallback):
    """
    Wrapper around WandbLoggerCallback that handles multinode race conditions.

    In multinode Ray clusters, trials on worker nodes may not properly register
    with the WandB callback on the head node, causing KeyError when logging
    trial completion/error. This wrapper catches those errors gracefully.
    """

    def log_trial_end(self, trial, failed: bool = False):
        try:
            super().log_trial_end(trial, failed=failed)
        except KeyError as e:
            # Trial wasn't registered in _trial_queues - common in multinode setups
            print(f"[SafeWandbLoggerCallback] Ignoring KeyError for trial {trial}: {e}")
        except Exception as e:
            print(f"[SafeWandbLoggerCallback] Error logging trial end: {e}")

# Import your training script as a module.
# Ensure repo root is on PYTHONPATH when running, so this resolves correctly.
from wav2vec_incremental_multi_gpu import (  # noqa: E402
    build_wav2vec2_config,
    get_sessions_list,
    chunk_sessions,
    filter_pickles,
    split_train_val,
    ssl_train_epoch,
    ssl_validate_epoch,
    ssl_validate_epoch_with_region_stats,
    REGION_ID_TO_NAME,
    SessionDataset,   # OK if you re-exported it; otherwise import from blind_localization... directly
    unwrap_model,     # must exist in your patched training script
)
from blind_localization.data.lazyloader_dataset import CompactDataset

from transformers import Wav2Vec2ForPreTraining
import argparse


def _log_gpu_util(tag: str = "") -> None:
    """Log GPU memory usage for debugging."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"[GPU {tag}] allocated={allocated:.2f}GB reserved={reserved:.2f}GB", flush=True)


def _log_timestamp(msg: str) -> None:
    """Log message with timestamp for debugging startup delays."""
    import datetime
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}", flush=True)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _mean(xs: List[float]) -> float:
    return float(sum(xs) / max(1, len(xs)))


def _make_dataloader(dataset, *, batch_size: int, shuffle: bool, num_workers: int, prefetch_factor: int, balanced: bool = False):
    kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)

    # Use WeightedRandomSampler for balanced sampling (training only)
    if balanced and shuffle:
        sample_weights = dataset.get_sample_weights()

        # Log class distribution and sampling weights
        if hasattr(dataset, 'label_ids') and dataset.label_ids is not None:
            unique_labels, counts = np.unique(dataset.label_ids, return_counts=True)
            total = len(dataset.label_ids)
            print(f"[Balanced Sampling] Total samples: {total}")
            print(f"[Balanced Sampling] Class distribution (before sampling):")
            for label, count in sorted(zip(unique_labels, counts), key=lambda x: -x[1]):
                pct = 100.0 * count / total
                weight = 1.0 / count
                print(f"  Class {label}: {count:,} samples ({pct:.2f}%) -> weight={weight:.6f}")

        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=len(dataset),
            replacement=True,
        )
        kwargs["sampler"] = sampler
        kwargs["shuffle"] = False  # Can't use both sampler and shuffle
        print(f"[Balanced Sampling] WeightedRandomSampler created with {len(dataset)} samples")
    else:
        kwargs["shuffle"] = shuffle

    return torch.utils.data.DataLoader(dataset, **kwargs)


def ssl_trial_trainable_balanced(config: Dict[str, Any]) -> None:
    """
    Ray trial using pre-built balanced index.
    Faster startup, balanced class distribution, sorted by session for cache efficiency.
    """
    # Ensure HF cache is set in worker process (may not inherit from parent)
    _user = os.environ.get("USER", "user")
    os.environ.setdefault("HF_HOME", f"/scratch/{_user}/.cache/huggingface")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    _log_timestamp("Trial starting (balanced index mode)")

    # ----------------------------
    # Load balanced index paths
    # ----------------------------
    balanced_train_index = config["balanced_train_index"]
    balanced_val_index = config["balanced_val_index"]
    data = config["data"]

    _log_timestamp(f"Using balanced train index: {balanced_train_index}")
    _log_timestamp(f"Using balanced val index: {balanced_val_index}")

    num_workers = int(config.get("num_workers", 2))
    prefetch_factor = int(config.get("prefetch_factor", 2))
    session_cache_size = int(config.get("session_cache_size", 1))
    ssl_epochs = int(config.get("ssl_epochs", 3))

    # ----------------------------
    # Tuned hyperparameters
    # ----------------------------
    lr_ssl = float(config["lr_ssl"])
    batch_size_ssl = int(config["batch_size_ssl"])
    mask_time_prob = float(config["mask_time_prob"])
    mask_time_length = int(config["mask_time_length"])
    num_negatives = int(config["num_negatives"])
    hidden_dropout = float(config["hidden_dropout"])
    attention_dropout = float(config["attention_dropout"])
    final_dropout = float(config["final_dropout"])
    weight_decay = float(config.get("weight_decay", 0.01))

    # ----------------------------
    # Setup / seed
    # ----------------------------
    config_str = str(sorted([(k, v) for k, v in config.items() if isinstance(v, (int, float, str, bool))]))
    base_seed = int(config.get("seed", 42))
    trial_seed = base_seed + (abs(hash(config_str)) % 10_000_000)
    _seed_all(trial_seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ----------------------------
    # Build model
    # ----------------------------
    args = argparse.Namespace(
        hidden_dropout=hidden_dropout,
        attention_dropout=attention_dropout,
        final_dropout=final_dropout,
        mask_time_prob=mask_time_prob,
        mask_time_length=mask_time_length,
        num_negatives=num_negatives,
        rand_init=False,
    )

    _log_timestamp("Building model config")
    w2v2_config = build_wav2vec2_config(args)
    _log_timestamp("Loading pretrained model")
    model = Wav2Vec2ForPreTraining.from_pretrained(
        "facebook/wav2vec2-base",
        config=w2v2_config,
    ).to(device)
    _log_timestamp("Model loaded to GPU")
    _log_gpu_util("after model load")

    print(f"[CONFIG] mask_time_prob={model.config.mask_time_prob}, "
          f"mask_time_length={model.config.mask_time_length}, "
          f"num_negatives={model.config.num_negatives}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_ssl, weight_decay=weight_decay)
    use_amp = bool(config.get("amp", False))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # LR warmup: linear ramp from 1% to 100% over first epoch (~203 steps for 13k samples / batch 64)
    warmup_steps = config.get("warmup_steps", 203)
    warmup_start_factor = config.get("warmup_start_factor", 0.01)
    lr_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    print(f"[CONFIG] LR warmup: {lr_ssl * warmup_start_factor:.2e} → {lr_ssl:.2e} over {warmup_steps} steps", flush=True)

    # ----------------------------
    # Create datasets - use CompactDataset if available, else SessionDataset
    # ----------------------------
    # NOTE: compact_data_path is passed via config dict (not env var) to work on multinode Ray clusters
    compact_data_path = config.get("compact_data_path", "") or os.environ.get("COMPACT_DATA_PATH", "")
    _log_timestamp(f"compact_data_path from config: '{config.get('compact_data_path', '')}', resolved: '{compact_data_path}'")

    if compact_data_path and os.path.isdir(compact_data_path):
        # Use CompactDataset for fast local I/O
        _log_timestamp(f"Using CompactDataset from: {compact_data_path}")

        compact_kwargs = dict(
            include_labels=False,
            dataset=data,
            verbose=True,
            already_resampled=False,
            gpu_resample=True,
            input_sr=1250,
            model_sr=16000,
            super_regions=True,
        )

        train_compact_dir = os.path.join(compact_data_path, "train")
        val_compact_dir = os.path.join(compact_data_path, "val")

        _log_timestamp("Creating train dataset from compact data")
        train_dataset = CompactDataset(compact_dir=train_compact_dir, **compact_kwargs)
        _log_timestamp(f"Train dataset created: {len(train_dataset)} samples")

        _log_timestamp("Creating val dataset from compact data")
        val_dataset = CompactDataset(compact_dir=val_compact_dir, **compact_kwargs)
        _log_timestamp(f"Val dataset created: {len(val_dataset)} samples")

        # Create datasets with region IDs for region-level loss tracking + PCA
        _log_timestamp("Creating val dataset with region IDs for region stats")
        val_dataset_with_regions = CompactDataset(
            compact_dir=val_compact_dir,
            **{**compact_kwargs, "return_region_id": True}
        )
        _log_timestamp(f"Val dataset with regions created: {len(val_dataset_with_regions)} samples")

    else:
        # Fall back to SessionDataset with balanced index
        _log_timestamp("Using SessionDataset with balanced index (compact data not available)")

        ds_kwargs = dict(
            cache_size=session_cache_size,
            dataset=data,
            seed=trial_seed,
            verbose=True,
            already_resampled=False,
            gpu_resample=True,
            input_sr=1250,
            model_sr=16000,
            super_regions=True,
        )

        _log_timestamp("Creating train dataset from balanced index")
        train_dataset = SessionDataset(balanced_index_path=balanced_train_index, include_labels=False, **ds_kwargs)
        _log_timestamp(f"Train dataset created: {len(train_dataset)} samples")

        _log_timestamp("Creating val dataset from balanced index")
        val_dataset = SessionDataset(balanced_index_path=balanced_val_index, include_labels=False, **ds_kwargs)
        _log_timestamp(f"Val dataset created: {len(val_dataset)} samples")

        # For SessionDataset, we need to use include_labels=True to get region IDs
        _log_timestamp("Creating val dataset with region IDs for region stats")
        val_dataset_with_regions = SessionDataset(
            balanced_index_path=balanced_val_index,
            include_labels=True,  # This returns region IDs
            **ds_kwargs
        )
        _log_timestamp(f"Val dataset with regions created: {len(val_dataset_with_regions)} samples")

    # ----------------------------
    # Create dataloaders
    # ----------------------------
    _log_timestamp("Creating dataloaders")
    train_loader = _make_dataloader(
        train_dataset,
        batch_size=batch_size_ssl,
        shuffle=True,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        balanced=False,  # Already balanced by index
    )
    val_loader = _make_dataloader(
        val_dataset,
        batch_size=batch_size_ssl,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
    )
    # Dataloader for validation with region stats
    val_loader_with_regions = _make_dataloader(
        val_dataset_with_regions,
        batch_size=batch_size_ssl,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
    )
    # Warmup
    _log_timestamp("Warming up dataloader")
    warmup_iter = iter(train_loader)
    _ = next(warmup_iter)
    del warmup_iter
    _log_timestamp("Warmup complete")
    _log_gpu_util("after warmup")

    # ----------------------------
    # Training loop
    # ----------------------------
    val_losses: List[float] = []
    train_losses: List[float] = []
    grad_norms: List[float] = []
    t_start = time.time()

    for epoch in range(ssl_epochs):
        _log_timestamp(f"Epoch {epoch}: starting training")
        try:
            tr_loss, grad_norm = ssl_train_epoch(
                model,
                train_loader,
                optimizer,
                device,
                world_size=1,
                use_amp=use_amp,
                scaler=scaler,
                perf_log_every=0,
                grad_clip_norm=0.0,
                fail_on_nonfinite=False,
                scheduler=lr_scheduler,
            )
            _log_timestamp(f"Epoch {epoch}: train done, loss={tr_loss:.4f}, grad_norm={grad_norm:.4f}")
            _log_gpu_util("after train epoch")

            # Early stop if training loss or grad_norm is NaN
            if not np.isfinite(tr_loss) or not np.isfinite(grad_norm):
                _log_timestamp(f"Epoch {epoch}: NaN detected (loss={tr_loss}, grad_norm={grad_norm}), early stopping trial")
                mask_factor = mask_time_prob * mask_time_length
                tune.report({
                    "val_loss": float("inf"),
                    "train_loss": float("inf"),
                    "grad_norm": float("inf"),
                    "loss_per_mask": float("inf"),
                    "mask_factor": mask_factor,
                    "epoch": epoch,
                    "elapsed_sec": time.time() - t_start,
                    "nan_early_stop": 1,
                })
                return

            _log_timestamp(f"Epoch {epoch}: starting validation with region stats")
            va_loss, region_stats = ssl_validate_epoch_with_region_stats(
                model,
                val_loader_with_regions,
                device,
                world_size=1,
                use_amp=use_amp,
                perf_log_every=0,
                fail_on_nonfinite=False,
            )
            _log_timestamp(f"Epoch {epoch}: val done, loss={va_loss:.4f}")

            # Log region stats summary
            if region_stats:
                cv = region_stats.get("region_loss_cv", float("nan"))
                ratio = region_stats.get("region_loss_max_min_ratio", float("nan"))
                _log_timestamp(f"Epoch {epoch}: region_loss_cv={cv:.4f}, max_min_ratio={ratio:.4f}")

            # Early stop if validation loss is NaN
            if not np.isfinite(va_loss):
                _log_timestamp(f"Epoch {epoch}: NaN detected in val loss, early stopping trial")
                mask_factor = mask_time_prob * mask_time_length
                tune.report({
                    "val_loss": float("inf"),
                    "train_loss": float(tr_loss) if np.isfinite(tr_loss) else float("inf"),
                    "grad_norm": float(grad_norm) if np.isfinite(grad_norm) else float("inf"),
                    "loss_per_mask": float("inf"),
                    "mask_factor": mask_factor,
                    "epoch": epoch,
                    "elapsed_sec": time.time() - t_start,
                    "nan_early_stop": 1,
                })
                return

        except RuntimeError as e:
            msg = str(e).lower()
            if ("out of memory" in msg) or ("cuda" in msg and "memory" in msg):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mask_factor = mask_time_prob * mask_time_length
                tune.report({
                    "val_loss": float("inf"),
                    "train_loss": float("inf"),
                    "grad_norm": float("inf"),
                    "loss_per_mask": float("inf"),
                    "mask_factor": mask_factor,
                    "epoch": epoch,
                    "elapsed_sec": time.time() - t_start,
                    "oom": 1,
                })
                return
            raise

        train_losses.append(float(tr_loss))
        val_losses.append(float(va_loss))
        grad_norms.append(float(grad_norm))

        # Calculate normalized loss (standardized by mask difficulty)
        mask_factor = mask_time_prob * mask_time_length
        avg_val_loss = _mean(val_losses[-3:])
        loss_per_mask = avg_val_loss / mask_factor if mask_factor > 0 else float("inf")

        # Build report dict with region stats
        report_dict = {
            "val_loss": avg_val_loss,
            "train_loss": _mean(train_losses[-3:]),
            "grad_norm": _mean(grad_norms[-3:]),
            "val_loss_raw": float(va_loss),
            "train_loss_raw": float(tr_loss),
            "grad_norm_raw": float(grad_norm),
            "loss_per_mask": loss_per_mask,
            "mask_factor": mask_factor,
            "epoch": epoch,
            "elapsed_sec": time.time() - t_start,
            "oom": 0,
        }

        # Add region statistics to report
        if region_stats:
            # Add summary metrics
            report_dict["region_loss_cv"] = region_stats.get("region_loss_cv", float("nan"))
            report_dict["region_loss_max_min_ratio"] = region_stats.get("region_loss_max_min_ratio", float("nan"))
            report_dict["hardest_region_id"] = region_stats.get("hardest_region_id", -1)
            report_dict["easiest_region_id"] = region_stats.get("easiest_region_id", -1)
            report_dict["hardest_region_loss"] = region_stats.get("hardest_region_loss", float("nan"))
            report_dict["easiest_region_loss"] = region_stats.get("easiest_region_loss", float("nan"))

            # Add per-region losses
            for rid in range(13):
                region_name = REGION_ID_TO_NAME.get(rid, f"region_{rid}")
                loss_key = f"loss_{region_name}"
                n_key = f"n_samples_{region_name}"
                if loss_key in region_stats:
                    report_dict[loss_key] = region_stats[loss_key]
                if n_key in region_stats:
                    report_dict[n_key] = region_stats[n_key]

        tune.report(report_dict)


def ssl_trial_trainable(config: Dict[str, Any]) -> None:
    """
    One Ray trial = one single-GPU SSL run (NO DDP) over a small fixed budget.
    Reports val_loss (minimize).
    Uses session-based data loading (original mode).
    """
    # ----------------------------
    # Fixed budget / baseline knobs
    # ----------------------------
    _log_timestamp("Trial starting (session-based mode)")

    data = config["data"]
    data_loading_path = Path(config["data_loading_path"])

    # Use per-trial index cache to avoid race conditions between Ray workers
    base_index_cache_dir = config["index_cache_dir"]
    try:
        trial_id = tune.get_trial_id()
    except Exception:
        trial_id = str(random.randint(0, 999999))
    index_cache_dir = os.path.join(base_index_cache_dir, f"trial_{trial_id}")
    os.makedirs(index_cache_dir, exist_ok=True)
    _log_timestamp(f"Using index cache: {index_cache_dir}")

    mmap_index = bool(config.get("mmap_index", True))

    session_batch_size = int(config.get("session_batch_size", 1))
    subset_data = float(config.get("subset_data", 0.1))
    val_fraction = float(config.get("val_fraction", 0.1))
    ssl_epochs_per_batch = int(config.get("ssl_epochs_per_batch", 1))

    num_workers = int(config.get("num_workers", 2))
    prefetch_factor = int(config.get("prefetch_factor", 2))
    session_cache_size = int(config.get("session_cache_size", 1))

    # ----------------------------
    # Tuned hyperparameters
    # ----------------------------
    lr_ssl = float(config["lr_ssl"])
    batch_size_ssl = int(config["batch_size_ssl"])
    mask_time_prob = float(config["mask_time_prob"])
    mask_time_length = int(config["mask_time_length"])
    num_negatives = int(config["num_negatives"])
    hidden_dropout = float(config["hidden_dropout"])
    attention_dropout = float(config["attention_dropout"])
    final_dropout = float(config["final_dropout"])
    weight_decay = float(config.get("weight_decay", 0.01))

    # ----------------------------
    # Setup / seed
    # ----------------------------
    # Use config hash for unique trial seeding
    config_str = str(sorted([(k, v) for k, v in config.items() if isinstance(v, (int, float, str, bool))]))
    base_seed = int(config.get("seed", 42))
    trial_seed = base_seed + (abs(hash(config_str)) % 10_000_000)
    _seed_all(trial_seed)

    # 1 GPU per trial
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ----------------------------
    # Build model/config (Namespace instead of DummyArgs)
    # ----------------------------
    args = argparse.Namespace(
        hidden_dropout=hidden_dropout,
        attention_dropout=attention_dropout,
        final_dropout=final_dropout,
        mask_time_prob=mask_time_prob,
        mask_time_length=mask_time_length,
        num_negatives=num_negatives,
        rand_init=False,  # fixed unless you explicitly tune it
    )

    _log_timestamp("Building model config")
    w2v2_config = build_wav2vec2_config(args)
    _log_timestamp("Loading pretrained model")
    model = Wav2Vec2ForPreTraining.from_pretrained(
        "facebook/wav2vec2-base",
        config=w2v2_config,
    ).to(device)
    _log_timestamp("Model loaded to GPU")
    _log_gpu_util("after model load")

    # Debug: verify mask_time_prob is set correctly (Subhrajit's fix)
    print(f"[CONFIG] mask_time_prob={model.config.mask_time_prob}, "
          f"mask_time_length={model.config.mask_time_length}, "
          f"num_negatives={model.config.num_negatives}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_ssl, weight_decay=weight_decay)

    use_amp = bool(config.get("amp", False))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # LR warmup: linear ramp from 1% to 100% over first epoch (~203 steps)
    warmup_steps = config.get("warmup_steps", 203)
    warmup_start_factor = config.get("warmup_start_factor", 0.01)
    lr_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    print(f"[CONFIG] LR warmup: {lr_ssl * warmup_start_factor:.2e} → {lr_ssl:.2e} over {warmup_steps} steps", flush=True)

    # IMPORTANT: your ssl_train_epoch/ssl_validate_epoch must support non-DDP models.
    # This assumes you patched your training script and you're using unwrap_model inside it.
    model_wrapped = model  # keep name consistent with your existing functions

    # ----------------------------
    # Sessions / batches (fixed budget)
    # ----------------------------
    sessions_list = get_sessions_list(data)  # Use all available sessions
    batches = chunk_sessions(sessions_list, session_batch_size)

    # ----------------------------
    # Run: iterate session-batches, report progress to ASHA
    # ----------------------------
    val_losses: List[float] = []
    train_losses: List[float] = []
    grad_norms: List[float] = []

    t_start = time.time()

    for batch_idx, sessions in enumerate(batches):
        _log_timestamp(f"Batch {batch_idx}: scanning pickles for sessions {sessions}")
        all_paths = filter_pickles(data_loading_path, sessions, recursive=True)
        _log_timestamp(f"Batch {batch_idx}: found {len(all_paths)} pickles")
        if len(all_paths) == 0:
            mask_factor = mask_time_prob * mask_time_length
            tune.report({
                "val_loss": float("inf"),
                "train_loss": float("inf"),
                "loss_per_mask": float("inf"),
                "mask_factor": mask_factor,
                "batch_idx": batch_idx,
                "elapsed_sec": time.time() - t_start,
                "oom": 0,
            })
            continue

        train_paths, val_paths = split_train_val(all_paths, val_fraction, seed=trial_seed + batch_idx)
        _log_timestamp(f"Batch {batch_idx}: split into {len(train_paths)} train, {len(val_paths)} val pickles")

        ds_kwargs = dict(
            cache_size=session_cache_size,
            data_subset_percentage=subset_data,
            dataset=data,
            seed=trial_seed + batch_idx,
            index_cache_dir=index_cache_dir,
            mmap_index=mmap_index,
            verbose=False,
            already_resampled=False,
            gpu_resample=True,
            input_sr=1250,
            model_sr=16000,
            super_regions=True,  # Use 13 super-region classes for balanced sampling
        )

        _log_timestamp(f"Batch {batch_idx}: creating train dataset")
        train_dataset = SessionDataset(session_paths=train_paths, include_labels=False, **ds_kwargs)
        _log_timestamp(f"Batch {batch_idx}: train dataset created, {len(train_dataset)} samples")

        _log_timestamp(f"Batch {batch_idx}: creating val dataset")
        val_dataset = SessionDataset(
            session_paths=val_paths,
            include_labels=False,
            **{**ds_kwargs, "seed": trial_seed + 10_000 + batch_idx},
        )
        _log_timestamp(f"Batch {batch_idx}: val dataset created, {len(val_dataset)} samples")

        # Use balanced sampling only if explicitly enabled (default: off for HP tuning)
        use_balanced = bool(config.get("balanced_sampling", False))

        _log_timestamp(f"Batch {batch_idx}: creating train dataloader")
        train_loader = _make_dataloader(
            train_dataset,
            batch_size=batch_size_ssl,
            shuffle=True,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            balanced=use_balanced,  # Disabled for HP tuning (SSL doesn't use labels)
        )

        _log_timestamp(f"Batch {batch_idx}: creating val dataloader")
        val_loader = _make_dataloader(
            val_dataset,
            batch_size=batch_size_ssl,
            shuffle=False,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
        )

        # Warmup: fetch first batch to force dataloader initialization
        _log_timestamp(f"Batch {batch_idx}: warming up dataloader (fetching first batch)")
        warmup_iter = iter(train_loader)
        _ = next(warmup_iter)
        del warmup_iter
        _log_timestamp(f"Batch {batch_idx}: warmup complete")
        _log_gpu_util("after warmup")

        for epoch in range(ssl_epochs_per_batch):
            _log_timestamp(f"Batch {batch_idx} Epoch {epoch}: starting training")
            try:
                tr_loss, grad_norm = ssl_train_epoch(
                    model_wrapped,
                    train_loader,
                    optimizer,
                    device,
                    world_size=1,
                    use_amp=use_amp,
                    scaler=scaler,
                    perf_log_every=0,
                    grad_clip_norm=0.0,
                    fail_on_nonfinite=False,
                    scheduler=lr_scheduler,
                )
                _log_timestamp(f"Batch {batch_idx} Epoch {epoch}: train done, loss={tr_loss:.4f}, grad_norm={grad_norm:.4f}")
                _log_gpu_util("after train epoch")

                _log_timestamp(f"Batch {batch_idx} Epoch {epoch}: starting validation")
                va_loss = ssl_validate_epoch(
                    model_wrapped,
                    val_loader,
                    device,
                    world_size=1,
                    use_amp=use_amp,
                    perf_log_every=0,
                    fail_on_nonfinite=False,
                )
                _log_timestamp(f"Batch {batch_idx} Epoch {epoch}: val done, loss={va_loss:.4f}")

            except RuntimeError as e:
                msg = str(e).lower()
                if ("out of memory" in msg) or ("cuda" in msg and "memory" in msg):
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    mask_factor = mask_time_prob * mask_time_length
                    tune.report({
                        "val_loss": float("inf"),
                        "train_loss": float("inf"),
                        "grad_norm": float("inf"),
                        "loss_per_mask": float("inf"),
                        "mask_factor": mask_factor,
                        "batch_idx": batch_idx,
                        "epoch": epoch,
                        "elapsed_sec": time.time() - t_start,
                        "oom": 1,
                    })
                    return
                raise

            train_losses.append(float(tr_loss))
            val_losses.append(float(va_loss))
            grad_norms.append(float(grad_norm))

            # Calculate normalized loss (standardized by mask difficulty)
            mask_factor = mask_time_prob * mask_time_length
            avg_val_loss = _mean(val_losses[-3:])
            loss_per_mask = avg_val_loss / mask_factor if mask_factor > 0 else float("inf")

            # Report val_loss as primary metric
            tune.report({
                "val_loss": avg_val_loss,
                "train_loss": _mean(train_losses[-3:]),
                "grad_norm": _mean(grad_norms[-3:]),
                "val_loss_raw": float(va_loss),
                "train_loss_raw": float(tr_loss),
                "grad_norm_raw": float(grad_norm),
                "loss_per_mask": loss_per_mask,
                "mask_factor": mask_factor,
                "batch_idx": batch_idx,
                "epoch": epoch,
                "elapsed_sec": time.time() - t_start,
                "oom": 0,
            })


def main() -> None:
    repo_root = Path(os.environ.get("REPO_ROOT", ".")).resolve()
    out_dir = os.environ.get("RAY_RESULTS_DIR", str(Path(os.environ.get("SCRATCH", "/tmp")) / "ray_results"))

    # Check if using balanced index mode
    use_balanced_index = os.environ.get("USE_BALANCED_INDEX", "false").lower() == "true"

    # Connect to existing Ray cluster if RAY_ADDRESS is set, otherwise start local
    ray_address = os.environ.get("RAY_ADDRESS", None)
    if ray_address:
        print(f"Connecting to existing Ray cluster at: {ray_address}")
        ray.init(address=ray_address, ignore_reinit_error=True)
    else:
        print("Starting local Ray instance")
        ray.init(ignore_reinit_error=True)

    print(f"Ray cluster resources: {ray.cluster_resources()}")

    # Common hyperparameters to tune (based on wav2vec2 paper search space)
    # mask_time_prob and mask_time_length use chunked ranges for better exploration
    tuned_params = {
        "lr_ssl": tune.loguniform(1e-5, 5e-4),
        "mask_time_prob": tune.uniform(0.05, 0.45),
        "mask_time_length": tune.randint(5, 60),
        "num_negatives": tune.choice([100, 150, 200]),
        "hidden_dropout": tune.uniform(0.0, 0.3),
        "attention_dropout": tune.uniform(0.0, 0.3),
        "final_dropout": tune.uniform(0.0, 0.3),
        "ssl_epochs": tune.choice([5, 10, 20]),
        "weight_decay": tune.loguniform(1e-4, 0.1),
        "warmup_steps": tune.choice([100, 203, 406]),       # ~0.5, 1, 2 epochs
        "warmup_start_factor": tune.loguniform(0.001, 0.1), # 0.1% to 10% of target LR
    }

    # Common loader settings
    loader_params = {
        "num_workers": int(os.environ.get("TUNE_NUM_WORKERS", "4")),
        "prefetch_factor": int(os.environ.get("TUNE_PREFETCH_FACTOR", "4")),
        "session_cache_size": int(os.environ.get("TUNE_SESSION_CACHE_SIZE", "3")),
        "amp": False,  # AMP disabled - causes NaN with large SSL losses
        "batch_size_ssl": int(os.environ.get("TUNE_BATCH_SIZE_SSL", "64")),
    }

    if use_balanced_index:
        # ----------------------------
        # BALANCED INDEX MODE
        # ----------------------------
        balanced_index_dir = os.environ.get(
            "BALANCED_INDEX_DIR",
            str(repo_root / "blind_localization" / "data")
        )
        # Use environment variables if set, otherwise fall back to session-level index files
        balanced_train_index = os.environ.get(
            "BALANCED_TRAIN_INDEX",
            os.path.join(balanced_index_dir, "balanced_index_session_level_train.pkl")
        )
        balanced_val_index = os.environ.get(
            "BALANCED_VAL_INDEX",
            os.path.join(balanced_index_dir, "balanced_index_session_level_val.pkl")
        )

        # Compact data path for fast I/O (passed via config for multinode support)
        compact_data_path = os.environ.get("COMPACT_DATA_PATH", "")

        print("=" * 60)
        print("BALANCED INDEX MODE")
        print(f"  Train index: {balanced_train_index}")
        print(f"  Val index: {balanced_val_index}")
        print(f"  Compact data: {compact_data_path or '(not set)'}")
        print("=" * 60)

        param_space = {
            "data": "Allen",
            "balanced_train_index": balanced_train_index,
            "balanced_val_index": balanced_val_index,
            "compact_data_path": compact_data_path,  # Pass via config for multinode Ray clusters
            "seed": 42,
            # ssl_epochs is now in tuned_params search space
            **loader_params,
            **tuned_params,
        }

        trainable_fn = ssl_trial_trainable_balanced

    else:
        # ----------------------------
        # SESSION-BASED MODE (original)
        # ----------------------------
        data_loading_path = os.environ.get("DATA_LOADING_PATH", str(repo_root / "data" / "Allen_w2v2" / "Allen"))
        index_cache_dir = os.environ.get("INDEX_CACHE_DIR", str(Path("/tmp") / "w2v2_index_cache"))

        print("=" * 60)
        print("SESSION-BASED MODE")
        print(f"  Data path: {data_loading_path}")
        print(f"  Index cache: {index_cache_dir}")
        print("=" * 60)

        param_space = {
            "data": "Allen",
            "data_loading_path": data_loading_path,
            "index_cache_dir": index_cache_dir,
            "mmap_index": True,
            "seed": 42,
            "session_batch_size": int(os.environ.get("TUNE_SESSION_BATCH_SIZE", "1")),
            "subset_data": float(os.environ.get("TUNE_SUBSET_DATA", "0.1")),
            "val_fraction": float(os.environ.get("TUNE_VAL_FRACTION", "0.1")),
            "ssl_epochs_per_batch": int(os.environ.get("TUNE_EPOCHS_PER_BATCH", "1")),
            "balanced_sampling": os.environ.get("TUNE_BALANCED_SAMPLING", "false").lower() == "true",
            **loader_params,
            **tuned_params,
        }

        trainable_fn = ssl_trial_trainable

    scheduler = ASHAScheduler(
        max_t=50,
        grace_period=3,
        reduction_factor=3,
    )

    search_alg = OptunaSearch()

    num_samples = int(os.environ.get("TUNE_NUM_SAMPLES", "30"))
    gpus_per_trial = float(os.environ.get("TUNE_GPUS_PER_TRIAL", "1"))
    cpus_per_trial = int(os.environ.get("TUNE_CPUS_PER_TRIAL", "4"))

    # WandB configuration
    wandb_project = os.environ.get("WANDB_PROJECT", "lfp2vec_training")
    wandb_entity = os.environ.get("WANDB_ENTITY", "${WANDB_ENTITY}")

    # Run name based on mode (can be overridden via TUNE_RUN_NAME env var)
    default_run_name = "ray_tune_ssl_balanced" if use_balanced_index else "ray_tune_ssl"
    run_name = os.environ.get("TUNE_RUN_NAME", default_run_name)

    tuner = tune.Tuner(
        tune.with_resources(trainable_fn, resources={"cpu": cpus_per_trial, "gpu": gpus_per_trial}),
        tune_config=tune.TuneConfig(
            metric="loss_per_mask",  # Normalized by mask difficulty for fair comparison
            mode="min",
            num_samples=num_samples,
            scheduler=scheduler,
            search_alg=search_alg,
        ),
        run_config=ray.air.RunConfig(
            name=run_name,
            storage_path=out_dir,
            callbacks=[
                SafeWandbLoggerCallback(
                    project=wandb_project,
                    entity=wandb_entity,
                    group=run_name,
                    log_config=True,
                    save_checkpoints=False,
                )
            ],
        ),
        param_space=param_space,
    )

    results = tuner.fit()
    best = results.get_best_result(metric="loss_per_mask", mode="min")
    print("\n===== BEST CONFIG =====")
    print(json.dumps(best.config, indent=2))
    print("best loss_per_mask:", best.metrics.get("loss_per_mask"))
    print("best val_loss:", best.metrics.get("val_loss"))
    print("best mask_factor:", best.metrics.get("mask_factor"))
    print("best train_loss:", best.metrics.get("train_loss"))


if __name__ == "__main__":
    main()
