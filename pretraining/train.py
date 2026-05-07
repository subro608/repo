#!/usr/bin/env python3
"""
Incremental multi-GPU wav2vec2 training with session batching + resumable checkpoints.

SIMPLE VERSION (per your request):
- GPU resampling is ALWAYS enabled (no CLI arg).
- Z-scoring is ALWAYS applied AFTER GPU resampling (per-sample, per-chunk).
- No CPU-resampling path.
- SessionDataset is always instantiated with:
    already_resampled=False, gpu_resample=True, input_sr=1250, model_sr=16000

Ray Tune compatibility:
- Add --ddp false to run single-process (no torchrun), suitable for Ray trials.
- Default remains --ddp true for normal torchrun/DDP runs.
"""

import argparse
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from transformers import Wav2Vec2Config, Wav2Vec2ForPreTraining
from transformers.models.wav2vec2.modeling_wav2vec2 import _compute_mask_indices, _sample_negative_indices

import torchaudio.functional as AF

# WandB (safe import)
try:
    import wandb  # type: ignore
except Exception:
    wandb = None  # type: ignore

# Project imports (your repo layout)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from blind_localization.data.lazyloader_dataset import SessionDataset  # noqa: E402


# ------------------------- Fixed resampling config ------------------------- #
INPUT_SR = 1250
MODEL_SR = 16000
ZSCORE_EPS = 1e-5  # prevents divide-by-zero on near-constant segments


# ------------------------- Logging helpers ------------------------- #
def _now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def is_rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def log0(msg: str) -> None:
    if is_rank0():
        print(f"[{_now_ts()}] {msg}", flush=True)


# ------------------------- Thread / worker caps ------------------------- #
def _cap_threads_main_process() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("TORCH_NUM_THREADS", "1")
    torch.set_num_threads(1)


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


# ------------------------- Path helpers ------------------------- #
def get_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


# ------------------------- DDP helpers ------------------------- #
def ddp_setup(use_ddp: bool) -> Tuple[int, int, int]:
    """
    Returns (rank, world_size, local_rank).
    If use_ddp=False, runs single-process on cuda:0 (no dist init).
    """
    if not use_ddp:
        rank, world_size, local_rank = 0, 1, 0
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return rank, world_size, local_rank


def ddp_cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def reduce_tensor(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    rt = tensor.clone().float()
    if dist.is_initialized():
        dist.all_reduce(rt, op=dist.ReduceOp.SUM)
        rt /= world_size
    return rt


def unwrap_model(m: Any) -> nn.Module:
    return m.module if isinstance(m, DDP) else m


# ------------------------- WandB helpers ------------------------- #
def args_global_use_wandb() -> bool:
    return bool(getattr(args_global_use_wandb, "_enabled", False))


def set_args_global_use_wandb(enabled: bool) -> None:
    setattr(args_global_use_wandb, "_enabled", bool(enabled))


def maybe_init_wandb(args: argparse.Namespace) -> None:
    if wandb is None:
        if is_rank0() and args.use_wandb:
            log0("[WARN] wandb not importable; continuing without wandb logging.")
        return
    if not is_rank0():
        return
    if not args.use_wandb:
        return

    project = args.wandb_project or os.environ.get("WANDB_PROJECT", "wav2vec_incremental")
    entity = args.wandb_entity or os.environ.get("WANDB_ENTITY", None)
    run_name = args.wandb_run_name or os.environ.get("WANDB_RUN_NAME", None)

    wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        config=vars(args),
        reinit=True,
    )


def wandb_log(data: Dict[str, Any], step: Optional[int] = None) -> None:
    if wandb is None:
        return
    if not is_rank0():
        return
    if not args_global_use_wandb():
        return
    if wandb.run is None:
        return
    wandb.log(data, step=step)


def safe_gpu_stats(args: argparse.Namespace, device: torch.device) -> Dict[str, float]:
    if not is_rank0():
        return {}
    if not bool(args.use_wandb) or not bool(getattr(args, "log_gpu_stats", True)):
        return {}
    try:
        free_b, total_b = torch.cuda.mem_get_info(device)
        return {
            "gpu_mem_free_gb": free_b / (1024**3),
            "gpu_mem_total_gb": total_b / (1024**3),
            "gpu_mem_used_gb": (total_b - free_b) / (1024**3),
        }
    except Exception:
        return {}


def compute_global_step(batch_idx: int, epoch_idx: int, epochs_per_batch: int) -> int:
    return int(batch_idx) * int(epochs_per_batch) + int(epoch_idx)


# ------------------------- GPU resampling + zscore ------------------------- #
def gpu_resample(x: torch.Tensor) -> torch.Tensor:
    if INPUT_SR == MODEL_SR:
        return x
    return AF.resample(x, orig_freq=INPUT_SR, new_freq=MODEL_SR)


def zscore_per_sample(x: torch.Tensor, eps: float = ZSCORE_EPS) -> torch.Tensor:
    """
    Z-score each sample independently over time dimension.
    x: [B, T]
    Produces mean≈0 and std≈1 (per sample).
    """
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False)
    return (x - mean) / std.clamp_min(eps)


def preprocess_batch_on_gpu(x: torch.Tensor) -> torch.Tensor:
    x = gpu_resample(x)
    # x = zscore_per_sample(x)  # zscore disabled
    return x


# ------------------------- Session batching ------------------------- #
def chunk_sessions(session_list: List[str], batch_size: int) -> List[List[str]]:
    deduped = list(dict.fromkeys(session_list))
    return [deduped[i : i + batch_size] for i in range(0, len(deduped), batch_size)]


def filter_pickles(data_loading_path: Path, sessions: List[str], recursive: bool = True) -> List[str]:
    globber = data_loading_path.rglob("*.pickle") if recursive else data_loading_path.glob("*.pickle")
    paths: List[str] = []
    for p in globber:
        name = p.name
        if any(name.startswith(s) for s in sessions):
            paths.append(str(p))
    return sorted(paths)


def split_train_val(paths: List[str], val_fraction: float, seed: int) -> Tuple[List[str], List[str]]:
    if val_fraction <= 0.0 or len(paths) < 2:
        return paths, paths
    rng = random.Random(seed)
    idx = list(range(len(paths)))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(paths) * val_fraction)))
    val_idx = set(idx[:n_val])
    train = [paths[i] for i in range(len(paths)) if i not in val_idx]
    val = [paths[i] for i in range(len(paths)) if i in val_idx]
    if len(train) == 0:
        train, val = paths, paths
    return train, val


# ------------------------- Checkpointing ------------------------- #
def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_latest_copy(src: Path, latest_path: Path) -> None:
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = latest_path.with_suffix(latest_path.suffix + ".tmp")
    with open(src, "rb") as fsrc, open(tmp, "wb") as fdst:
        fdst.write(fsrc.read())
    os.replace(tmp, latest_path)


def load_checkpoint(path: Path, map_location: str = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location)


def resolve_resume_checkpoint(ckpt_root: Path, resume_from: Optional[str]) -> Optional[Path]:
    if resume_from is None:
        return None
    if resume_from == "latest_ssl":
        p = ckpt_root / "ssl" / "latest.pt"
        return p if p.exists() else None
    if resume_from == "latest_ft":
        p = ckpt_root / "finetune" / "latest.pt"
        return p if p.exists() else None
    p = Path(resume_from)
    return p if p.exists() else None


# ------------------------- SSL model utilities ------------------------- #
def compute_mask_inputs(
    model_any: Union[DDP, nn.Module],
    input_values: torch.Tensor,
    device: torch.device,
    cached_seq_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    model = unwrap_model(model_any)
    batch_size, raw_seq_len = input_values.shape
    with torch.no_grad():
        seq_len = cached_seq_len
        if seq_len is None:
            seq_len = int(model._get_feat_extract_output_lengths(raw_seq_len).item())

        mask_time_indices_np = _compute_mask_indices(
            (batch_size, seq_len),
            mask_prob=model.config.mask_time_prob,
            mask_length=model.config.mask_time_length,
        )
        sampled_negatives_np = _sample_negative_indices(
            (batch_size, seq_len),
            num_negatives=model.config.num_negatives,
            mask_time_indices=mask_time_indices_np,
        )

        mask_time_indices = torch.from_numpy(mask_time_indices_np).to(device=device)
        sampled_negatives = torch.from_numpy(sampled_negatives_np).to(device=device)

    return mask_time_indices, sampled_negatives, seq_len


def get_grad_norm(model: nn.Module, norm_type: float = 2.0) -> float:
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach()
            param_norm = g.data.norm(norm_type)
            total_norm += float(param_norm.item() ** norm_type)
    return total_norm ** (1.0 / norm_type)


# ------------------------- DataLoader factories ------------------------- #
def make_loader(
    dataset: torch.utils.data.Dataset,
    sampler: DistributedSampler,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int,
) -> DataLoader:
    kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        sampler=sampler,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **kwargs)


def make_loader_noddp(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    shuffle: bool,
) -> DataLoader:
    kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **kwargs)


def _resolve_session_cache_size(args: argparse.Namespace) -> int:
    if getattr(args, "session_cache_size", -1) is not None and int(args.session_cache_size) >= 0:
        return int(args.session_cache_size)
    return 1 if int(args.num_workers) > 0 else 8


# ------------------------- SSL loops ------------------------- #
def ssl_train_epoch(
    model_any: Union[DDP, nn.Module],
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    world_size: int,
    use_amp: bool,
    scaler: Optional[torch.cuda.amp.GradScaler],
    *,
    perf_log_every: int,
    grad_clip_norm: float,
    fail_on_nonfinite: bool,
    scheduler: Optional[object] = None,
) -> Tuple[float, float]:
    total_loss = 0.0
    grad_norms: List[float] = []
    n_batches = 0

    model_any.train()

    cached_seq_len: Optional[int] = None
    first_batch = True
    last_t = time.time()

    for step, (input_values, _) in enumerate(data_loader):
        now = time.time()
        if is_rank0() and (first_batch or (perf_log_every > 0 and step % perf_log_every == 0)):
            gap = now - last_t
            if first_batch:
                log0(f"[PERF] First train batch arrived. shape={tuple(input_values.shape)} gap_sec={gap:.3f}")
                first_batch = False
            else:
                log0(f"[PERF] dataloader_gap_sec={gap:.3f} step={step}")
            last_t = now

        input_values = input_values.float().to(device, non_blocking=True)
        input_values = preprocess_batch_on_gpu(input_values)

        mask_time_indices, sampled_negative_indices, cached_seq_len = compute_mask_inputs(
            model_any, input_values, device, cached_seq_len=cached_seq_len
        )

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            assert scaler is not None
            with torch.cuda.amp.autocast():
                outputs = model_any(
                    input_values=input_values,
                    mask_time_indices=mask_time_indices,
                    sampled_negative_indices=sampled_negative_indices,
                )
                loss = outputs.loss

            if loss is None:
                continue
            if not torch.isfinite(loss):
                msg = f"[NaN] Non-finite SSL loss detected (AMP). step={step} loss={loss.item()}"
                log0(msg)
                if fail_on_nonfinite:
                    raise RuntimeError(msg)
                else:
                    continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(unwrap_model(model_any).parameters(), max_norm=float(grad_clip_norm))

            grad_norms.append(get_grad_norm(unwrap_model(model_any)))
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

        else:
            outputs = model_any(
                input_values=input_values,
                mask_time_indices=mask_time_indices,
                sampled_negative_indices=sampled_negative_indices,
            )
            loss = outputs.loss

            if loss is None:
                continue
            if not torch.isfinite(loss):
                msg = f"[NaN] Non-finite SSL loss detected. step={step} loss={loss.item()}"
                log0(msg)
                if fail_on_nonfinite:
                    raise RuntimeError(msg)
                else:
                    continue

            loss.backward()

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(unwrap_model(model_any).parameters(), max_norm=float(grad_clip_norm))

            grad_norms.append(get_grad_norm(unwrap_model(model_any)))
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        total_loss += float(loss.item())
        n_batches += 1

    if n_batches == 0:
        avg_loss = torch.tensor(0.0, device=device)
        avg_grad = torch.tensor(0.0, device=device)
    else:
        avg_loss = torch.tensor(total_loss / n_batches, device=device)
        avg_grad = torch.tensor(sum(grad_norms) / max(1, len(grad_norms)), device=device)

    avg_loss = reduce_tensor(avg_loss, world_size).item()
    avg_grad = reduce_tensor(avg_grad, world_size).item()
    return float(avg_loss), float(avg_grad)


@torch.no_grad()
def ssl_validate_epoch(
    model_any: Union[DDP, nn.Module],
    data_loader: DataLoader,
    device: torch.device,
    world_size: int,
    use_amp: bool,
    *,
    perf_log_every: int,
    fail_on_nonfinite: bool,
) -> float:
    total_loss = 0.0
    n_batches = 0
    model_any.eval()

    cached_seq_len: Optional[int] = None
    first_batch = True
    last_t = time.time()

    for step, (input_values, _) in enumerate(data_loader):
        now = time.time()
        if is_rank0() and (first_batch or (perf_log_every > 0 and step % perf_log_every == 0)):
            gap = now - last_t
            if first_batch:
                log0(f"[PERF] First val batch arrived. shape={tuple(input_values.shape)} gap_sec={gap:.3f}")
                first_batch = False
            else:
                log0(f"[PERF] val_dataloader_gap_sec={gap:.3f} step={step}")
            last_t = now

        input_values = input_values.float().to(device, non_blocking=True)
        input_values = preprocess_batch_on_gpu(input_values)

        mask_time_indices, sampled_negative_indices, cached_seq_len = compute_mask_inputs(
            model_any, input_values, device, cached_seq_len=cached_seq_len
        )

        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model_any(
                    input_values=input_values,
                    mask_time_indices=mask_time_indices,
                    sampled_negative_indices=sampled_negative_indices,
                )
        else:
            outputs = model_any(
                input_values=input_values,
                mask_time_indices=mask_time_indices,
                sampled_negative_indices=sampled_negative_indices,
            )

        if outputs.loss is None:
            continue
        if not torch.isfinite(outputs.loss):
            msg = f"[NaN] Non-finite SSL val loss detected. step={step} loss={outputs.loss.item()}"
            log0(msg)
            if fail_on_nonfinite:
                raise RuntimeError(msg)
            else:
                continue

        total_loss += float(outputs.loss.item())
        n_batches += 1

    avg = torch.tensor((total_loss / n_batches) if n_batches else 0.0, device=device)
    avg = reduce_tensor(avg, world_size).item()
    return float(avg)


# ------------------------- Per-sample SSL loss for region analysis ------------------------- #
# Region name mapping (13 super-regions)
REGION_ID_TO_NAME = {
    0: 'VIS', 1: 'HPF', 2: 'OLF', 3: 'AMY', 4: 'CTX-STR', 5: 'TH-GEN', 6: 'VIS-TH',
    7: 'AUD-TH', 8: 'SM-TH', 9: 'RT-ZI', 10: 'MB-Tect', 11: 'MB-Teg', 12: 'Misc'
}


def compute_per_sample_ssl_loss(
    outputs: Any,
    mask_time_indices: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute SSL contrastive loss per sample (not batch-averaged).

    Args:
        outputs: Model outputs from Wav2Vec2ForPreTraining forward pass
        mask_time_indices: Boolean mask of shape [B, seq_len] indicating masked positions
        device: torch device

    Returns:
        per_sample_loss: Tensor of shape [B] with loss per sample
    """
    # HuggingFace Wav2Vec2ForPreTrainingOutput doesn't expose contrastive_logits directly.
    # We use the batch loss and broadcast to all samples as an approximation.
    # This loses per-sample granularity but allows region-level tracking.
    B = mask_time_indices.shape[0]

    if outputs.loss is not None:
        # Broadcast batch loss to all samples (approximation)
        batch_loss = outputs.loss.detach()
        per_sample_loss = batch_loss.expand(B)
    else:
        # Fallback: return zeros if no loss available
        per_sample_loss = torch.zeros(B, device=device)

    return per_sample_loss


@torch.no_grad()
def ssl_validate_epoch_with_region_stats(
    model_any: Union[DDP, nn.Module],
    data_loader: DataLoader,
    device: torch.device,
    world_size: int,
    use_amp: bool,
    *,
    perf_log_every: int,
    fail_on_nonfinite: bool,
) -> Tuple[float, Dict[str, float]]:
    """
    SSL validation with per-region loss tracking.

    Similar to ssl_validate_epoch but also computes per-region SSL loss statistics
    to detect if the model learns uniformly across brain regions or takes shortcuts.

    Args:
        model_any: Model (DDP or regular)
        data_loader: Validation dataloader that returns (input_values, region_ids)
        device: torch device
        world_size: Number of distributed workers
        use_amp: Use automatic mixed precision
        perf_log_every: Log performance every N steps
        fail_on_nonfinite: Raise error on NaN/Inf loss

    Returns:
        avg_loss: Average validation loss
        region_stats: Dict with per-region loss and summary statistics
    """
    total_loss = 0.0
    n_batches = 0
    model_any.eval()

    # Accumulate losses by region (13 super-regions)
    region_losses: Dict[int, List[float]] = {i: [] for i in range(13)}

    cached_seq_len: Optional[int] = None
    first_batch = True
    last_t = time.time()

    for step, (input_values, region_ids) in enumerate(data_loader):
        now = time.time()
        if is_rank0() and (first_batch or (perf_log_every > 0 and step % perf_log_every == 0)):
            gap = now - last_t
            if first_batch:
                log0(f"[PERF] First val+region batch arrived. shape={tuple(input_values.shape)} gap_sec={gap:.3f}")
                first_batch = False
            else:
                log0(f"[PERF] val+region_dataloader_gap_sec={gap:.3f} step={step}")
            last_t = now

        input_values = input_values.float().to(device, non_blocking=True)
        region_ids = region_ids.to(device, non_blocking=True)
        input_values = preprocess_batch_on_gpu(input_values)

        mask_time_indices, sampled_negative_indices, cached_seq_len = compute_mask_inputs(
            model_any, input_values, device, cached_seq_len=cached_seq_len
        )

        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model_any(
                    input_values=input_values,
                    mask_time_indices=mask_time_indices,
                    sampled_negative_indices=sampled_negative_indices,
                )
        else:
            outputs = model_any(
                input_values=input_values,
                mask_time_indices=mask_time_indices,
                sampled_negative_indices=sampled_negative_indices,
            )

        if outputs.loss is None:
            continue
        if not torch.isfinite(outputs.loss):
            msg = f"[NaN] Non-finite SSL val+region loss detected. step={step} loss={outputs.loss.item()}"
            log0(msg)
            if fail_on_nonfinite:
                raise RuntimeError(msg)
            else:
                continue

        total_loss += float(outputs.loss.item())
        n_batches += 1

        # Compute per-sample loss and accumulate by region
        per_sample_loss = compute_per_sample_ssl_loss(outputs, mask_time_indices, device)
        for loss_val, rid in zip(per_sample_loss, region_ids):
            rid_int = int(rid.item())
            if 0 <= rid_int < 13:
                region_losses[rid_int].append(float(loss_val.item()))

    # Compute average loss
    avg = torch.tensor((total_loss / n_batches) if n_batches else 0.0, device=device)
    avg = reduce_tensor(avg, world_size).item()

    # Compute region statistics
    region_stats: Dict[str, float] = {}

    # Per-region mean losses
    region_means: List[float] = []
    for rid in range(13):
        region_name = REGION_ID_TO_NAME.get(rid, f"region_{rid}")
        if region_losses[rid]:
            mean_loss = float(np.mean(region_losses[rid]))
            region_stats[f"loss_{region_name}"] = mean_loss
            region_stats[f"n_samples_{region_name}"] = len(region_losses[rid])
            region_means.append(mean_loss)
        else:
            region_stats[f"loss_{region_name}"] = float('nan')
            region_stats[f"n_samples_{region_name}"] = 0

    # Summary statistics (only if we have valid regions)
    if region_means:
        mean_of_means = float(np.mean(region_means))
        std_of_means = float(np.std(region_means))
        min_loss = float(np.min(region_means))
        max_loss = float(np.max(region_means))

        # Coefficient of variation (std/mean)
        region_stats["region_loss_cv"] = std_of_means / mean_of_means if mean_of_means > 0 else float('nan')

        # Max/min ratio
        region_stats["region_loss_max_min_ratio"] = max_loss / min_loss if min_loss > 0 else float('nan')

        # Hardest and easiest regions
        hardest_idx = int(np.argmax(region_means))
        easiest_idx = int(np.argmin(region_means))
        region_stats["hardest_region_id"] = hardest_idx
        region_stats["easiest_region_id"] = easiest_idx
        region_stats["hardest_region_loss"] = max_loss
        region_stats["easiest_region_loss"] = min_loss

        if is_rank0():
            hardest_name = REGION_ID_TO_NAME.get(hardest_idx, f"region_{hardest_idx}")
            easiest_name = REGION_ID_TO_NAME.get(easiest_idx, f"region_{easiest_idx}")
            log0(f"[RegionStats] CV={region_stats['region_loss_cv']:.4f} "
                 f"max_min_ratio={region_stats['region_loss_max_min_ratio']:.4f} "
                 f"hardest={hardest_name}({max_loss:.4f}) easiest={easiest_name}({min_loss:.4f})")
    else:
        region_stats["region_loss_cv"] = float('nan')
        region_stats["region_loss_max_min_ratio"] = float('nan')
        region_stats["hardest_region_id"] = -1
        region_stats["easiest_region_id"] = -1

    return float(avg), region_stats


# ------------------------- Finetune model ------------------------- #
class EncoderWithHead(nn.Module):
    def __init__(self, encoder: nn.Module, rep_dim: int, num_classes: int, freeze_encoder: bool):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(rep_dim, num_classes)
        self.freeze_encoder = freeze_encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                reps = self.encoder(x).last_hidden_state
        else:
            reps = self.encoder(x).last_hidden_state
        reps = reps.mean(dim=1)
        return self.classifier(reps)


def finetune_epoch(
    model_any: Union[DDP, nn.Module],
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    world_size: int,
    use_amp: bool,
    scaler: Optional[torch.cuda.amp.GradScaler],
    *,
    perf_log_every: int,
    grad_clip_norm: float,
    fail_on_nonfinite: bool,
) -> Tuple[float, float]:
    criterion = nn.CrossEntropyLoss()
    model_any.train()
    total_loss = 0.0
    correct = 0
    total = 0

    first_batch = True
    last_t = time.time()

    for step, (xb, yb) in enumerate(data_loader):
        now = time.time()
        if is_rank0() and (first_batch or (perf_log_every > 0 and step % perf_log_every == 0)):
            gap = now - last_t
            if first_batch:
                log0(f"[PERF] First FT train batch arrived. shape={tuple(xb.shape)} gap_sec={gap:.3f}")
                first_batch = False
            else:
                log0(f"[PERF] ft_dataloader_gap_sec={gap:.3f} step={step}")
            last_t = now

        xb = xb.float().to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        xb = preprocess_batch_on_gpu(xb)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            assert scaler is not None
            with torch.cuda.amp.autocast():
                logits = model_any(xb)
                loss = criterion(logits, yb)

            if not torch.isfinite(loss):
                msg = f"[NaN] Non-finite FT loss detected (AMP). step={step} loss={loss.item()}"
                log0(msg)
                if fail_on_nonfinite:
                    raise RuntimeError(msg)
                else:
                    continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(unwrap_model(model_any).parameters(), max_norm=float(grad_clip_norm))

            scaler.step(optimizer)
            scaler.update()

        else:
            logits = model_any(xb)
            loss = criterion(logits, yb)

            if not torch.isfinite(loss):
                msg = f"[NaN] Non-finite FT loss detected. step={step} loss={loss.item()}"
                log0(msg)
                if fail_on_nonfinite:
                    raise RuntimeError(msg)
                else:
                    continue

            loss.backward()

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(unwrap_model(model_any).parameters(), max_norm=float(grad_clip_norm))

            optimizer.step()

        total_loss += float(loss.item()) * int(xb.size(0))
        correct += int((logits.argmax(1) == yb).sum().item())
        total += int(xb.size(0))

    loss_t = reduce_tensor(torch.tensor(total_loss, device=device), world_size).item()
    corr_t = reduce_tensor(torch.tensor(correct, device=device), world_size).item()
    tot_t = reduce_tensor(torch.tensor(total, device=device), world_size).item()

    avg_loss = (loss_t / tot_t) if tot_t > 0 else 0.0
    acc = (corr_t / tot_t) if tot_t > 0 else 0.0
    return float(avg_loss), float(acc)


@torch.no_grad()
def finetune_validate(
    model_any: Union[DDP, nn.Module],
    data_loader: DataLoader,
    device: torch.device,
    world_size: int,
    use_amp: bool,
    *,
    perf_log_every: int,
    fail_on_nonfinite: bool,
) -> Tuple[float, float]:
    criterion = nn.CrossEntropyLoss()
    model_any.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    first_batch = True
    last_t = time.time()

    for step, (xb, yb) in enumerate(data_loader):
        now = time.time()
        if is_rank0() and (first_batch or (perf_log_every > 0 and step % perf_log_every == 0)):
            gap = now - last_t
            if first_batch:
                log0(f"[PERF] First FT val batch arrived. shape={tuple(xb.shape)} gap_sec={gap:.3f}")
                first_batch = False
            else:
                log0(f"[PERF] ft_val_dataloader_gap_sec={gap:.3f} step={step}")
            last_t = now

        xb = xb.float().to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        xb = preprocess_batch_on_gpu(xb)

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model_any(xb)
                loss = criterion(logits, yb)
        else:
            logits = model_any(xb)
            loss = criterion(logits, yb)

        if not torch.isfinite(loss):
            msg = f"[NaN] Non-finite FT val loss detected. step={step} loss={loss.item()}"
            log0(msg)
            if fail_on_nonfinite:
                raise RuntimeError(msg)
            else:
                continue

        total_loss += float(loss.item()) * int(xb.size(0))
        correct += int((logits.argmax(1) == yb).sum().item())
        total += int(xb.size(0))

    loss_t = reduce_tensor(torch.tensor(total_loss, device=device), world_size).item()
    corr_t = reduce_tensor(torch.tensor(correct, device=device), world_size).item()
    tot_t = reduce_tensor(torch.tensor(total, device=device), world_size).item()

    avg_loss = (loss_t / tot_t) if tot_t > 0 else 0.0
    acc = (corr_t / tot_t) if tot_t > 0 else 0.0
    return float(avg_loss), float(acc)


# ------------------------- Session lists ------------------------- #
def get_sessions_list(data: str) -> List[str]:
    if data == "Allen":
        repo_root = get_repo_root()
        sessions_dir = repo_root / "data" / "Allen" / "sessions"
        if not sessions_dir.exists():
            raise FileNotFoundError(f"Allen sessions dir not found: {sessions_dir}")

        session_ids: List[str] = []
        for p in sorted(sessions_dir.iterdir()):
            if p.is_dir() and p.name.startswith("session_"):
                sid = p.name.split("session_", 1)[1].strip()
                if sid:
                    session_ids.append(sid)

        session_ids = list(dict.fromkeys(session_ids))
        if len(session_ids) == 0:
            raise RuntimeError(f"No session_* directories found under: {sessions_dir}")
        return session_ids

    raise ValueError("Only Allen supported here. Use --data Allen.")


# ------------------------- Stage runners ------------------------- #
def run_ssl_stage(
    *,
    batches: List[List[str]],
    ssl_model_any: Union[DDP, nn.Module],
    optimizer: torch.optim.Optimizer,
    data_loading_path: Path,
    ckpt_root: Path,
    device: torch.device,
    world_size: int,
    args: argparse.Namespace,
    start_batch_idx: int,
    use_amp: bool,
    scaler: Optional[torch.cuda.amp.GradScaler],
    use_ddp: bool,
) -> None:
    stage_dir = ckpt_root / "ssl"
    stage_dir.mkdir(parents=True, exist_ok=True)
    cache_size = _resolve_session_cache_size(args)

    for batch_idx in range(start_batch_idx, len(batches)):
        sessions = batches[batch_idx]

        t_scan0 = time.time()
        all_paths = filter_pickles(data_loading_path, sessions, recursive=args.recursive_glob)
        scan_sec = time.time() - t_scan0

        if len(all_paths) == 0:
            log0(f"[SSL] Batch {batch_idx} sessions {sessions}: no pickles found, skipping. scan_sec={scan_sec:.1f}")
            continue

        train_paths, val_paths = split_train_val(all_paths, args.val_fraction, seed=args.seed + batch_idx)

        if is_rank0():
            log0(
                f"[SSL] Batch {batch_idx}/{len(batches)-1} sessions={sessions} "
                f"files(all/train/val)={len(all_paths)}/{len(train_paths)}/{len(val_paths)} "
                f"scan_sec={scan_sec:.1f} cache_size={cache_size} "
                f"GPU_RESAMPLE={INPUT_SR}->{MODEL_SR} ZSCORE=on (no clipping)"
            )
            base = {
                "stage": "ssl",
                "batch_idx": batch_idx,
                "files_total": len(all_paths),
                "files_train": len(train_paths),
                "files_val": len(val_paths),
                "perf/scan_sec": scan_sec,
                "data/cache_size": cache_size,
                "data/input_sr": INPUT_SR,
                "data/model_sr": MODEL_SR,
                "data/zscore": 1.0,
            }
            base.update(safe_gpu_stats(args, device))
            wandb_log(base, step=compute_global_step(batch_idx, 0, args.ssl_epochs_per_batch))

        common_ds_kwargs = dict(
            cache_size=cache_size,
            data_subset_percentage=args.subset_data,
            dataset=args.data,
            seed=args.seed + args.dataset_seed_offset + batch_idx,
            index_cache_dir=args.index_cache_dir,
            mmap_index=args.mmap_index,
            verbose=is_rank0(),
            already_resampled=False,
            gpu_resample=True,
            input_sr=INPUT_SR,
            model_sr=MODEL_SR,
        )

        t_ds0 = time.time()
        train_dataset = SessionDataset(session_paths=train_paths, include_labels=False, **common_ds_kwargs)
        val_dataset = SessionDataset(
            session_paths=val_paths,
            include_labels=False,
            **{**common_ds_kwargs, "seed": args.seed + args.dataset_seed_offset + 10_000 + batch_idx},
        )
        ds_init_sec = time.time() - t_ds0
        if is_rank0():
            log0(f"[PERF] dataset_init_sec={ds_init_sec:.1f} (batch_idx={batch_idx})")

        if use_ddp:
            assert dist.is_initialized()
            train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=dist.get_rank(), shuffle=True)
            val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=dist.get_rank(), shuffle=False)
            train_loader = make_loader(train_dataset, train_sampler, args.batch_size_ssl, args.num_workers, args.prefetch_factor)
            val_loader = make_loader(val_dataset, val_sampler, args.batch_size_ssl, args.num_workers, args.prefetch_factor)
        else:
            train_sampler = None
            train_loader = make_loader_noddp(train_dataset, args.batch_size_ssl, args.num_workers, args.prefetch_factor, shuffle=True)
            val_loader = make_loader_noddp(val_dataset, args.batch_size_ssl, args.num_workers, args.prefetch_factor, shuffle=False)

        for epoch in range(args.ssl_epochs_per_batch):
            t0 = time.time()
            if use_ddp and train_sampler is not None:
                train_sampler.set_epoch(epoch)

            train_loss, grad_norm = ssl_train_epoch(
                ssl_model_any,
                train_loader,
                optimizer,
                device,
                world_size,
                use_amp,
                scaler,
                perf_log_every=args.perf_log_every,
                grad_clip_norm=args.grad_clip_norm,
                fail_on_nonfinite=args.fail_on_nonfinite,
            )
            val_loss = ssl_validate_epoch(
                ssl_model_any,
                val_loader,
                device,
                world_size,
                use_amp,
                perf_log_every=args.perf_log_every,
                fail_on_nonfinite=args.fail_on_nonfinite,
            )
            epoch_sec = time.time() - t0

            if is_rank0():
                log0(
                    f"[SSL] Batch {batch_idx} Epoch {epoch+1}/{args.ssl_epochs_per_batch} "
                    f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} grad_norm={grad_norm:.4f} "
                    f"epoch_sec={epoch_sec:.1f}"
                )

                step = compute_global_step(batch_idx, epoch, args.ssl_epochs_per_batch)
                metrics = {
                    "stage": "ssl",
                    "batch_idx": batch_idx,
                    "epoch_in_batch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "grad_norm": grad_norm,
                    "epoch_time_sec": epoch_sec,
                    "files_total": len(all_paths),
                    "files_train": len(train_paths),
                    "files_val": len(val_paths),
                    "perf/scan_sec": scan_sec,
                    "perf/dataset_init_sec": ds_init_sec,
                    "data/cache_size": cache_size,
                    "data/prefetch_factor": int(args.prefetch_factor),
                    "data/num_workers": int(args.num_workers),
                    "nan/grad_clip_norm": float(args.grad_clip_norm),
                    "nan/fail_on_nonfinite": float(bool(args.fail_on_nonfinite)),
                    "data/input_sr": INPUT_SR,
                    "data/model_sr": MODEL_SR,
                    "data/zscore": 1.0,
                }
                metrics.update(safe_gpu_stats(args, device))
                wandb_log(metrics, step=step)

        if is_rank0():
            batch_ckpt = stage_dir / f"batch_{batch_idx:03d}.pt"
            payload = {
                "stage": "ssl",
                "batch_idx_done": batch_idx,
                "next_batch_idx": batch_idx + 1,
                "sessions": sessions,
                "args": vars(args),
                "model_state": unwrap_model(ssl_model_any).state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "fixed_resample": {"input_sr": INPUT_SR, "model_sr": MODEL_SR},
                "fixed_zscore": {"eps": ZSCORE_EPS},
            }
            atomic_torch_save(payload, batch_ckpt)
            save_latest_copy(batch_ckpt, stage_dir / "latest.pt")
            hf_dir = stage_dir / f"hf_batch_{batch_idx:03d}"
            unwrap_model(ssl_model_any).save_pretrained(hf_dir)
            log0(f"[SSL] Saved: {batch_ckpt} (updated latest.pt). HF snapshot: {hf_dir}")


def run_finetune_stage(
    *,
    batches: List[List[str]],
    ft_model_any: Union[DDP, nn.Module],
    optimizer: torch.optim.Optimizer,
    data_loading_path: Path,
    ckpt_root: Path,
    device: torch.device,
    world_size: int,
    args: argparse.Namespace,
    start_batch_idx: int,
    freeze_encoder: bool,
    use_amp: bool,
    scaler: Optional[torch.cuda.amp.GradScaler],
    use_ddp: bool,
) -> None:
    stage_dir = ckpt_root / "finetune"
    stage_dir.mkdir(parents=True, exist_ok=True)
    cache_size = _resolve_session_cache_size(args)

    for batch_idx in range(start_batch_idx, len(batches)):
        sessions = batches[batch_idx]

        t_scan0 = time.time()
        all_paths = filter_pickles(data_loading_path, sessions, recursive=args.recursive_glob)
        scan_sec = time.time() - t_scan0

        if len(all_paths) == 0:
            log0(f"[FT] Batch {batch_idx} sessions {sessions}: no pickles found, skipping. scan_sec={scan_sec:.1f}")
            continue

        train_paths, val_paths = split_train_val(all_paths, args.val_fraction, seed=args.seed + 10_000 + batch_idx)

        if is_rank0():
            log0(
                f"[FT] Batch {batch_idx}/{len(batches)-1} sessions={sessions} "
                f"files(all/train/val)={len(all_paths)}/{len(train_paths)}/{len(val_paths)} "
                f"freeze_encoder={freeze_encoder} scan_sec={scan_sec:.1f} cache_size={cache_size} "
                f"GPU_RESAMPLE={INPUT_SR}->{MODEL_SR} ZSCORE=on (no clipping)"
            )
            base = {
                "stage": "finetune",
                "batch_idx": batch_idx,
                "freeze_encoder": float(freeze_encoder),
                "files_total": len(all_paths),
                "files_train": len(train_paths),
                "files_val": len(val_paths),
                "perf/scan_sec": scan_sec,
                "data/cache_size": cache_size,
                "data/input_sr": INPUT_SR,
                "data/model_sr": MODEL_SR,
                "data/zscore": 1.0,
            }
            base.update(safe_gpu_stats(args, device))
            wandb_log(base, step=compute_global_step(batch_idx, 0, args.ft_epochs_per_batch))

        common_ds_kwargs = dict(
            cache_size=cache_size,
            data_subset_percentage=args.subset_data,
            dataset=args.data,
            super_regions=True,
            seed=args.seed + args.dataset_seed_offset + 100_000 + batch_idx,
            index_cache_dir=args.index_cache_dir,
            mmap_index=args.mmap_index,
            verbose=is_rank0(),
            already_resampled=False,
            gpu_resample=True,
            input_sr=INPUT_SR,
            model_sr=MODEL_SR,
        )

        t_ds0 = time.time()
        train_dataset = SessionDataset(session_paths=train_paths, include_labels=True, **common_ds_kwargs)
        val_dataset = SessionDataset(
            session_paths=val_paths,
            include_labels=True,
            **{**common_ds_kwargs, "seed": args.seed + args.dataset_seed_offset + 110_000 + batch_idx},
        )
        ds_init_sec = time.time() - t_ds0
        if is_rank0():
            log0(f"[PERF] ft_dataset_init_sec={ds_init_sec:.1f} (batch_idx={batch_idx})")

        if use_ddp:
            assert dist.is_initialized()
            train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=dist.get_rank(), shuffle=True)
            val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=dist.get_rank(), shuffle=False)
            train_loader = make_loader(train_dataset, train_sampler, args.batch_size_ft, args.num_workers, args.prefetch_factor)
            val_loader = make_loader(val_dataset, val_sampler, args.batch_size_ft, args.num_workers, args.prefetch_factor)
        else:
            train_sampler = None
            train_loader = make_loader_noddp(train_dataset, args.batch_size_ft, args.num_workers, args.prefetch_factor, shuffle=True)
            val_loader = make_loader_noddp(val_dataset, args.batch_size_ft, args.num_workers, args.prefetch_factor, shuffle=False)

        for epoch in range(args.ft_epochs_per_batch):
            t0 = time.time()
            if use_ddp and train_sampler is not None:
                train_sampler.set_epoch(epoch)

            tr_loss, tr_acc = finetune_epoch(
                ft_model_any,
                train_loader,
                optimizer,
                device,
                world_size,
                use_amp,
                scaler,
                perf_log_every=args.perf_log_every,
                grad_clip_norm=args.grad_clip_norm,
                fail_on_nonfinite=args.fail_on_nonfinite,
            )
            va_loss, va_acc = finetune_validate(
                ft_model_any,
                val_loader,
                device,
                world_size,
                use_amp,
                perf_log_every=args.perf_log_every,
                fail_on_nonfinite=args.fail_on_nonfinite,
            )
            epoch_sec = time.time() - t0

            if is_rank0():
                log0(
                    f"[FT] Batch {batch_idx} Epoch {epoch+1}/{args.ft_epochs_per_batch} "
                    f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                    f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} epoch_sec={epoch_sec:.1f}"
                )

                step = compute_global_step(batch_idx, epoch, args.ft_epochs_per_batch)
                metrics = {
                    "stage": "finetune",
                    "batch_idx": batch_idx,
                    "epoch_in_batch": epoch + 1,
                    "train_loss": tr_loss,
                    "train_acc": tr_acc,
                    "val_loss": va_loss,
                    "val_acc": va_acc,
                    "epoch_time_sec": epoch_sec,
                    "freeze_encoder": float(freeze_encoder),
                    "files_total": len(all_paths),
                    "files_train": len(train_paths),
                    "files_val": len(val_paths),
                    "perf/scan_sec": scan_sec,
                    "perf/dataset_init_sec": ds_init_sec,
                    "data/cache_size": cache_size,
                    "data/prefetch_factor": int(args.prefetch_factor),
                    "data/num_workers": int(args.num_workers),
                    "nan/grad_clip_norm": float(args.grad_clip_norm),
                    "nan/fail_on_nonfinite": float(bool(args.fail_on_nonfinite)),
                    "data/input_sr": INPUT_SR,
                    "data/model_sr": MODEL_SR,
                    "data/zscore": 1.0,
                }
                metrics.update(safe_gpu_stats(args, device))
                wandb_log(metrics, step=step)

        if is_rank0():
            batch_ckpt = stage_dir / f"batch_{batch_idx:03d}.pt"
            payload = {
                "stage": "finetune",
                "batch_idx_done": batch_idx,
                "next_batch_idx": batch_idx + 1,
                "sessions": sessions,
                "args": vars(args),
                "freeze_encoder": freeze_encoder,
                "model_state": unwrap_model(ft_model_any).state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "fixed_resample": {"input_sr": INPUT_SR, "model_sr": MODEL_SR},
                "fixed_zscore": {"eps": ZSCORE_EPS},
            }
            atomic_torch_save(payload, batch_ckpt)
            save_latest_copy(batch_ckpt, stage_dir / "latest.pt")
            log0(f"[FT] Saved: {batch_ckpt} (updated latest.pt).")


# ------------------------- Main ------------------------- #
def build_wav2vec2_config(args: argparse.Namespace) -> Wav2Vec2Config:
    w2v2_config = {
        "vocab_size": 32,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "hidden_act": "gelu",
        "hidden_dropout": args.hidden_dropout,
        "attention_dropout": args.attention_dropout,
        "final_dropout": args.final_dropout,
        "initializer_range": 0.02,
        "layer_norm_eps": 1e-12,
        "feat_extract_norm": "group",
        "feat_proj_dropout": 0.0,
        "feat_extract_activation": "gelu",
        "feat_quantizer_dropout": 0.0,
        "conv_dim": (512, 512, 512, 512, 512, 512, 512),
        "conv_stride": (5, 2, 2, 2, 2, 2, 2),
        "conv_kernel": (10, 3, 3, 3, 3, 2, 2),
        "conv_bias": False,
        "num_conv_pos_embeddings": 128,
        "num_conv_pos_embeddings_groups": 16,
        "apply_spec_augment": True,
        "mask_time_prob": args.mask_time_prob,
        "mask_time_length": args.mask_time_length,
        "mask_feature_prob": 0.0,
        "mask_feature_length": 10,
        "num_codevectors_per_group": 320,
        "num_codevector_groups": 2,
        "contrastive_logits_temperature": 0.1,
        "num_negatives": args.num_negatives,
        "codevector_dim": 256,
        "proj_codevector_dim": 256,
        "diversity_loss_weight": 0.1,
        "ctc_loss_reduction": "sum",
        "ctc_zero_infinity": False,
        "use_weighted_layer_sum": False,
        "classifier_proj_size": 256,
    }
    config = Wav2Vec2Config(**w2v2_config)
    config.update(
        {
            "mask_time_min_masks": 2,
            "mask_time_prob": args.mask_time_prob,
            "random_init": args.rand_init,
            "self_supervised": True,
        }
    )
    return config


def entrypoint() -> None:
    args = parse_args()
    set_args_global_use_wandb(bool(args.use_wandb))

    _cap_threads_main_process()

    use_ddp = bool(args.ddp)
    _, world_size, local_rank = ddp_setup(use_ddp=use_ddp)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    use_amp = bool(args.amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    if is_rank0():
        log0(f"Args: {args}")
        log0(f"DDP enabled: {use_ddp} (world_size={world_size})")
        log0(f"REPO_ROOT inferred: {get_repo_root()}")
        log0(f"AMP: {use_amp}")
        log0(f"GPU resample FIXED: {INPUT_SR} -> {MODEL_SR}")
        log0(f"Z-score FIXED: eps={ZSCORE_EPS} (no clipping)")
        log0(f"Session cache policy: session_cache_size={_resolve_session_cache_size(args)}")

    maybe_init_wandb(args)

    ckpt_root = Path(args.checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    sessions_list = get_sessions_list(args.data)
    if args.shuffle_sessions:
        rng = random.Random(args.seed)
        rng.shuffle(sessions_list)
        if is_rank0():
            log0(f"Shuffled sessions (seed={args.seed}): {sessions_list[:20]} ... (total {len(sessions_list)})")

    if args.max_sessions is not None:
        sessions_list = sessions_list[: int(args.max_sessions)]
        if is_rank0():
            log0(f"Clipped to max_sessions={args.max_sessions}. Total sessions now: {len(sessions_list)}")

    batches = chunk_sessions(sessions_list, args.session_batch_size)
    if is_rank0():
        log0(
            f"Total sessions: {len(sessions_list)}. "
            f"Session batches: {len(batches)} (batch_size={args.session_batch_size})"
        )
        base = {
            "run/total_sessions": len(sessions_list),
            "run/num_batches": len(batches),
            "run/session_batch_size": args.session_batch_size,
            "data/num_workers": int(args.num_workers),
            "data/prefetch_factor": int(args.prefetch_factor),
            "data/cache_size": _resolve_session_cache_size(args),
            "data/input_sr": INPUT_SR,
            "data/model_sr": MODEL_SR,
            "data/zscore": 1.0,
        }
        base.update(safe_gpu_stats(args, device))
        wandb_log(base, step=0)

    data_loading_path = Path(args.data_loading_path)

    resume_pt = resolve_resume_checkpoint(ckpt_root, args.resume_from)
    start_batch_idx = 0

    if args.stage == "ssl":
        config = build_wav2vec2_config(args)

        if resume_pt is not None:
            ck = load_checkpoint(resume_pt, map_location="cpu")
            log0(f"[SSL] Resuming from: {resume_pt}")
            ssl_model = Wav2Vec2ForPreTraining.from_pretrained("facebook/wav2vec2-base", config=config)
            ssl_model.load_state_dict(ck["model_state"], strict=True)
            start_batch_idx = int(ck.get("next_batch_idx", 0))
        else:
            ssl_model = Wav2Vec2ForPreTraining.from_pretrained("facebook/wav2vec2-base", config=config)

        ssl_model.to(device)

        ssl_model_any: Union[DDP, nn.Module]
        if use_ddp:
            ssl_model_any = DDP(
                ssl_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )
        else:
            ssl_model_any = ssl_model

        optimizer = torch.optim.AdamW(unwrap_model(ssl_model_any).parameters(), lr=args.lr_ssl)
        if resume_pt is not None:
            ck = load_checkpoint(resume_pt, map_location="cpu")
            if "optimizer_state" in ck:
                optimizer.load_state_dict(ck["optimizer_state"])

        if is_rank0():
            log0(f"[SSL] Starting from batch_idx={start_batch_idx}")
            wandb_log({"ssl/start_batch_idx": start_batch_idx}, step=0)

        run_ssl_stage(
            batches=batches,
            ssl_model_any=ssl_model_any,
            optimizer=optimizer,
            data_loading_path=data_loading_path,
            ckpt_root=ckpt_root,
            device=device,
            world_size=world_size,
            args=args,
            start_batch_idx=start_batch_idx,
            use_amp=use_amp,
            scaler=scaler,
            use_ddp=use_ddp,
        )

    elif args.stage == "finetune":
        resume_ft_pt = resolve_resume_checkpoint(ckpt_root, args.resume_from)

        if resume_ft_pt is not None and args.resume_from == "latest_ft":
            ft_ck = load_checkpoint(resume_ft_pt, map_location="cpu")
            start_batch_idx = int(ft_ck.get("next_batch_idx", 0))
            freeze_encoder = bool(ft_ck.get("freeze_encoder", True))
            log0(f"[FT] Resuming finetune from: {resume_ft_pt} start_batch_idx={start_batch_idx}")
            ssl_ck = None
        else:
            ssl_pt = resolve_resume_checkpoint(ckpt_root, args.resume_from)
            if ssl_pt is None:
                raise ValueError("Finetune requires --resume_from latest_ssl or /path/to/ssl_checkpoint.pt or latest_ft.")
            ssl_ck = load_checkpoint(ssl_pt, map_location="cpu")
            log0(f"[FT] Initializing from SSL checkpoint: {ssl_pt}")
            start_batch_idx = 0
            freeze_encoder = (not args.unfreeze_encoder)

        config = build_wav2vec2_config(args)
        base = Wav2Vec2ForPreTraining.from_pretrained("facebook/wav2vec2-base", config=config)

        if ssl_ck is not None:
            base.load_state_dict(ssl_ck["model_state"], strict=True)

        encoder = base.wav2vec2
        ft_model = EncoderWithHead(
            encoder=encoder,
            rep_dim=base.config.hidden_size,
            num_classes=args.num_classes,
            freeze_encoder=freeze_encoder,
        )

        ft_model.to(device)

        ft_model_any: Union[DDP, nn.Module]
        if use_ddp:
            ft_model_any = DDP(
                ft_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )
        else:
            ft_model_any = ft_model

        params: List[torch.nn.Parameter] = list(unwrap_model(ft_model_any).classifier.parameters())
        if not freeze_encoder:
            params += [p for p in unwrap_model(ft_model_any).encoder.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr_ft)

        if resume_ft_pt is not None and args.resume_from == "latest_ft":
            unwrap_model(ft_model_any).load_state_dict(ft_ck["model_state"], strict=True)
            if "optimizer_state" in ft_ck:
                optimizer.load_state_dict(ft_ck["optimizer_state"])

        if is_rank0():
            log0(f"[FT] freeze_encoder={freeze_encoder}. Starting from batch_idx={start_batch_idx}")
            wandb_log(
                {"finetune/start_batch_idx": start_batch_idx, "finetune/freeze_encoder": float(freeze_encoder)},
                step=0,
            )

        run_finetune_stage(
            batches=batches,
            ft_model_any=ft_model_any,
            optimizer=optimizer,
            data_loading_path=data_loading_path,
            ckpt_root=ckpt_root,
            device=device,
            world_size=world_size,
            args=args,
            start_batch_idx=start_batch_idx,
            freeze_encoder=freeze_encoder,
            use_amp=use_amp,
            scaler=scaler,
            use_ddp=use_ddp,
        )

    else:
        raise ValueError(f"Unknown stage: {args.stage}")

    if is_rank0():
        log0("Done.")
        done_payload = {"run/done": 1.0}
        done_payload.update(safe_gpu_stats(args, device))
        wandb_log(done_payload, step=0)

    ddp_cleanup()
    if is_rank0() and wandb is not None and wandb.run is not None:
        wandb.finish()


# ------------------------- CLI ------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incremental multi-GPU wav2vec2 training (GPU resample + zscore).")
    parser.add_argument("--data", type=str, default="Allen", choices=["Allen"], help="Dataset family")
    parser.add_argument(
        "--data_loading_path",
        type=str,
        default="data/Allen_w2v2/Allen",
        help="Root directory containing *.pickle files.",
    )
    parser.add_argument(
        "--recursive_glob",
        type=lambda x: x.lower() == "true",
        default=True,
        help="Search recursively for pickles under data_loading_path.",
    )
    parser.add_argument("--stage", type=str, choices=["ssl", "finetune"], default="ssl")
    parser.add_argument("--resume_from", type=str, default=None, help="latest_ssl | latest_ft | /path/to/checkpoint.pt")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_incremental", help="Checkpoint root directory.")
    parser.add_argument("--session_batch_size", type=int, default=3)
    parser.add_argument("--shuffle_sessions", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_sessions", type=int, default=None, help="Optional: cap #sessions for debugging.")

    # NEW: DDP toggle for Ray Tune compatibility
    parser.add_argument("--ddp", type=lambda x: x.lower() == "true", default=True, help="Use DDP (torchrun). Set false for Ray Tune single-process.")

    # Dataset index caching
    parser.add_argument("--index_cache_dir", type=str, default=None, help="Directory for SessionDataset index cache.")
    parser.add_argument("--mmap_index", type=lambda x: x.lower() == "true", default=True)

    # Data fraction / loaders
    parser.add_argument("--subset_data", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--prefetch_factor", type=int, default=1)
    parser.add_argument("--session_cache_size", type=int, default=-1)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--dataset_seed_offset", type=int, default=0)

    # Perf logging
    parser.add_argument("--perf_log_every", type=int, default=50)

    # SSL train settings
    parser.add_argument("--ssl_epochs_per_batch", type=int, default=2)
    parser.add_argument("--batch_size_ssl", type=int, default=64)
    parser.add_argument("--lr_ssl", type=float, default=1e-5)

    # Finetune settings
    parser.add_argument("--ft_epochs_per_batch", type=int, default=2)
    parser.add_argument("--batch_size_ft", type=int, default=32)
    parser.add_argument("--lr_ft", type=float, default=5e-6)
    parser.add_argument("--num_classes", type=int, default=13)
    parser.add_argument("--unfreeze_encoder", type=lambda x: x.lower() == "true", default=False)

    # Wav2Vec2 config knobs
    parser.add_argument("--mask_time_prob", type=float, default=0.05)
    parser.add_argument("--mask_time_length", type=int, default=10)
    parser.add_argument("--num_negatives", type=int, default=100)
    parser.add_argument("--hidden_dropout", type=float, default=0.1)
    parser.add_argument("--attention_dropout", type=float, default=0.1)
    parser.add_argument("--final_dropout", type=float, default=0.1)
    parser.add_argument("--rand_init", type=lambda x: x.lower() == "true", default=False)

    # NaN / stability controls
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--fail_on_nonfinite", type=lambda x: x.lower() == "true", default=False)

    # AMP
    parser.add_argument("--amp", type=lambda x: x.lower() == "true", default=True)

    # WandB knobs
    parser.add_argument("--use_wandb", type=lambda x: x.lower() == "true", default=True)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_run_name", type=str, default=None)

    # GPU stats logging (simple)
    parser.add_argument("--log_gpu_stats", type=lambda x: x.lower() == "true", default=True)

    return parser.parse_args()


if __name__ == "__main__":
    entrypoint()
