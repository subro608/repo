#!/usr/bin/env python3
"""
Fine-tuning script for Wav2Vec2 brain region classification (13 classes).

Supports three modes:
  - linear_probe:        Freeze the wav2vec2 encoder, train only projector + classifier head
  - full_finetune:       Unfreeze last N transformer layers with discriminative learning rates
  - supervised_baseline: Load pretrained wav2vec2-base (no SSL), unfreeze ALL params

Additional flag:
  --unfreeze-all: For full_finetune mode, unfreeze ALL params (CNN + all transformer + head)
                  instead of just the last N transformer layers.

Usage:
  # Linear probing (SSL checkpoint)
  python run_finetune_classification.py --mode linear_probe \
      --compact-data /path/to/atlas_data \
      --ssl-checkpoint /path/to/best_model

  # Full fine-tuning with all params unfrozen (SSL checkpoint)
  python run_finetune_classification.py --mode full_finetune --unfreeze-all \
      --compact-data /path/to/atlas_data \
      --ssl-checkpoint /path/to/best_model

  # Supervised baseline (no SSL, pretrained wav2vec2-base)
  python run_finetune_classification.py --mode supervised_baseline \
      --compact-data /path/to/atlas_data
"""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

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
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "pretraining"))

from data.lazyloader_dataset import CompactDataset  # noqa: E402

# Optional: reuse wav2vec2 GPU-resampling utilities from the SSL trainer.
# In environments without torchaudio / wav2vec2 deps these import paths may
# differ; provide no-op fallbacks so --help still works.
try:
    from train import (  # noqa: E402
        preprocess_batch_on_gpu,
        gpu_resample,
        zscore_per_sample,
        REGION_ID_TO_NAME,
    )
except Exception:  # pragma: no cover — defensive fallback
    REGION_ID_TO_NAME = {}
    def preprocess_batch_on_gpu(x): return x  # noqa: E704
    def gpu_resample(x): return x             # noqa: E704
    def zscore_per_sample(x, eps=1e-6): return x  # noqa: E704

# Optional PCA-on-embeddings visualizer (was bundled with the legacy Ray
# Tune entrypoint that has been refactored out of this anon release). Stub
# if missing — caller wraps in try/except already.
try:
    from train_ssl_benchmarks import extract_embeddings_and_plot_pca  # noqa: E402
except Exception:  # pragma: no cover
    def extract_embeddings_and_plot_pca(*args, **kwargs):  # noqa: E704
        return None

from transformers import (  # noqa: E402
    Wav2Vec2Config,
    Wav2Vec2ForPreTraining,
    Wav2Vec2ForSequenceClassification,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_now_ts()}] {msg}", flush=True)


def _preprocess(x: torch.Tensor, use_zscore: bool = False) -> torch.Tensor:
    """GPU resample, optionally z-score (for zscore-era checkpoints)."""
    x = gpu_resample(x)
    if use_zscore:
        x = zscore_per_sample(x)
    return x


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
    """Create a DataLoader."""
    kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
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
# Model loading
# ---------------------------------------------------------------------------

def load_pretrained_classifier(
    checkpoint_path: str,
    num_labels: int = 13,
    mode: str = "linear_probe",
    unfreeze_layers: int = 4,
    unfreeze_all: bool = False,
) -> Wav2Vec2ForSequenceClassification:
    """
    Load SSL pre-trained weights into a Wav2Vec2ForSequenceClassification model.

    Steps:
      1. Load the pre-trained Wav2Vec2ForPreTraining model
      2. Create a Wav2Vec2ForSequenceClassification with matching config
      3. Transfer encoder weights (wav2vec2.*)
      4. Freeze according to mode:
         - linear_probe: freeze entire base model
         - full_finetune: freeze CNN + early transformer layers,
           unfreeze last N transformer layers + head
    """
    _log(f"Loading SSL checkpoint from {checkpoint_path}")
    pretrained = Wav2Vec2ForPreTraining.from_pretrained(checkpoint_path)

    # Create classification config from pre-trained config
    config = pretrained.config
    config.num_labels = num_labels
    # Classifier projection: 768 -> 256 -> num_labels
    config.classifier_proj_size = 256

    # CRITICAL: Disable SpecAugment masking for classification.
    # The SSL config has mask_time_prob=0.41 which zeros ~40% of hidden states
    # during training, making classification impossible (chance-level accuracy).
    config.apply_spec_augment = False
    config.mask_time_prob = 0.0
    _log(f"  SpecAugment disabled (was mask_time_prob={pretrained.config.mask_time_prob:.4f})")

    # Create classification model
    classifier = Wav2Vec2ForSequenceClassification(config)

    # Transfer encoder weights
    missing, unexpected = classifier.wav2vec2.load_state_dict(
        pretrained.wav2vec2.state_dict(), strict=False
    )
    if missing:
        _log(f"  [WARN] Missing keys in encoder transfer: {missing}")
    if unexpected:
        _log(f"  [WARN] Unexpected keys in encoder transfer: {unexpected}")
    _log("  Encoder weights transferred successfully")

    if mode == "linear_probe":
        # Freeze entire base model — only projector + classifier train
        classifier.freeze_base_model()
        _log("  Base model frozen (linear probe mode)")
    elif unfreeze_all:
        # True full fine-tuning: ALL parameters trainable (CNN + all transformer + head)
        for param in classifier.parameters():
            param.requires_grad = True
        n_trainable = sum(1 for p in classifier.parameters() if p.requires_grad)
        _log(f"  Unfreeze ALL: {n_trainable} trainable tensors (CNN + encoder + head)")
    else:
        # full_finetune: freeze everything first, then selectively unfreeze
        # 1. Freeze all base model params
        for param in classifier.wav2vec2.parameters():
            param.requires_grad = False

        # 2. Unfreeze last N transformer encoder layers
        # wav2vec2 has 12 layers (indices 0-11)
        num_layers = config.num_hidden_layers  # 12
        first_unfrozen = num_layers - unfreeze_layers  # e.g., 8 for last 4
        _log(f"  Unfreezing transformer layers {first_unfrozen}-{num_layers - 1} "
             f"(last {unfreeze_layers} of {num_layers})")

        for i in range(first_unfrozen, num_layers):
            for param in classifier.wav2vec2.encoder.layers[i].parameters():
                param.requires_grad = True

        # 3. Unfreeze layer norm after encoder (if present)
        if hasattr(classifier.wav2vec2.encoder, "layer_norm") and classifier.wav2vec2.encoder.layer_norm is not None:
            for param in classifier.wav2vec2.encoder.layer_norm.parameters():
                param.requires_grad = True

        # projector + classifier are always unfrozen (not part of wav2vec2)
        n_frozen = sum(1 for p in classifier.parameters() if not p.requires_grad)
        n_unfrozen = sum(1 for p in classifier.parameters() if p.requires_grad)
        _log(f"  Full fine-tune: {n_frozen} frozen tensors, {n_unfrozen} unfrozen tensors")

    return classifier


def load_baseline_classifier(
    num_labels: int = 13,
    mode: str = "full_finetune",
    unfreeze_layers: int = 4,
    unfreeze_all: bool = False,
) -> Wav2Vec2ForSequenceClassification:
    """
    Load facebook/wav2vec2-base directly into Wav2Vec2ForSequenceClassification.
    No SSL pre-training — this is the supervised baseline.
    """
    _log("Loading baseline model from facebook/wav2vec2-base (no SSL)")
    from transformers import Wav2Vec2Model
    base = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")

    config = base.config
    config.num_labels = num_labels
    config.classifier_proj_size = 256
    config.apply_spec_augment = False
    config.mask_time_prob = 0.0

    classifier = Wav2Vec2ForSequenceClassification(config)

    # Transfer encoder weights from base model
    missing, unexpected = classifier.wav2vec2.load_state_dict(
        base.state_dict(), strict=False
    )
    if missing:
        _log(f"  [WARN] Missing keys: {missing}")
    if unexpected:
        _log(f"  [WARN] Unexpected keys: {unexpected}")
    _log("  Baseline encoder weights transferred")

    if mode == "linear_probe":
        classifier.freeze_base_model()
        _log("  Base model frozen (linear probe mode)")
    elif unfreeze_all:
        for param in classifier.parameters():
            param.requires_grad = True
        n_trainable = sum(1 for p in classifier.parameters() if p.requires_grad)
        _log(f"  Unfreeze ALL: {n_trainable} trainable tensors (CNN + encoder + head)")
    else:
        for param in classifier.wav2vec2.parameters():
            param.requires_grad = False
        num_layers = config.num_hidden_layers
        first_unfrozen = num_layers - unfreeze_layers
        _log(f"  Unfreezing transformer layers {first_unfrozen}-{num_layers - 1} "
             f"(last {unfreeze_layers} of {num_layers})")
        for i in range(first_unfrozen, num_layers):
            for param in classifier.wav2vec2.encoder.layers[i].parameters():
                param.requires_grad = True
        if hasattr(classifier.wav2vec2.encoder, "layer_norm") and classifier.wav2vec2.encoder.layer_norm is not None:
            for param in classifier.wav2vec2.encoder.layer_norm.parameters():
                param.requires_grad = True
        n_frozen = sum(1 for p in classifier.parameters() if not p.requires_grad)
        n_unfrozen = sum(1 for p in classifier.parameters() if p.requires_grad)
        _log(f"  Full fine-tune: {n_frozen} frozen tensors, {n_unfrozen} unfrozen tensors")

    return classifier


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def build_optimizer(
    model: Wav2Vec2ForSequenceClassification,
    mode: str,
    lr: float,
    encoder_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """
    Build optimizer with mode-specific parameter groups.

    Linear probe: only projector + classifier parameters
    Full fine-tune: discriminative LR with 3 param groups:
      - CNN feature extractor: encoder_lr * 0.1
      - Transformer encoder layers: encoder_lr
      - Classification head (projector + classifier): lr
    """
    if mode == "linear_probe":
        # Only train the classification head
        params = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                params.append(param)
        _log(f"  Linear probe: {len(params)} trainable parameter tensors")
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    # Full fine-tuning: group parameters by module with discriminative LR
    cnn_params = []
    transformer_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "wav2vec2.feature_extractor" in name or "wav2vec2.feature_projection" in name:
            cnn_params.append(param)
        elif "wav2vec2.encoder" in name:
            transformer_params.append(param)
        else:
            # projector + classifier
            head_params.append(param)

    param_groups = []
    if cnn_params:
        param_groups.append({"params": cnn_params, "lr": encoder_lr * 0.1, "name": "cnn"})
    param_groups.append({"params": transformer_params, "lr": encoder_lr, "name": "transformer"})
    param_groups.append({"params": head_params, "lr": lr, "name": "head"})

    _log(f"  Fine-tune param groups:")
    if cnn_params:
        _log(f"    CNN (feature_extractor+proj): {len(cnn_params)} tensors, lr={encoder_lr * 0.1:.2e}")
    _log(f"    Transformer (unfrozen layers): {len(transformer_params)} tensors, lr={encoder_lr:.2e}")
    _log(f"    Head (projector+classifier):   {len(head_params)} tensors, lr={lr:.2e}")

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip_norm: float = 1.0,
    use_zscore: bool = False,
) -> Dict[str, Any]:
    """Train for one epoch. Returns metrics dict."""
    model.train()
    total_loss = 0.0
    n_samples = 0
    all_preds = []
    all_labels = []

    for batch_idx, (xb, yb) in enumerate(loader):
        xb = _preprocess(xb.float().to(device), use_zscore=use_zscore)
        yb = yb.to(device)

        outputs = model(input_values=xb)
        loss = criterion(outputs.logits, yb)

        optimizer.zero_grad()
        loss.backward()
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        bs = yb.size(0)
        total_loss += loss.item() * bs
        n_samples += bs

        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(yb.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    return {
        "loss": total_loss / max(n_samples, 1),
        "accuracy": float(np.mean(all_preds == all_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(all_labels, all_preds)),
        "all_preds": all_preds,
        "all_labels": all_labels,
    }


def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    collect_embeddings: bool = False,
    use_zscore: bool = False,
) -> Dict[str, Any]:
    """Validate for one epoch. Returns metrics dict."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_preds = []
    all_labels = []
    all_embeddings = [] if collect_embeddings else None

    with torch.no_grad():
        for xb, yb in loader:
            xb = _preprocess(xb.float().to(device), use_zscore=use_zscore)
            yb = yb.to(device)

            outputs = model(input_values=xb, output_hidden_states=collect_embeddings)
            loss = criterion(outputs.logits, yb)

            bs = yb.size(0)
            total_loss += loss.item() * bs
            n_samples += bs

            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(yb.cpu().numpy())

            if collect_embeddings and outputs.hidden_states is not None:
                # Use last hidden state, mean-pooled over time
                last_hidden = outputs.hidden_states[-1]
                pooled = last_hidden.mean(dim=1)
                all_embeddings.append(pooled.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    # Per-class accuracy
    per_class_acc = {}
    for rid in range(13):
        mask = all_labels == rid
        if mask.sum() > 0:
            region_name = REGION_ID_TO_NAME.get(rid, f"region_{rid}")
            per_class_acc[region_name] = float(np.mean(all_preds[mask] == all_labels[mask]))

    result = {
        "loss": total_loss / max(n_samples, 1),
        "accuracy": float(np.mean(all_preds == all_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(all_labels, all_preds)),
        "macro_f1": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(all_labels, all_preds, average="weighted", zero_division=0)),
        "per_class_acc": per_class_acc,
        "all_preds": all_preds,
        "all_labels": all_labels,
    }

    if collect_embeddings and all_embeddings:
        result["embeddings"] = np.concatenate(all_embeddings, axis=0)

    return result


def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    checkpoint_dir: str,
    use_zscore: bool = False,
) -> Dict[str, Any]:
    """Final evaluation on held-out test set."""
    _log("=" * 60)
    _log("Evaluating on held-out TEST set")
    _log("=" * 60)

    metrics = validate_one_epoch(model, test_loader, criterion, device, collect_embeddings=False, use_zscore=use_zscore)

    # Confusion matrix
    cm = confusion_matrix(metrics["all_labels"], metrics["all_preds"], labels=list(range(13)))
    region_names = [REGION_ID_TO_NAME.get(i, f"region_{i}") for i in range(13)]

    # Classification report
    report = classification_report(
        metrics["all_labels"], metrics["all_preds"],
        labels=list(range(13)), target_names=region_names,
        zero_division=0,
    )
    _log(f"\n{report}")

    # Save classification report
    report_path = os.path.join(checkpoint_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    _log(f"Saved classification report to {report_path}")

    # Save test results
    test_results = {
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "per_class_acc": metrics["per_class_acc"],
        "confusion_matrix": cm.tolist(),
        "region_names": region_names,
    }

    results_path = os.path.join(checkpoint_dir, "test_results.json")
    with open(results_path, "w") as f:
        json.dump(test_results, f, indent=2)
    _log(f"Saved test results to {results_path}")

    # W&B logging
    if wandb is not None and wandb.run is not None:
        wandb.log({
            "test/loss": metrics["loss"],
            "test/accuracy": metrics["accuracy"],
            "test/balanced_accuracy": metrics["balanced_accuracy"],
            "test/macro_f1": metrics["macro_f1"],
            "test/weighted_f1": metrics["weighted_f1"],
        }, commit=False)

        # Per-class test accuracy
        for region_name, acc in metrics["per_class_acc"].items():
            wandb.log({f"test_class_acc/{region_name}": acc}, commit=False)

        # Confusion matrix
        wandb.log({
            "test/confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=metrics["all_labels"].tolist(),
                preds=metrics["all_preds"].tolist(),
                class_names=region_names,
            ),
        }, commit=False)

        wandb.run.summary["test_accuracy"] = metrics["accuracy"]
        wandb.run.summary["test_balanced_accuracy"] = metrics["balanced_accuracy"]
        wandb.run.summary["test_macro_f1"] = metrics["macro_f1"]

    return test_results


# ---------------------------------------------------------------------------
# Projector embedding extraction
# ---------------------------------------------------------------------------

def extract_projector_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 13000,
    use_zscore: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract 256-d embeddings from the projector layer of
    Wav2Vec2ForSequenceClassification.

    Forward pass: wav2vec2 → mean_pool → projector (768→256) → classifier (256→13)
    We capture the output after projector, before classifier.

    Returns (embeddings, labels) where embeddings is (N, 256).
    """
    model.eval()
    all_embeddings = []
    all_labels = []
    n_collected = 0

    with torch.no_grad():
        for xb, yb in loader:
            if n_collected >= max_samples:
                break
            xb = _preprocess(xb.float().to(device), use_zscore=use_zscore)
            yb_np = yb.numpy() if torch.is_tensor(yb) else np.array(yb)

            # Forward through encoder
            enc_out = model.wav2vec2(xb, output_hidden_states=False)
            # Mean pool over time: (batch, time, 768) → (batch, 768)
            pooled = enc_out.last_hidden_state.mean(dim=1)
            # Projector: (batch, 768) → (batch, 256)
            proj_emb = model.projector(pooled)

            all_embeddings.append(proj_emb.cpu().numpy())
            all_labels.append(yb_np)
            n_collected += xb.size(0)

    embeddings = np.concatenate(all_embeddings, axis=0)[:max_samples]
    labels = np.concatenate(all_labels, axis=0)[:max_samples]
    return embeddings, labels


def plot_pca_from_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    save_path: str,
    title: str = "PCA",
    region_id_to_name: Dict[int, str] = None,
) -> Dict[str, Any]:
    """
    Apply StandardScaler + PCA(3) to embeddings and generate both
    a static matplotlib PNG and an interactive Plotly 3D figure.

    Returns dict with 'pca_total_variance_explained', 'plotly_fig', etc.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if region_id_to_name is None:
        region_id_to_name = REGION_ID_TO_NAME

    # Scale + PCA
    scaler = StandardScaler()
    emb_scaled = scaler.fit_transform(embeddings).astype(np.float32)
    pca = PCA(n_components=3, random_state=0)
    emb_3d = pca.fit_transform(emb_scaled)
    var_explained = pca.explained_variance_ratio_
    total_var = float(var_explained.sum())

    # Unique labels sorted
    unique_labels = sorted(set(labels.tolist()))
    n_classes = len(unique_labels)

    # Color map
    try:
        cmap = plt.cm.get_cmap("tab20", max(n_classes, 2))
    except Exception:
        cmap = plt.cm.tab20

    # --- Static matplotlib PNG ---
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")
    for i, lid in enumerate(unique_labels):
        mask = labels == lid
        name = region_id_to_name.get(lid, f"class_{lid}")
        ax.scatter(
            emb_3d[mask, 0], emb_3d[mask, 1], emb_3d[mask, 2],
            c=[cmap(i / max(n_classes - 1, 1))], label=name, s=8, alpha=0.6,
        )
    ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}%)")
    ax.set_zlabel(f"PC3 ({var_explained[2]*100:.1f}%)")
    ax.set_title(f"{title}\nTotal var: {total_var*100:.1f}%")
    ax.legend(fontsize=7, markerscale=2, loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Interactive Plotly 3D ---
    plotly_fig = None
    if go is not None:
        traces = []
        for i, lid in enumerate(unique_labels):
            mask = labels == lid
            name = region_id_to_name.get(lid, f"class_{lid}")
            r, g, b, _ = cmap(i / max(n_classes - 1, 1))
            color_str = f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"
            traces.append(go.Scatter3d(
                x=emb_3d[mask, 0].tolist(),
                y=emb_3d[mask, 1].tolist(),
                z=emb_3d[mask, 2].tolist(),
                mode="markers",
                marker=dict(size=2, color=color_str, opacity=0.6),
                name=name,
                hovertemplate=f"{name}<br>PC1:%{{x:.2f}}<br>PC2:%{{y:.2f}}<br>PC3:%{{z:.2f}}<extra></extra>",
            ))
        plotly_fig = go.Figure(data=traces)
        plotly_fig.update_layout(
            title=f"{title} (var={total_var*100:.1f}%)",
            scene=dict(
                xaxis_title=f"PC1 ({var_explained[0]*100:.1f}%)",
                yaxis_title=f"PC2 ({var_explained[1]*100:.1f}%)",
                zaxis_title=f"PC3 ({var_explained[2]*100:.1f}%)",
            ),
            width=800, height=700,
        )

    return {
        "pca_total_variance_explained": total_var,
        "n_samples": len(labels),
        "plotly_fig": plotly_fig,
    }


# ---------------------------------------------------------------------------
# PCA helper
# ---------------------------------------------------------------------------

def run_pca_and_log(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epoch: int,
    checkpoint_dir: str,
    test_loader: DataLoader = None,
    use_zscore: bool = False,
) -> None:
    """Run PCA on both encoder (768-d) and projector (256-d) embeddings, log to W&B."""
    pca_dir = os.path.join(checkpoint_dir, "pca_plots")
    os.makedirs(pca_dir, exist_ok=True)

    loaders = [("train", train_loader), ("val", val_loader)]
    if test_loader is not None:
        loaders.append(("test", test_loader))

    has_projector = hasattr(model, "projector")

    for split_name, loader in loaders:
        # --- Encoder PCA (768-d, existing behavior) ---
        save_path = os.path.join(pca_dir, f"pca_3d_{split_name}_epoch{epoch:03d}.png")
        _log(f"Generating encoder PCA for {split_name} at epoch {epoch}...")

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

                _log(f"Encoder PCA {split_name}: variance_explained={result.get('pca_total_variance_explained', 0):.3f}, "
                     f"n_samples={result.get('n_samples', 0)}")
        except Exception as e:
            _log(f"[WARN] Encoder PCA for {split_name} failed: {e}")

        # --- Projector PCA (256-d, new) ---
        if has_projector:
            proj_save_path = os.path.join(pca_dir, f"pca_projector_{split_name}_epoch{epoch:03d}.png")
            _log(f"Generating projector PCA for {split_name} at epoch {epoch}...")

            try:
                proj_emb, proj_labels = extract_projector_embeddings(
                    model, loader, device, max_samples=13000, use_zscore=use_zscore,
                )
                proj_result = plot_pca_from_embeddings(
                    proj_emb, proj_labels, proj_save_path,
                    title=f"Projector Embeddings (256-d) — {split_name} ep{epoch}",
                    region_id_to_name=REGION_ID_TO_NAME,
                )

                if proj_result and wandb is not None and wandb.run is not None:
                    wandb.log({
                        f"pca_projector/{split_name}": wandb.Image(proj_save_path),
                    }, commit=False)

                    proj_plotly = proj_result.get("plotly_fig")
                    if proj_plotly is not None and go is not None:
                        wandb.log({
                            f"pca_3d_projector/{split_name}": wandb.Plotly(proj_plotly),
                        }, commit=False)

                    _log(f"Projector PCA {split_name}: variance_explained={proj_result.get('pca_total_variance_explained', 0):.3f}, "
                         f"n_samples={proj_result.get('n_samples', 0)}")
            except Exception as e:
                _log(f"[WARN] Projector PCA for {split_name} failed: {e}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune Wav2Vec2 for brain region classification")

    # Mode
    p.add_argument("--mode", type=str, required=True,
                    choices=["linear_probe", "full_finetune", "supervised_baseline"],
                    help="Training mode: linear_probe, full_finetune, or supervised_baseline "
                         "(supervised_baseline: pretrained wav2vec2 → full unfreeze, no SSL)")

    # Data
    p.add_argument("--compact-data", type=str, required=True,
                    help="Path to compact balanced data dir (with train/, val/, test/ subdirs)")

    # SSL checkpoint
    p.add_argument("--ssl-checkpoint", type=str, default=None,
                    help="Path to SSL pre-trained model directory")
    p.add_argument("--no-ssl", action="store_true", default=False,
                    help="Skip SSL checkpoint; fine-tune directly from facebook/wav2vec2-base (supervised baseline)")

    # Training
    p.add_argument("--epochs", type=int, default=None,
                    help="Max epochs (default: 100 for linear_probe, 50 for full_finetune)")
    p.add_argument("--lr", type=float, default=None,
                    help="Learning rate for head (default: 1e-3 for linear_probe, 5e-5 for full_finetune)")
    p.add_argument("--encoder-lr", type=float, default=None,
                    help="Encoder learning rate for full_finetune (default: lr/10)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--unfreeze-layers", type=int, default=4,
                    help="Number of transformer layers to unfreeze from the top (default: 4, i.e. layers 8-11)")
    p.add_argument("--unfreeze-all", action="store_true", default=False,
                    help="Unfreeze ALL parameters including CNN feature extractor (true full fine-tuning)")
    p.add_argument("--seed", type=int, default=42)

    # Early stopping
    p.add_argument("--patience", type=int, default=None,
                    help="Early stopping patience (default: 15 for linear_probe, 10 for full_finetune)")

    # Scheduler
    p.add_argument("--warmup-epochs", type=int, default=None,
                    help="Linear warmup epochs (default: 3 for linear_probe, 5 for full_finetune)")

    # PCA
    p.add_argument("--pca-every", type=int, default=10,
                    help="PCA visualization every N epochs (0 to disable)")

    # Class weights
    p.add_argument("--class-weights", action="store_true", default=False,
                    help="Use inverse-frequency class weights in loss")

    # Preprocessing
    p.add_argument("--zscore", action="store_true", default=False,
                    help="Apply per-sample z-score after GPU resample (use for zscore-era checkpoints)")

    # Checkpointing
    p.add_argument("--checkpoint-dir", type=str, default=None,
                    help="Dir to save best model (default: auto-generated)")

    # W&B
    p.add_argument("--wandb-run-name", type=str, default=None,
                    help="W&B run name (default: auto-generated)")
    p.add_argument("--wandb-project", type=str, default=os.path.expandvars("${WANDB_PROJECT}"))
    p.add_argument("--wandb-entity", type=str, default=os.path.expandvars("${WANDB_ENTITY}"))

    # DataLoader
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--prefetch-factor", type=int, default=20)

    args = p.parse_args()

    # --- Mode-dependent defaults ---
    if args.mode == "linear_probe":
        if args.epochs is None:
            args.epochs = 100
        if args.lr is None:
            args.lr = 1e-3
        if args.patience is None:
            args.patience = 15
        if args.warmup_epochs is None:
            args.warmup_epochs = 3
    elif args.mode == "supervised_baseline":
        # Supervised baseline: pretrained wav2vec2, no SSL, all params unfrozen
        args.no_ssl = True
        args.unfreeze_all = True
        if args.epochs is None:
            args.epochs = 50
        if args.lr is None:
            args.lr = 5e-5
        if args.patience is None:
            args.patience = 10
        if args.warmup_epochs is None:
            args.warmup_epochs = 5
    else:  # full_finetune
        if args.epochs is None:
            args.epochs = 50
        if args.lr is None:
            args.lr = 5e-5
        if args.patience is None:
            args.patience = 10
        if args.warmup_epochs is None:
            args.warmup_epochs = 5

    if args.encoder_lr is None:
        args.encoder_lr = args.lr / 10.0

    # Auto-generate checkpoint dir
    if args.checkpoint_dir is None:
        user = os.environ.get("USER", "unknown")
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        date_str = datetime.now().strftime("%Y-%m-%d")
        args.checkpoint_dir = f"/scratch/{user}/checkpoints/finetune_{args.mode}_{date_str}_{job_id}"

    # Auto-generate W&B run name
    if args.wandb_run_name is None:
        suffix = "_unfreezeall" if args.unfreeze_all and args.mode != "supervised_baseline" else ""
        args.wandb_run_name = f"ft_{args.mode}_{args.epochs}ep{suffix}"

    return args


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    _log("=" * 60)
    _log(f"Fine-Tuning: {args.mode} — 13-class Brain Region Classification")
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
    # Datasets (all with labels)
    # -----------------------------------------------------------------------
    compact_kwargs = dict(
        include_labels=True,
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
    test_dir = os.path.join(args.compact_data, "test")

    _log(f"Loading train dataset from {train_dir}...")
    train_dataset = CompactDataset(compact_dir=train_dir, **compact_kwargs)
    _log(f"Train dataset: {len(train_dataset)} samples")

    _log(f"Loading val dataset from {val_dir}...")
    val_dataset = CompactDataset(compact_dir=val_dir, **compact_kwargs)
    _log(f"Val dataset: {len(val_dataset)} samples")

    _log(f"Loading test dataset from {test_dir}...")
    test_dataset = CompactDataset(compact_dir=test_dir, **compact_kwargs)
    _log(f"Test dataset: {len(test_dataset)} samples")

    # -----------------------------------------------------------------------
    # DataLoaders
    # -----------------------------------------------------------------------
    train_loader = _make_dataloader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
    )
    val_loader = _make_dataloader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
    )
    test_loader = _make_dataloader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
    )

    _log(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")

    # -----------------------------------------------------------------------
    # Model
    # -----------------------------------------------------------------------
    if args.no_ssl:
        model = load_baseline_classifier(
            num_labels=13,
            mode=args.mode,
            unfreeze_layers=args.unfreeze_layers,
            unfreeze_all=args.unfreeze_all,
        )
    else:
        if not args.ssl_checkpoint:
            raise ValueError("--ssl-checkpoint is required unless --no-ssl is set")
        model = load_pretrained_classifier(
            checkpoint_path=args.ssl_checkpoint,
            num_labels=13,
            mode=args.mode,
            unfreeze_layers=args.unfreeze_layers,
            unfreeze_all=args.unfreeze_all,
        )
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _log(f"Model: {n_params:,} params ({n_trainable:,} trainable)")

    # -----------------------------------------------------------------------
    # Loss function
    # -----------------------------------------------------------------------
    if args.class_weights:
        _log("Computing inverse-frequency class weights...")
        class_dist = train_dataset.get_class_distribution()
        counts = np.array([class_dist.get(REGION_ID_TO_NAME.get(i, f"class_{i}"), 1) for i in range(13)], dtype=np.float32)
        weights = 1.0 / counts
        weights = weights / weights.sum() * len(weights)  # normalize so mean weight = 1
        _log(f"  Class weights: {dict(zip([REGION_ID_TO_NAME.get(i, str(i)) for i in range(13)], weights.tolist()))}")
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    # -----------------------------------------------------------------------
    # Optimizer
    # -----------------------------------------------------------------------
    optimizer = build_optimizer(
        model, mode=args.mode, lr=args.lr,
        encoder_lr=args.encoder_lr, weight_decay=args.weight_decay,
    )

    # -----------------------------------------------------------------------
    # LR Scheduler: warmup + cosine decay
    # -----------------------------------------------------------------------
    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0,
        total_iters=args.warmup_epochs,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=args.epochs - args.warmup_epochs, eta_min=1e-7,
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_epochs],
    )

    # -----------------------------------------------------------------------
    # W&B init
    # -----------------------------------------------------------------------
    if wandb is not None:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            group=f"finetune_{args.mode}",
            config={
                "mode": args.mode,
                "lr": args.lr,
                "encoder_lr": args.encoder_lr,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "weight_decay": args.weight_decay,
                "grad_clip_norm": args.grad_clip_norm,
                "unfreeze_layers": args.unfreeze_layers,
                "unfreeze_all": args.unfreeze_all,
                "patience": args.patience,
                "warmup_epochs": args.warmup_epochs,
                "class_weights": args.class_weights,
                "zscore": args.zscore,
                "seed": args.seed,
                "ssl_checkpoint": args.ssl_checkpoint if not args.no_ssl else "baseline",
                "no_ssl": args.no_ssl,
                "n_params": n_params,
                "n_trainable": n_trainable,
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
                "test_samples": len(test_dataset),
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
    _log(f"Mode:              {args.mode}")
    _log(f"Epochs:            {args.epochs}")
    _log(f"Batch size:        {args.batch_size}")
    _log(f"LR (head):         {args.lr}")
    _log(f"LR (encoder):      {args.encoder_lr}")
    _log(f"Weight decay:      {args.weight_decay}")
    _log(f"Grad clip norm:    {args.grad_clip_norm}")
    _log(f"Patience:          {args.patience}")
    _log(f"Warmup epochs:     {args.warmup_epochs}")
    _log(f"Class weights:     {args.class_weights}")
    _log(f"Z-score:           {args.zscore}")
    _log(f"PCA every:         {args.pca_every} epochs")
    _log(f"SSL checkpoint:    {args.ssl_checkpoint if not args.no_ssl else 'NONE (supervised baseline)'}")
    _log("-" * 60)

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------
    best_val_bal_acc = 0.0
    best_epoch = -1
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        _log(f"===== Epoch {epoch}/{args.epochs} =====")

        # --- Train ---
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            grad_clip_norm=args.grad_clip_norm,
            use_zscore=args.zscore,
        )
        _log(f"  Train loss: {train_metrics['loss']:.4f}, "
             f"acc: {train_metrics['accuracy']:.4f}, "
             f"bal_acc: {train_metrics['balanced_accuracy']:.4f}")

        # --- Validate ---
        val_metrics = validate_one_epoch(model, val_loader, criterion, device, use_zscore=args.zscore)
        _log(f"  Val loss: {val_metrics['loss']:.4f}, "
             f"acc: {val_metrics['accuracy']:.4f}, "
             f"bal_acc: {val_metrics['balanced_accuracy']:.4f}, "
             f"macro_f1: {val_metrics['macro_f1']:.4f}")

        # --- Step scheduler ---
        scheduler.step()
        current_lr = optimizer.param_groups[-1]["lr"]  # head LR

        epoch_time = time.time() - epoch_start
        _log(f"  Epoch time: {epoch_time:.1f}s, LR: {current_lr:.2e}")

        # --- W&B logging ---
        if wandb is not None and wandb.run is not None:
            log_dict: Dict[str, Any] = {
                "train/loss": train_metrics["loss"],
                "train/accuracy": train_metrics["accuracy"],
                "train/balanced_accuracy": train_metrics["balanced_accuracy"],
                "val/loss": val_metrics["loss"],
                "val/accuracy": val_metrics["accuracy"],
                "val/balanced_accuracy": val_metrics["balanced_accuracy"],
                "val/macro_f1": val_metrics["macro_f1"],
                "val/weighted_f1": val_metrics["weighted_f1"],
                "learning_rate": current_lr,
                "epoch": epoch,
                "epoch_time_sec": epoch_time,
            }

            # Per-class val accuracy
            for region_name, acc in val_metrics["per_class_acc"].items():
                log_dict[f"val_class_acc/{region_name}"] = acc

            wandb.log(log_dict)

        # --- Checkpoint if val balanced_accuracy improves ---
        if val_metrics["balanced_accuracy"] > best_val_bal_acc:
            best_val_bal_acc = val_metrics["balanced_accuracy"]
            best_epoch = epoch
            patience_counter = 0
            _log(f"  ** New best val balanced_accuracy: {best_val_bal_acc:.4f} at epoch {best_epoch} **")

            # Save model
            model_save_dir = os.path.join(args.checkpoint_dir, "best_model")
            model.save_pretrained(model_save_dir)
            _log(f"  Saved model to {model_save_dir}")

            # Save optimizer + scheduler + metadata
            ckpt_path = os.path.join(args.checkpoint_dir, "best_checkpoint.pt")
            torch.save({
                "epoch": epoch,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_loss": val_metrics["loss"],
                "val_macro_f1": val_metrics["macro_f1"],
                "train_loss": train_metrics["loss"],
                "config": vars(args),
            }, ckpt_path)

            if wandb is not None and wandb.run is not None:
                wandb.run.summary["best_val_balanced_accuracy"] = best_val_bal_acc
                wandb.run.summary["best_epoch"] = best_epoch
                wandb.run.summary["best_val_macro_f1"] = val_metrics["macro_f1"]
        else:
            patience_counter += 1
            _log(f"  No improvement. Patience: {patience_counter}/{args.patience}")

        # --- Early stopping ---
        if patience_counter >= args.patience:
            _log(f"  Early stopping triggered at epoch {epoch} (patience={args.patience})")
            break

        # --- PCA visualization ---
        is_pca_epoch = (args.pca_every > 0 and epoch % args.pca_every == 0)
        is_final_epoch = (epoch == args.epochs) or (patience_counter >= args.patience)
        if is_pca_epoch or is_final_epoch:
            run_pca_and_log(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                epoch=epoch,
                checkpoint_dir=args.checkpoint_dir,
                use_zscore=args.zscore,
            )
            if wandb is not None and wandb.run is not None:
                wandb.log({}, commit=True)

    # -----------------------------------------------------------------------
    # Load best model and evaluate on test set
    # -----------------------------------------------------------------------
    _log(f"\nLoading best model from epoch {best_epoch}...")
    best_model_dir = os.path.join(args.checkpoint_dir, "best_model")
    if os.path.exists(best_model_dir):
        best_model = Wav2Vec2ForSequenceClassification.from_pretrained(best_model_dir)
        best_model.to(device)

        test_results = evaluate_test_set(
            best_model, test_loader, criterion, device, args.checkpoint_dir,
            use_zscore=args.zscore,
        )

        # PCA on test set with best model
        run_pca_and_log(
            model=best_model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epoch=best_epoch,
            checkpoint_dir=args.checkpoint_dir,
            test_loader=test_loader,
            use_zscore=args.zscore,
        )
        if wandb is not None and wandb.run is not None:
            wandb.log({}, commit=True)
    else:
        _log("[WARN] Best model not found, skipping test evaluation")
        test_results = {}

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    _log("=" * 60)
    _log("Training complete!")
    _log(f"  Mode:                  {args.mode}")
    _log(f"  Best val bal_acc:      {best_val_bal_acc:.4f} at epoch {best_epoch}")
    _log(f"  Checkpoint dir:        {args.checkpoint_dir}")
    if test_results:
        _log(f"  Test accuracy:         {test_results.get('accuracy', 0):.4f}")
        _log(f"  Test balanced_accuracy:{test_results.get('balanced_accuracy', 0):.4f}")
        _log(f"  Test macro_f1:         {test_results.get('macro_f1', 0):.4f}")
    _log("=" * 60)

    # Save training summary
    summary = {
        "mode": args.mode,
        "best_val_balanced_accuracy": best_val_bal_acc,
        "best_epoch": best_epoch,
        "total_epochs_run": epoch,
        "max_epochs": args.epochs,
        "early_stopped": patience_counter >= args.patience,
        "test_results": test_results,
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
