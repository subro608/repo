#!/usr/bin/env python3
"""Whisper pretrained encoder → 13-class brain region classification.

No SSL pretraining — uses pretrained Whisper encoder features directly.

W&B logging includes:
  - Per-epoch train/val loss and accuracy (overall + per-region)
  - PCA (3D) and t-SNE of encoder embeddings and projection layer embeddings
  - Confusion matrices
  - Per-region accuracy bar charts

Modes:
  1. linear:        Frozen encoder → Linear(512, 13)
  2. mlp:           Frozen encoder → MLP(512→256→128→13)
  3. finetune:      Unfreeze last N encoder layers + MLP head, end-to-end
  4. full_finetune: Unfreeze ALL encoder layers + MLP head, end-to-end
  5. xyz_knn:       KNN (k=5) on predicted XYZ coords → region labels
  6. xyz_mlp:       Train MLP on predicted XYZ coords → region labels
  7. coords_oracle: Train MLP on true CCF coords → region labels (upper bound)

Usage:
    python eval_whisper_region.py \
        --compact_data_path /path/to/compact_balanced_session_level \
        --mode all --output_dir /scratch/$USER/results/whisper_region
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix,
)
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
ALPHABRAIN_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(ALPHABRAIN_ROOT))

from backbones.whisper_backbone import WhisperBackbone
from backbones.whisper_distill_backbone import WhisperDistillBackbone
from backbones.whisper_distpred_backbone import WhisperDistPredBackbone
from backbones.wav2vec2_backbone import Wav2Vec2Backbone
from utils.preprocessing import preprocess_batch

try:
    import wandb
except ImportError:
    wandb = None

REGION_ID_TO_NAME_13 = {
    0: 'VIS', 1: 'HPF', 2: 'OLF', 3: 'AMY', 4: 'CTX-STR', 5: 'TH-GEN',
    6: 'VIS-TH', 7: 'AUD-TH', 8: 'SM-TH', 9: 'RT-ZI', 10: 'MB-Tect',
    11: 'MB-Teg', 12: 'Misc',
}
# These are set dynamically in main() when --atlas_depth is used
REGION_ID_TO_NAME = dict(REGION_ID_TO_NAME_13)
NUM_CLASSES = 13


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _wandb_log(d, **kwargs):
    if wandb is not None and wandb.run is not None:
        wandb.log(d, **kwargs)


def _wandb_image(path, key):
    if wandb is not None and wandb.run is not None and os.path.exists(path):
        wandb.log({key: wandb.Image(path)})


# ===================== Heads ===================== #

class LinearHead(nn.Module):
    def __init__(self, hidden_dim, num_classes):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        return self.linear(x)


class MLPHead(nn.Module):
    def __init__(self, hidden_dim, num_classes, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.classifier(self.proj(x))

    def project(self, x):
        """Return 128-d intermediate representation."""
        return self.proj(x)


class XYZClassifierHead(nn.Module):
    """Small MLP to classify regions from 3D coordinates."""
    def __init__(self, num_classes, input_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ===================== XYZ KNN Classifier ===================== #

def xyz_knn_classify(train_xyz, train_labels, val_xyz, val_labels,
                     test_xyz, test_labels, k=5, output_dir="", mode_name="xyz_knn"):
    """Classify brain regions by KNN on 3D coordinates."""
    from sklearn.neighbors import KNeighborsClassifier

    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(train_xyz.numpy(), train_labels.numpy())

    def _knn_logits(xyz):
        proba = knn.predict_proba(xyz.numpy())
        n_cls = max(int(train_labels.max().item()) + 1, proba.shape[1])
        if proba.shape[1] < n_cls:
            full = np.zeros((len(proba), n_cls))
            for i, cls in enumerate(knn.classes_):
                full[:, cls] = proba[:, i]
            proba = full
        return torch.tensor(np.log(proba + 1e-10), dtype=torch.float32)

    result = {}
    for split_name, xyz, labels in [
        ("train", train_xyz, train_labels),
        ("val", val_xyz, val_labels),
        ("test", test_xyz, test_labels),
    ]:
        preds = knn.predict(xyz.numpy())
        labels_np = labels.numpy()
        region = compute_region_metrics(preds, labels_np)
        result[f"{split_name}_preds"] = preds
        result[f"{split_name}_labels"] = labels_np
        result[f"{split_name}_bal_acc"] = balanced_accuracy_score(labels_np, preds)
        result[f"{split_name}_per_class_acc"] = region["per_region_acc"]
        result[f"{split_name}_logits"] = _knn_logits(xyz)

    result["train_acc"] = accuracy_score(result["train_labels"], result["train_preds"])
    result["val_acc"] = accuracy_score(result["val_labels"], result["val_preds"])
    result["test_acc"] = accuracy_score(result["test_labels"], result["test_preds"])
    result["test_f1"] = f1_score(result["test_labels"], result["test_preds"], average='weighted')
    result["test_region_acc"] = result["test_per_class_acc"]

    log(f"  [{mode_name}] k={k}: val_bal_acc={result['val_bal_acc']*100:.1f}% "
        f"test_bal_acc={result['test_bal_acc']*100:.1f}% test_f1={result['test_f1']*100:.1f}%")

    return result


# ===================== Per-Region Metrics ===================== #

def compute_region_metrics(logits_or_preds, labels, criterion=None, logits=None):
    """Compute per-region accuracy and optionally per-region loss.

    Args:
        logits_or_preds: predictions (int) or logits (float tensor)
        labels: ground truth labels (numpy or tensor)
        criterion: loss function (if provided, computes per-region loss from logits)
        logits: explicit logits tensor for loss computation

    Returns:
        dict with per_region_acc and optionally per_region_loss
    """
    if isinstance(labels, torch.Tensor):
        labels_np = labels.cpu().numpy()
    else:
        labels_np = np.asarray(labels)

    if isinstance(logits_or_preds, torch.Tensor):
        preds_np = logits_or_preds.cpu().numpy()
    else:
        preds_np = np.asarray(logits_or_preds)

    # If preds are float (logits), take argmax
    if preds_np.ndim == 2:
        preds_np = preds_np.argmax(axis=1)

    result = {"per_region_acc": {}, "per_region_loss": {}}

    # Use all label IDs present in data (not just range(NUM_CLASSES))
    all_rids = sorted(set(np.unique(labels_np).tolist()) | set(np.unique(preds_np).tolist()))
    for rid in all_rids:
        if rid < 0:
            continue
        rname = REGION_ID_TO_NAME.get(rid, f"region_{rid}")
        mask = labels_np == rid
        if mask.sum() == 0:
            continue
        result["per_region_acc"][rname] = float(np.mean(preds_np[mask] == labels_np[mask]))

        if criterion is not None and logits is not None:
            region_logits = logits[torch.tensor(mask)]
            region_labels = torch.tensor(labels_np[mask], dtype=torch.long, device=logits.device)
            with torch.no_grad():
                region_loss = criterion(region_logits, region_labels).item()
            result["per_region_loss"][rname] = region_loss

    return result


# ===================== Probabilistic Metrics ===================== #

def compute_probabilistic_metrics(logits, labels, n_bins=15):
    """Compute probabilistic forecasting metrics from logits.

    Returns dict with ECE, Brier score, mean entropy, mean confidence,
    and per-class confidence/entropy.
    """
    probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)

    # Confidence and predictions
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels_np).astype(float)

    # ECE (Expected Calibration Error)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if in_bin.sum() > 0:
            avg_conf = confidences[in_bin].mean()
            avg_acc = accuracies[in_bin].mean()
            ece += in_bin.sum() * abs(avg_acc - avg_conf)
    ece /= len(labels_np)

    # Brier score (multiclass)
    n_cls = probs.shape[1]
    one_hot = np.eye(n_cls)[labels_np]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # Prediction entropy
    eps = 1e-10
    entropy = float(-np.sum(probs * np.log(probs + eps), axis=1).mean())

    # Mean confidence
    mean_conf = float(confidences.mean())

    # Per-class metrics
    per_class = {}
    for rid in sorted(np.unique(labels_np)):
        if rid < 0:
            continue
        rname = REGION_ID_TO_NAME.get(int(rid), f"region_{rid}")
        mask = labels_np == rid
        if mask.sum() == 0:
            continue
        class_conf = float(probs[mask, rid].mean())  # confidence for true class
        class_entropy = float(-np.sum(probs[mask] * np.log(probs[mask] + eps), axis=1).mean())
        per_class[rname] = {"confidence": class_conf, "entropy": class_entropy}

    return {
        "ece": float(ece),
        "brier_score": brier,
        "mean_entropy": entropy,
        "mean_confidence": mean_conf,
        "per_class": per_class,
    }


def plot_reliability_diagram(logits, labels, save_path, title="", n_bins=15):
    """Plot reliability diagram (calibration curve)."""
    probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels_np).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_centers, bin_accs, bin_counts = [], [], []
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if in_bin.sum() > 0:
            bin_centers.append((bin_boundaries[i] + bin_boundaries[i + 1]) / 2)
            bin_accs.append(accuracies[in_bin].mean())
            bin_counts.append(int(in_bin.sum()))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={'height_ratios': [3, 1]})

    # Calibration curve
    ax1.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    ax1.bar(bin_centers, bin_accs, width=1.0 / n_bins, alpha=0.3, edgecolor='b', label='Model')
    ax1.plot(bin_centers, bin_accs, 'bo-', markersize=5)
    ax1.set_ylabel('Accuracy')
    ax1.set_title(f'{title} Reliability Diagram')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.legend()

    # Histogram of confidences
    ax2.hist(confidences, bins=n_bins, range=(0, 1), edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Confidence')
    ax2.set_ylabel('Count')
    ax2.set_xlim(0, 1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_radar_accuracy(per_region_acc, save_path, title=""):
    """Spider/radar chart of per-region accuracy.

    For >30 classes, shows only the top-20 and bottom-10 by accuracy to keep
    the chart readable, and saves a full CSV alongside the plot.
    """
    regions = list(per_region_acc.keys())
    n_cls = len(regions)

    # For many classes, select a readable subset
    if n_cls > 30:
        sorted_items = sorted(per_region_acc.items(), key=lambda x: x[1], reverse=True)
        top_k = sorted_items[:20]
        bot_k = sorted_items[-10:]
        selected = dict(top_k + bot_k)
        regions = list(selected.keys())
        subtitle = f" (top-20 + bottom-10 of {n_cls})"
    else:
        selected = per_region_acc
        subtitle = ""

    values = [selected[r] * 100 for r in regions]
    values += values[:1]
    angles = np.linspace(0, 2 * np.pi, len(regions), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(14, 14), subplot_kw=dict(polar=True))
    ax.plot(angles, values, 'o-', linewidth=2, markersize=4)
    ax.fill(angles, values, alpha=0.25)
    ax.set_thetagrids(np.degrees(angles[:-1]), regions, fontsize=7)
    ax.set_ylim(0, max(max(values), 10))
    ax.set_title(f"{title}{subtitle}", y=1.08)
    random_acc = 100 / max(n_cls, 1)
    circle_angles = np.linspace(0, 2 * np.pi, 100)
    ax.plot(circle_angles, [random_acc] * 100, 'r--', alpha=0.5, label=f'Random ({random_acc:.1f}%)')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    # Save full CSV with all classes
    csv_path = save_path.replace('.png', '.csv')
    with open(csv_path, 'w') as f:
        f.write("region,accuracy\n")
        for r in sorted(per_region_acc.keys()):
            f.write(f"{r},{per_region_acc[r]:.6f}\n")


def plot_region_accuracy(per_region_acc, save_path, title=""):
    """Bar chart of per-region accuracy.

    For >40 classes, uses a horizontal layout with sorted bars for readability.
    """
    # Sort by accuracy descending
    sorted_items = sorted(per_region_acc.items(), key=lambda x: x[1], reverse=True)
    regions = [r for r, _ in sorted_items]
    accs = [a * 100 for _, a in sorted_items]
    n_cls = len(regions)

    if n_cls > 40:
        # Horizontal bar chart, taller figure
        fig_h = max(10, n_cls * 0.18)
        fig, ax = plt.subplots(figsize=(10, fig_h))
        colors = plt.colormaps['viridis'](np.linspace(0.2, 0.9, n_cls))
        y_pos = np.arange(n_cls)
        ax.barh(y_pos, accs, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(regions, fontsize=6)
        ax.set_xlabel('Accuracy (%)')
        ax.set_title(f'{title} Per-Region Accuracy ({n_cls} classes)')
        ax.set_xlim(0, max(max(accs) * 1.15, 5))
        ax.axvline(x=100 / n_cls, color='red', linestyle='--', alpha=0.7,
                    label=f'Random ({100/n_cls:.1f}%)')
        ax.legend(fontsize=8)
        ax.invert_yaxis()
    else:
        fig, ax = plt.subplots(figsize=(14, 6))
        bars = ax.bar(regions, accs, color=plt.colormaps['tab20'](np.linspace(0, 1, n_cls)))
        ax.set_ylabel('Accuracy (%)')
        ax.set_title(f'{title} Per-Region Accuracy')
        ax.set_ylim(0, 105)
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', va='bottom', fontsize=8)
        ax.axhline(y=100 / n_cls, color='red', linestyle='--',
                    label=f'Random ({100/n_cls:.1f}%)')
        ax.legend()
        plt.xticks(rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ===================== Embedding Extraction ===================== #

@torch.no_grad()
def extract_embeddings(backbone, dataloader, device):
    """Extract frozen embeddings + labels + coords + xyz predictions.

    Filters out samples with label == -1 (atlas samples without label at this depth).
    Uses AMP for faster inference on GPU.
    """
    backbone.eval()
    all_emb, all_labels, all_coords, all_xyz_preds = [], [], [], []
    has_xyz_head = hasattr(backbone, 'xyz_head') and backbone.xyz_head is not None

    for batch in dataloader:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            waveforms, labels = batch[0], batch[1]
            coords = batch[2] if len(batch) > 2 else None
        else:
            continue

        waveforms = waveforms.float().to(device, non_blocking=True)
        waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
        with torch.amp.autocast("cuda"):
            emb = backbone.encode(waveforms)
        emb = emb.float()  # back to fp32 for downstream

        # Filter out label == -1 (atlas samples without label at this depth)
        if torch.is_tensor(labels):
            valid = labels >= 0
        else:
            labels = torch.tensor(labels)
            valid = labels >= 0

        if not valid.all():
            emb = emb[valid]
            labels = labels[valid]
            if coords is not None:
                coords = coords[valid] if torch.is_tensor(coords) else torch.tensor(coords)[valid]
            if has_xyz_head:
                # will filter xyz_pred below after computing
                pass

        all_emb.append(emb.cpu())
        all_labels.append(labels)
        if coords is not None:
            all_coords.append(coords if torch.is_tensor(coords) else torch.tensor(coords))
        if has_xyz_head:
            xyz_pred = backbone.xyz_head(emb)
            if hasattr(backbone, 'xyz_mean') and hasattr(backbone, 'xyz_std'):
                xyz_pred = xyz_pred * backbone.xyz_std.to(xyz_pred.device) + backbone.xyz_mean.to(xyz_pred.device)
            all_xyz_preds.append(xyz_pred.cpu())

    coords_out = torch.cat(all_coords, 0) if all_coords else None
    xyz_preds_out = torch.cat(all_xyz_preds, 0) if all_xyz_preds else None
    return torch.cat(all_emb, 0), torch.cat(all_labels, 0), coords_out, xyz_preds_out


# ===================== Visualization ===================== #

def plot_pca_3d(embeddings, labels, save_path, title=""):
    """3D PCA scatter plot."""
    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else embeddings
    lab_np = labels.numpy() if torch.is_tensor(labels) else labels

    pca = PCA(n_components=3)
    emb_3d = pca.fit_transform(emb_np)

    unique_labels = sorted(np.unique(lab_np))
    cmap = plt.cm.get_cmap('tab20', max(len(unique_labels), 13))

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    for i, lid in enumerate(unique_labels):
        mask = lab_np == lid
        name = REGION_ID_TO_NAME.get(int(lid), f"C{lid}")
        ax.scatter(emb_3d[mask, 0], emb_3d[mask, 1], emb_3d[mask, 2],
                   c=[cmap(i)], label=f"{name} ({mask.sum()})", alpha=0.5, s=10)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)')
    ax.set_title(f'{title} 3D PCA')
    ax.legend(loc='center left', bbox_to_anchor=(1.15, 0.5), fontsize=7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    var_explained = pca.explained_variance_ratio_[:3].tolist()
    log(f"  PCA: PC1={var_explained[0]*100:.1f}% PC2={var_explained[1]*100:.1f}% "
        f"PC3={var_explained[2]*100:.1f}% total={sum(var_explained)*100:.1f}%")
    return var_explained


def plot_tsne(embeddings, labels, save_path, title="", perplexity=30):
    """2D t-SNE scatter plot."""
    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else embeddings
    lab_np = labels.numpy() if torch.is_tensor(labels) else labels

    log(f"  Running t-SNE (perplexity={perplexity}, n={len(emb_np)})...")
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                max_iter=1000, init='pca', learning_rate='auto')
    emb_2d = tsne.fit_transform(emb_np)

    unique_labels = sorted(np.unique(lab_np))
    cmap = plt.cm.get_cmap('tab20', max(len(unique_labels), 13))

    fig, ax = plt.subplots(figsize=(14, 10))
    for i, lid in enumerate(unique_labels):
        mask = lab_np == lid
        name = REGION_ID_TO_NAME.get(int(lid), f"C{lid}")
        ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], c=[cmap(i)],
                   label=f"{name} ({mask.sum()})", alpha=0.5, s=10)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title(f'{title} t-SNE')
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    log(f"  t-SNE done.")


def plot_confusion(labels, preds, save_path, title=""):
    unique = sorted(np.unique(np.concatenate([labels, preds])))
    names = [REGION_ID_TO_NAME.get(int(l), f"C{l}") for l in unique]
    cm = confusion_matrix(labels, preds, labels=unique)
    n_cls = len(unique)

    if n_cls > 40:
        # Large CM: no annotations, larger figure, smaller font for tick labels
        fig_size = max(16, n_cls * 0.16)
        fig, ax = plt.subplots(figsize=(fig_size, fig_size))
        # Normalize for better color contrast with many classes
        cm_norm = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm = cm_norm / row_sums
        sns.heatmap(cm_norm, annot=False, cmap='Blues',
                    xticklabels=names, yticklabels=names, ax=ax,
                    vmin=0, vmax=1, cbar_kws={'label': 'Recall (row-normalized)'})
        ax.set_xticklabels(names, fontsize=5, rotation=90)
        ax.set_yticklabels(names, fontsize=5, rotation=0)
    else:
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=names, yticklabels=names, ax=ax)

    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'{title} Confusion Matrix ({n_cls} classes)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    # Save raw CM as CSV for analysis
    csv_path = save_path.replace('.png', '.csv')
    import pandas as pd
    pd.DataFrame(cm, index=names, columns=names).to_csv(csv_path)


# ===================== Additional Analysis Plots ===================== #

def plot_class_distribution(train_labels, val_labels, test_labels, save_path, title=""):
    """Bar chart of sample counts per class across splits."""
    import pandas as pd

    def _count(labels):
        labs = labels.numpy() if torch.is_tensor(labels) else np.asarray(labels)
        unique, counts = np.unique(labs, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist()))

    train_c, val_c, test_c = _count(train_labels), _count(val_labels), _count(test_labels)
    all_classes = sorted(set(train_c) | set(val_c) | set(test_c))
    names = [REGION_ID_TO_NAME.get(c, f"C{c}") for c in all_classes]
    n_cls = len(all_classes)

    train_vals = [train_c.get(c, 0) for c in all_classes]
    val_vals = [val_c.get(c, 0) for c in all_classes]
    test_vals = [test_c.get(c, 0) for c in all_classes]

    if n_cls > 40:
        # Sort by total count descending, horizontal layout
        totals = [t + v + te for t, v, te in zip(train_vals, val_vals, test_vals)]
        order = np.argsort(totals)[::-1]
        names = [names[i] for i in order]
        train_vals = [train_vals[i] for i in order]
        val_vals = [val_vals[i] for i in order]
        test_vals = [test_vals[i] for i in order]

        fig_h = max(10, n_cls * 0.2)
        fig, ax = plt.subplots(figsize=(10, fig_h))
        y = np.arange(n_cls)
        h = 0.25
        ax.barh(y - h, train_vals, h, label='Train', color='#2196F3')
        ax.barh(y, val_vals, h, label='Val', color='#FF9800')
        ax.barh(y + h, test_vals, h, label='Test', color='#4CAF50')
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=6)
        ax.set_xlabel('Sample Count')
        ax.invert_yaxis()
    else:
        fig, ax = plt.subplots(figsize=(max(14, n_cls * 0.4), 6))
        x = np.arange(n_cls)
        w = 0.25
        ax.bar(x - w, train_vals, w, label='Train', color='#2196F3')
        ax.bar(x, val_vals, w, label='Val', color='#FF9800')
        ax.bar(x + w, test_vals, w, label='Test', color='#4CAF50')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Sample Count')

    ax.set_title(f'{title} Class Distribution ({n_cls} classes)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    # Save CSV
    csv_path = save_path.replace('.png', '.csv')
    pd.DataFrame({
        'class': [REGION_ID_TO_NAME.get(c, f"C{c}") for c in all_classes],
        'train': [train_c.get(c, 0) for c in all_classes],
        'val': [val_c.get(c, 0) for c in all_classes],
        'test': [test_c.get(c, 0) for c in all_classes],
    }).to_csv(csv_path, index=False)


def _compute_topk_balanced(logits_t, labels_t, max_k):
    """Return list of balanced top-K accuracies for K=1..max_k."""
    ks = list(range(1, max_k + 1))
    unique_classes = labels_t.unique()
    bal_accs = []
    for k in ks:
        topk_preds = logits_t.topk(k, dim=1).indices
        correct = (topk_preds == labels_t.unsqueeze(1)).any(dim=1)
        per_class = []
        for c in unique_classes:
            mask = labels_t == c
            if mask.sum() > 0:
                per_class.append(correct[mask].float().mean().item())
        bal_accs.append(np.mean(per_class) * 100)
    return ks, bal_accs


def plot_topk_accuracy(val_logits, val_labels, save_path, title="", max_k=10,
                       test_logits=None, test_labels=None):
    """Top-K balanced accuracy curve (val + test) from K=1 to max_k."""
    def _to_tensor(x, dtype=None):
        if torch.is_tensor(x):
            return x
        return torch.tensor(x, dtype=dtype)

    val_logits_t = _to_tensor(val_logits)
    val_labels_t = _to_tensor(val_labels, dtype=torch.long)
    n_cls = val_logits_t.shape[1]
    max_k = min(max_k, n_cls)

    ks, val_accs = _compute_topk_balanced(val_logits_t, val_labels_t, max_k)

    has_test = test_logits is not None and test_labels is not None
    if has_test:
        test_logits_t = _to_tensor(test_logits)
        test_labels_t = _to_tensor(test_labels, dtype=torch.long)
        _, test_accs = _compute_topk_balanced(test_logits_t, test_labels_t, max_k)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, val_accs, 'o-', linewidth=2, markersize=6, color='#2196F3', label='Val')
    ax.fill_between(ks, val_accs, alpha=0.08, color='#2196F3')
    for k, acc in zip(ks, val_accs):
        ax.annotate(f'{acc:.1f}%', (k, acc), textcoords="offset points",
                    xytext=(0, 10), ha='center', fontsize=7, color='#2196F3')

    if has_test:
        ax.plot(ks, test_accs, 's--', linewidth=2, markersize=5, color='#FF5722', label='Test')
        for k, acc in zip(ks, test_accs):
            ax.annotate(f'{acc:.1f}%', (k, acc), textcoords="offset points",
                        xytext=(0, -14), ha='center', fontsize=7, color='#FF5722')

    ax.set_xlabel('K')
    ax.set_ylabel('Top-K Balanced Accuracy (%)')
    ax.set_title(f'{title} Top-K Balanced Accuracy')
    ax.set_xticks(ks)
    ax.set_ylim(0, 105)
    random_acc = 100 / max(n_cls, 1)
    ax.axhline(y=random_acc, color='gray', linestyle='--', alpha=0.5,
               label=f'Random ({random_acc:.1f}%)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_embedding_similarity(embeddings, labels, save_path, title=""):
    """Heatmap of class-mean cosine similarity in embedding space."""
    emb = embeddings.numpy() if torch.is_tensor(embeddings) else np.asarray(embeddings)
    lab = labels.numpy() if torch.is_tensor(labels) else np.asarray(labels)

    unique_classes = sorted(np.unique(lab))
    names = [REGION_ID_TO_NAME.get(int(c), f"C{c}") for c in unique_classes]

    # Compute class centroids
    centroids = []
    for c in unique_classes:
        mask = lab == c
        centroid = emb[mask].mean(axis=0)
        centroids.append(centroid)
    centroids = np.stack(centroids)

    # Cosine similarity
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    norms[norms == 0] = 1
    centroids_norm = centroids / norms
    sim = centroids_norm @ centroids_norm.T

    n_cls = len(unique_classes)
    fig_size = max(10, n_cls * 0.12)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    sns.heatmap(sim, xticklabels=names, yticklabels=names, ax=ax,
                vmin=-1, vmax=1, cmap='RdBu_r', center=0,
                annot=(n_cls <= 30), fmt='.2f' if n_cls <= 30 else '')
    tick_fs = 5 if n_cls > 40 else 8
    ax.set_xticklabels(names, fontsize=tick_fs, rotation=90)
    ax.set_yticklabels(names, fontsize=tick_fs, rotation=0)
    ax.set_title(f'{title} Embedding Cosine Similarity ({n_cls} classes)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()



def plot_precision_recall_f1(labels, preds, save_path, title=""):
    """Per-class precision, recall, F1 as grouped bar chart."""
    from sklearn.metrics import precision_recall_fscore_support

    lab = labels if isinstance(labels, np.ndarray) else np.asarray(labels)
    pred = preds if isinstance(preds, np.ndarray) else np.asarray(preds)

    unique = sorted(np.unique(np.concatenate([lab, pred])))
    names = [REGION_ID_TO_NAME.get(int(c), f"C{c}") for c in unique]
    n_cls = len(unique)

    prec, rec, f1, support = precision_recall_fscore_support(
        lab, pred, labels=unique, zero_division=0)

    # Sort by F1 descending
    order = np.argsort(f1)[::-1]
    names = [names[i] for i in order]
    prec = prec[order]
    rec = rec[order]
    f1 = f1[order]
    support = support[order]

    if n_cls > 40:
        fig_h = max(10, n_cls * 0.22)
        fig, ax = plt.subplots(figsize=(10, fig_h))
        y = np.arange(n_cls)
        h = 0.25
        ax.barh(y - h, prec * 100, h, label='Precision', color='#2196F3')
        ax.barh(y, rec * 100, h, label='Recall', color='#FF9800')
        ax.barh(y + h, f1 * 100, h, label='F1', color='#4CAF50')
        ax.set_yticks(y)
        ax.set_yticklabels([f"{n} (n={s})" for n, s in zip(names, support)], fontsize=5)
        ax.set_xlabel('Score (%)')
        ax.invert_yaxis()
    else:
        fig, ax = plt.subplots(figsize=(max(14, n_cls * 0.5), 6))
        x = np.arange(n_cls)
        w = 0.25
        ax.bar(x - w, prec * 100, w, label='Precision', color='#2196F3')
        ax.bar(x, rec * 100, w, label='Recall', color='#FF9800')
        ax.bar(x + w, f1 * 100, w, label='F1', color='#4CAF50')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Score (%)')

    random_baseline = 100 / max(n_cls, 1)
    if n_cls > 40:
        ax.axvline(x=random_baseline, color='red', linestyle='--', alpha=0.5,
                   label=f'Random ({random_baseline:.1f}%)')
    else:
        ax.axhline(y=random_baseline, color='red', linestyle='--', alpha=0.5,
                   label=f'Random ({random_baseline:.1f}%)')
    ax.set_title(f'{title} Per-Class P/R/F1 ({n_cls} classes)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    # CSV
    import pandas as pd
    csv_path = save_path.replace('.png', '.csv')
    pd.DataFrame({
        'class': names, 'precision': prec, 'recall': rec, 'f1': f1, 'support': support,
    }).to_csv(csv_path, index=False)


def plot_psd_per_region(dataloader, labels_all, save_path, title="", max_samples_per_class=200):
    """Power spectral density (Welch) per region from raw LFP signals.

    Expects dataloader to yield (waveform, label, [coords]) tuples at 1250 Hz.
    """
    from scipy.signal import welch

    lab = labels_all.numpy() if torch.is_tensor(labels_all) else np.asarray(labels_all)
    unique_classes = sorted(np.unique(lab))
    n_cls = len(unique_classes)
    names = [REGION_ID_TO_NAME.get(int(c), f"C{c}") for c in unique_classes]

    # Collect raw waveforms per class (subsample for speed)
    class_waveforms = {c: [] for c in unique_classes}
    class_counts = {c: 0 for c in unique_classes}
    sample_idx = 0

    for batch in dataloader:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            waveforms, batch_labels = batch[0], batch[1]
        else:
            continue
        batch_labels_np = batch_labels.numpy() if torch.is_tensor(batch_labels) else np.asarray(batch_labels)
        for i in range(len(batch_labels_np)):
            c = int(batch_labels_np[i])
            if c in class_waveforms and class_counts[c] < max_samples_per_class:
                class_waveforms[c].append(waveforms[i].numpy().squeeze())
                class_counts[c] += 1

        # Early exit if all classes have enough
        if all(class_counts[c] >= max_samples_per_class for c in unique_classes):
            break

    # Compute mean PSD per class
    fs = 1250  # native LFP sample rate
    class_psds = {}
    freqs = None
    for c in unique_classes:
        if not class_waveforms[c]:
            continue
        psds = []
        for wav in class_waveforms[c]:
            _nperseg = min(256, len(wav))
            f, pxx = welch(wav, fs=fs, nperseg=_nperseg, noverlap=_nperseg // 2)
            psds.append(pxx)
        class_psds[c] = np.mean(psds, axis=0)
        if freqs is None:
            freqs = f

    if freqs is None:
        log("[PSD] No waveforms collected, skipping")
        return

    # Plot: for many classes, use a colormap and show top/bottom by total power
    if n_cls > 20:
        # Show top-10 + bottom-5 by total power
        total_power = {c: class_psds[c].sum() for c in class_psds}
        sorted_by_power = sorted(total_power.items(), key=lambda x: x[1], reverse=True)
        show_classes = [c for c, _ in sorted_by_power[:10]] + [c for c, _ in sorted_by_power[-5:]]
        subtitle = f" (top-10 + bottom-5 of {n_cls} by total power)"
    else:
        show_classes = list(class_psds.keys())
        subtitle = ""

    cmap = plt.cm.get_cmap('tab20', len(show_classes))
    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, c in enumerate(show_classes):
        name = REGION_ID_TO_NAME.get(int(c), f"C{c}")
        ax.semilogy(freqs, class_psds[c], color=cmap(idx), alpha=0.8, linewidth=1.5, label=name)

    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('PSD (V²/Hz)')
    ax.set_title(f'{title} Power Spectral Density{subtitle}')
    ax.set_xlim(0, 200)  # LFP interesting range
    ax.legend(fontsize=7, ncol=2 if len(show_classes) > 10 else 1,
              loc='upper right', bbox_to_anchor=(1.25, 1.0))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    # Save all PSDs as npz
    npz_path = save_path.replace('.png', '.npz')
    psd_data = {'freqs': freqs}
    for c in class_psds:
        name = REGION_ID_TO_NAME.get(int(c), f"C{c}")
        psd_data[f"psd_{name}"] = class_psds[c]
    np.savez_compressed(npz_path, **psd_data)


# ===================== Probe Training (with per-epoch logging) ===================== #

def train_probe(train_emb, train_labels, val_emb, val_labels,
                test_emb, test_labels, head, device,
                epochs=100, lr=1e-3, weight_decay=1e-4, mode_name="linear",
                output_dir=""):
    """Train a classifier head on frozen embeddings with per-epoch W&B logging."""
    head = head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    criterion_unreduced = nn.CrossEntropyLoss(reduction='none')
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(train_emb.to(device), train_labels.long().to(device))
    train_loader = DataLoader(train_ds, batch_size=1024, shuffle=True)

    val_emb_d = val_emb.to(device)
    val_labels_d = val_labels.long().to(device)

    best_val_bal_acc = -1.0
    best_state = None

    for epoch in range(epochs):
        # ---- Train ---- #
        head.train()
        epoch_loss = 0.0
        all_train_logits, all_train_labels = [], []

        for emb_batch, label_batch in train_loader:
            optimizer.zero_grad()
            logits = head(emb_batch)
            loss = criterion(logits, label_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            all_train_logits.append(logits.detach())
            all_train_labels.append(label_batch)

        scheduler.step()
        avg_train_loss = epoch_loss / len(train_loader)

        # Train metrics
        all_train_logits = torch.cat(all_train_logits)
        all_train_labels_t = torch.cat(all_train_labels)
        train_preds = all_train_logits.argmax(1).cpu().numpy()
        train_labels_np = all_train_labels_t.cpu().numpy()
        train_acc = accuracy_score(train_labels_np, train_preds)
        train_bal_acc = balanced_accuracy_score(train_labels_np, train_preds)
        train_region = compute_region_metrics(
            train_preds, train_labels_np, criterion=criterion,
            logits=all_train_logits)

        # ---- Val ---- #
        head.eval()
        with torch.no_grad():
            val_logits = head(val_emb_d)
            val_loss = criterion(val_logits, val_labels_d).item()
            val_preds = val_logits.argmax(1).cpu().numpy()
            val_labels_np = val_labels.numpy()

        val_acc = accuracy_score(val_labels_np, val_preds)
        val_bal_acc = balanced_accuracy_score(val_labels_np, val_preds)
        val_region = compute_region_metrics(
            val_preds, val_labels_np, criterion=criterion,
            logits=val_logits)

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}

        # ---- W&B per-epoch ---- #
        log_dict = {
            f"{mode_name}/train_loss": avg_train_loss,
            f"{mode_name}/val_loss": val_loss,
            f"{mode_name}/train_acc": train_acc,
            f"{mode_name}/train_bal_acc": train_bal_acc,
            f"{mode_name}/val_acc": val_acc,
            f"{mode_name}/val_bal_acc": val_bal_acc,
            f"{mode_name}/epoch": epoch + 1,
        }
        for rname, racc in train_region["per_region_acc"].items():
            log_dict[f"{mode_name}/train_region_acc/{rname}"] = racc
        for rname, rloss in train_region["per_region_loss"].items():
            log_dict[f"{mode_name}/train_region_loss/{rname}"] = rloss
        for rname, racc in val_region["per_region_acc"].items():
            log_dict[f"{mode_name}/val_region_acc/{rname}"] = racc
        for rname, rloss in val_region["per_region_loss"].items():
            log_dict[f"{mode_name}/val_region_loss/{rname}"] = rloss
        _wandb_log(log_dict)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            log(f"  [{mode_name}] ep {epoch+1}/{epochs}: "
                f"train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
                f"train_bal_acc={train_bal_acc*100:.1f}% val_bal_acc={val_bal_acc*100:.1f}% "
                f"(best={best_val_bal_acc*100:.1f}%)")

    # ---- Save best checkpoint ---- #
    if output_dir and best_state is not None:
        ckpt_path = os.path.join(output_dir, f"best_{mode_name}_head.pt")
        torch.save({"head_state_dict": best_state, "mode": mode_name,
                     "val_bal_acc": best_val_bal_acc, "hidden_dim": train_emb.shape[1]}, ckpt_path)
        log(f"  Saved best {mode_name} head to {ckpt_path}")

    # ---- Best model → evaluate all splits ---- #
    head.load_state_dict(best_state)
    head.eval()

    split_results = {}
    for split_name, split_emb, split_labels in [
        ("train", train_emb, train_labels),
        ("val", val_emb, val_labels),
        ("test", test_emb, test_labels),
    ]:
        with torch.no_grad():
            logits = head(split_emb.to(device))
            preds = logits.argmax(1).cpu().numpy()
            labels_np = split_labels.numpy()
        region = compute_region_metrics(preds, labels_np, criterion=criterion, logits=logits)
        split_results[split_name] = {
            "logits": logits.cpu(),
            "preds": preds,
            "labels": labels_np,
            "acc": accuracy_score(labels_np, preds),
            "bal_acc": balanced_accuracy_score(labels_np, preds),
            "per_class_acc": region["per_region_acc"],
        }

    # Log test region metrics
    test_region_acc = split_results["test"]["per_class_acc"]
    test_preds = split_results["test"]["preds"]
    test_labels_np = split_results["test"]["labels"]
    test_logits = split_results["test"]["logits"]

    test_log = {}
    for rname, racc in test_region_acc.items():
        test_log[f"{mode_name}/test_region_acc/{rname}"] = racc
    _wandb_log(test_log)

    # Plot test + val region accuracy bar charts
    if test_region_acc:
        racc_path = os.path.join(output_dir, f"region_acc_{mode_name}_test.png")
        plot_region_accuracy(test_region_acc, racc_path,
                             title=f"Whisper {mode_name.title()} Test")
        _wandb_image(racc_path, f"{mode_name}/test_region_acc_chart")
    val_region_acc = split_results["val"]["per_class_acc"]
    if val_region_acc:
        racc_path = os.path.join(output_dir, f"region_acc_{mode_name}_val.png")
        plot_region_accuracy(val_region_acc, racc_path,
                             title=f"Whisper {mode_name.title()} Val")
        _wandb_image(racc_path, f"{mode_name}/val_region_acc_chart")

    # ---- Projection layer PCA + t-SNE (for MLP head) ---- #
    if hasattr(head, 'project'):
        with torch.no_grad():
            val_proj = head.project(val_emb.to(device)).cpu()

        proj_pca_path = os.path.join(output_dir, f"pca_proj_{mode_name}.png")
        plot_pca_3d(val_proj, val_labels, proj_pca_path,
                    title=f"Whisper {mode_name.title()} Projection (128d)")
        _wandb_image(proj_pca_path, f"pca/proj_{mode_name}")

        proj_tsne_path = os.path.join(output_dir, f"tsne_proj_{mode_name}.png")
        plot_tsne(val_proj, val_labels, proj_tsne_path,
                  title=f"Whisper {mode_name.title()} Projection (128d)")
        _wandb_image(proj_tsne_path, f"tsne/proj_{mode_name}")

    return {
        "val_acc": split_results["val"]["acc"],
        "val_bal_acc": best_val_bal_acc,
        "test_acc": accuracy_score(test_labels_np, test_preds),
        "test_bal_acc": balanced_accuracy_score(test_labels_np, test_preds),
        "test_f1": f1_score(test_labels_np, test_preds, average='weighted'),
        "test_preds": test_preds,
        "test_labels": test_labels_np,
        "test_region_acc": test_region_acc,
        "test_per_class_acc": test_region_acc,
        "test_logits": test_logits,
        "train_acc": split_results["train"]["acc"],
        "train_bal_acc": split_results["train"]["bal_acc"],
        "train_preds": split_results["train"]["preds"],
        "train_labels": split_results["train"]["labels"],
        "train_per_class_acc": split_results["train"]["per_class_acc"],
        "val_preds": split_results["val"]["preds"],
        "val_labels": split_results["val"]["labels"],
        "val_per_class_acc": split_results["val"]["per_class_acc"],
        "val_logits": split_results["val"]["logits"],
        "train_logits": split_results["train"]["logits"],
    }


# ===================== Fine-tuning (with per-epoch logging) ===================== #

class FineTuneModel(nn.Module):
    def __init__(self, backbone, hidden_dim, num_classes, dropout=0.3, head=None):
        super().__init__()
        self.backbone = backbone
        self.head = head if head is not None else MLPHead(hidden_dim, num_classes, dropout=dropout)

    def forward(self, input_values):
        emb = self.backbone.encode(input_values)
        return self.head(emb)


def finetune_train(backbone, train_loader, val_loader, test_loader,
                   device, hidden_dim, num_classes,
                   unfreeze_layers=4, epochs=30, lr_head=1e-3, lr_backbone=1e-5,
                   weight_decay=1e-4, output_dir="", mode_prefix="finetune",
                   head=None, save_epoch_embeddings=False):
    """End-to-end fine-tuning with per-epoch W&B logging."""
    encoder_layers = backbone.encoder.layers
    n_layers = len(encoder_layers)

    if unfreeze_layers >= n_layers:
        # Full finetune: unfreeze everything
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
    total_params = sum(p.numel() for p in backbone.parameters())
    unfreeze_desc = "ALL" if unfreeze_layers >= n_layers else ("0 (frozen)" if unfreeze_layers == 0 else f"last {unfreeze_layers}")
    log(f"  Unfroze {unfreeze_desc}/{n_layers} layers: "
        f"{unfrozen:,}/{total_params:,} params trainable ({100*unfrozen/total_params:.1f}%)")

    # Enable gradient checkpointing to reduce VRAM usage during backprop
    if hasattr(backbone, 'encoder') and hasattr(backbone.encoder, 'gradient_checkpointing_enable'):
        backbone.encoder.gradient_checkpointing_enable()
        log("  Gradient checkpointing enabled")
    elif hasattr(backbone, 'gradient_checkpointing_enable'):
        backbone.gradient_checkpointing_enable()
        log("  Gradient checkpointing enabled")

    model = FineTuneModel(backbone, hidden_dim, num_classes, head=head).to(device)

    backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=weight_decay)

    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    best_val_bal_acc = -1.0
    best_head_state = None
    best_backbone_state = None
    start_epoch = 0

    # ---- Epoch-level resume (survives SLURM preemption) ---- #
    epoch_ckpt_path = os.path.join(output_dir, f"{mode_prefix}_epoch_ckpt.pt") if output_dir else None
    if epoch_ckpt_path and os.path.exists(epoch_ckpt_path):
        try:
            ckpt = torch.load(epoch_ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_val_bal_acc = ckpt["best_val_bal_acc"]
            best_head_state = ckpt.get("best_head_state")
            best_backbone_state = ckpt.get("best_backbone_state")
            log(f"  Resumed {mode_prefix} from epoch {start_epoch}/{epochs} "
                f"(best_val_bal_acc={best_val_bal_acc*100:.1f}%)")
        except Exception as e:
            log(f"  WARNING: Failed to load epoch checkpoint ({e}), starting from scratch")
            start_epoch = 0

    for epoch in range(start_epoch, epochs):
        # ---- Train ---- #
        model.train()
        epoch_loss = 0.0
        all_preds, all_labels_ep = [], []

        all_train_logits = []
        for batch in train_loader:
            waveforms, labels = batch[0], batch[1]
            # Filter out invalid atlas labels (-1 = no annotation at this depth)
            valid = labels >= 0
            if not valid.all():
                waveforms = waveforms[valid]
                labels = labels[valid]
                if waveforms.size(0) == 0:
                    continue
            waveforms = waveforms.float().to(device, non_blocking=True)
            waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
            labels = labels.long().to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits = model(waveforms)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            all_train_logits.append(logits.detach().float())
            all_preds.append(logits.argmax(1).detach().cpu().numpy())
            all_labels_ep.append(labels.cpu().numpy())

        scheduler.step()
        avg_train_loss = epoch_loss / len(train_loader)
        all_train_logits_t = torch.cat(all_train_logits)
        train_preds = np.concatenate(all_preds)
        train_labels_np = np.concatenate(all_labels_ep)
        train_labels_t = torch.tensor(train_labels_np, dtype=torch.long, device=device)
        train_acc = accuracy_score(train_labels_np, train_preds)
        train_bal_acc = balanced_accuracy_score(train_labels_np, train_preds)
        train_region = compute_region_metrics(
            train_preds, train_labels_np, criterion=criterion,
            logits=all_train_logits_t)

        # ---- Val ---- #
        model.eval()
        val_loss_sum, val_n = 0.0, 0
        val_preds_all, val_labels_all, val_logits_all = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for batch in val_loader:
                waveforms, labels = batch[0], batch[1]
                # Filter out invalid atlas labels
                valid = labels >= 0
                if not valid.all():
                    waveforms = waveforms[valid]
                    labels = labels[valid]
                    if waveforms.size(0) == 0:
                        continue
                waveforms = waveforms.float().to(device, non_blocking=True)
                waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                labels_d = labels.long().to(device) if torch.is_tensor(labels) else torch.tensor(labels, dtype=torch.long, device=device)

                logits = model(waveforms)
                val_loss_sum += criterion(logits, labels_d).item() * labels_d.size(0)
                val_n += labels_d.size(0)
                val_logits_all.append(logits.float())
                val_preds_all.append(logits.argmax(1).cpu().numpy())
                val_labels_all.append(labels.numpy() if torch.is_tensor(labels) else np.array(labels))

        val_loss = val_loss_sum / val_n
        val_logits_t = torch.cat(val_logits_all)
        val_preds_np = np.concatenate(val_preds_all)
        val_labels_np = np.concatenate(val_labels_all)
        val_labels_t = torch.tensor(val_labels_np, dtype=torch.long, device=device)
        val_acc = accuracy_score(val_labels_np, val_preds_np)
        val_bal_acc = balanced_accuracy_score(val_labels_np, val_preds_np)
        val_region = compute_region_metrics(
            val_preds_np, val_labels_np, criterion=criterion,
            logits=val_logits_t)

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_head_state = {k: v.clone() for k, v in model.head.state_dict().items()}
            best_backbone_state = {k: v.clone() for k, v in backbone.state_dict().items()}

        # ---- Save per-epoch embeddings + projections ---- #
        if save_epoch_embeddings and output_dir:
            epoch_emb_dir = os.path.join(output_dir, "epoch_embeddings")
            os.makedirs(epoch_emb_dir, exist_ok=True)
            model.eval()
            has_proj = hasattr(model.head, 'project')
            for split_name, loader in [("val", val_loader), ("test", test_loader)]:
                ep_embs, ep_projs, ep_labs = [], [], []
                with torch.no_grad(), torch.amp.autocast("cuda"):
                    for batch in loader:
                        waveforms, labels = batch[0], batch[1]
                        valid = labels >= 0
                        if not valid.all():
                            waveforms = waveforms[valid]
                            labels = labels[valid]
                            if waveforms.size(0) == 0:
                                continue
                        waveforms = waveforms.float().to(device, non_blocking=True)
                        waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                        emb = backbone.encode(waveforms)
                        ep_embs.append(emb.float().cpu())
                        if has_proj:
                            ep_projs.append(model.head.project(emb).float().cpu())
                        ep_labs.append(labels if torch.is_tensor(labels) else torch.tensor(labels))
                if ep_embs:
                    save_dict = dict(
                        embeddings=torch.cat(ep_embs, 0).numpy(),
                        labels=torch.cat(ep_labs, 0).numpy(),
                    )
                    if has_proj:
                        save_dict["projections"] = torch.cat(ep_projs, 0).numpy()
                    np.savez_compressed(
                        os.path.join(epoch_emb_dir, f"{mode_prefix}_ep{epoch:03d}_{split_name}.npz"),
                        **save_dict)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                log(f"  Saved epoch {epoch} embeddings to {epoch_emb_dir}/")
            model.train()

        # ---- W&B per-epoch ---- #
        log_dict = {
            f"{mode_prefix}/train_loss": avg_train_loss,
            f"{mode_prefix}/val_loss": val_loss,
            f"{mode_prefix}/train_acc": train_acc,
            f"{mode_prefix}/train_bal_acc": train_bal_acc,
            f"{mode_prefix}/val_acc": val_acc,
            f"{mode_prefix}/val_bal_acc": val_bal_acc,
            f"{mode_prefix}/epoch": epoch + 1,
        }
        for rname, racc in train_region["per_region_acc"].items():
            log_dict[f"{mode_prefix}/train_region_acc/{rname}"] = racc
        for rname, rloss in train_region["per_region_loss"].items():
            log_dict[f"{mode_prefix}/train_region_loss/{rname}"] = rloss
        for rname, racc in val_region["per_region_acc"].items():
            log_dict[f"{mode_prefix}/val_region_acc/{rname}"] = racc
        for rname, rloss in val_region["per_region_loss"].items():
            log_dict[f"{mode_prefix}/val_region_loss/{rname}"] = rloss
        _wandb_log(log_dict)

        log(f"  [{mode_prefix}] ep {epoch+1}/{epochs}: "
            f"train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_bal_acc={train_bal_acc*100:.1f}% val_bal_acc={val_bal_acc*100:.1f}% "
            f"(best={best_val_bal_acc*100:.1f}%)")

        # ---- Save epoch checkpoint for resume (atomic write) ---- #
        if epoch_ckpt_path:
            tmp_ckpt_path = epoch_ckpt_path + ".tmp"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_bal_acc": best_val_bal_acc,
                "best_head_state": best_head_state,
                "best_backbone_state": best_backbone_state,
            }, tmp_ckpt_path)
            os.replace(tmp_ckpt_path, epoch_ckpt_path)

    # ---- Save best checkpoint ---- #
    if output_dir and best_head_state is not None:
        ckpt_path = os.path.join(output_dir, f"best_{mode_prefix}_checkpoint.pt")
        torch.save({
            "backbone_state_dict": best_backbone_state,
            "head_state_dict": best_head_state,
            "mode": mode_prefix,
            "val_bal_acc": best_val_bal_acc,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
            "unfreeze_layers": unfreeze_layers,
        }, ckpt_path)
        log(f"  Saved best {mode_prefix} checkpoint to {ckpt_path}")

    # Clean up epoch checkpoint — training loop done, best checkpoint saved above.
    # Note: if killed here before mode is marked complete in eval_progress.pt,
    # finetune reruns from scratch (acceptable — it already finished all epochs).
    if epoch_ckpt_path and os.path.exists(epoch_ckpt_path):
        os.remove(epoch_ckpt_path)

    # ---- Best model → evaluate all splits ---- #
    model.head.load_state_dict(best_head_state)
    backbone.load_state_dict(best_backbone_state)
    model.eval()

    split_results = {}
    for split_name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        s_preds, s_labels, s_logits = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for batch in loader:
                waveforms, labels = batch[0], batch[1]
                # Filter out invalid atlas labels
                valid = labels >= 0
                if not valid.all():
                    waveforms = waveforms[valid]
                    labels = labels[valid]
                    if waveforms.size(0) == 0:
                        continue
                waveforms = waveforms.float().to(device, non_blocking=True)
                waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                logits = model(waveforms)
                s_logits.append(logits.float())
                s_preds.append(logits.argmax(1).cpu().numpy())
                s_labels.append(labels.numpy() if torch.is_tensor(labels) else np.array(labels))
        preds_np = np.concatenate(s_preds)
        labels_np = np.concatenate(s_labels)
        logits_t = torch.cat(s_logits)
        region = compute_region_metrics(preds_np, labels_np, criterion=criterion, logits=logits_t)
        split_results[split_name] = {
            "preds": preds_np, "labels": labels_np, "logits": logits_t.cpu(),
            "acc": accuracy_score(labels_np, preds_np),
            "bal_acc": balanced_accuracy_score(labels_np, preds_np),
            "per_class_acc": region["per_region_acc"],
        }

    test_region_acc = split_results["test"]["per_class_acc"]
    test_preds = split_results["test"]["preds"]
    test_labels_np = split_results["test"]["labels"]

    # Log test region metrics
    test_log = {}
    for rname, racc in test_region_acc.items():
        test_log[f"{mode_prefix}/test_region_acc/{rname}"] = racc
    _wandb_log(test_log)

    # Region accuracy bar chart — test + val
    if test_region_acc:
        racc_path = os.path.join(output_dir, f"region_acc_{mode_prefix}_test.png")
        plot_region_accuracy(test_region_acc, racc_path,
                             title=f"Whisper {mode_prefix.title()} Test")
        _wandb_image(racc_path, f"{mode_prefix}/test_region_acc_chart")
    val_region_acc = split_results["val"]["per_class_acc"]
    if val_region_acc:
        racc_path = os.path.join(output_dir, f"region_acc_{mode_prefix}_val.png")
        plot_region_accuracy(val_region_acc, racc_path,
                             title=f"Whisper {mode_prefix.title()} Val")
        _wandb_image(racc_path, f"{mode_prefix}/val_region_acc_chart")

    # Projection layer PCA + t-SNE (using val set with best model)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    model.eval()

    # Extract all-split embeddings from best finetuned model and save
    emb_dir = os.path.join(output_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)
    has_project = hasattr(model.head, 'project')
    val_embs, val_projs, val_labs = None, None, None
    for split_name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        split_embs, split_projs, split_labs = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for batch in loader:
                waveforms, labels = batch[0], batch[1]
                waveforms = waveforms.float().to(device, non_blocking=True)
                waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                emb = backbone.encode(waveforms)
                split_embs.append(emb.cpu())
                if has_project:
                    proj = model.head.project(emb)
                    split_projs.append(proj.float().cpu())
                split_labs.append(labels if torch.is_tensor(labels) else torch.tensor(labels))
        split_embs = torch.cat(split_embs, 0)
        split_labs = torch.cat(split_labs, 0)
        save_dict = dict(embeddings=split_embs.numpy(), labels=split_labs.numpy())
        if has_project:
            split_projs = torch.cat(split_projs, 0)
            save_dict["projections"] = split_projs.numpy()
        np.savez(os.path.join(emb_dir, f"{mode_prefix}_{split_name}.npz"), **save_dict)
        if split_name == "val":
            val_embs, val_labs = split_embs, split_labs
            val_projs = split_projs if has_project else None
    log(f"  Saved {mode_prefix} embeddings (all splits) to {emb_dir}/")

    # Encoder embeddings PCA + t-SNE
    pca_enc_path = os.path.join(output_dir, f"pca_encoder_{mode_prefix}.png")
    plot_pca_3d(val_embs, val_labs, pca_enc_path, title=f"Whisper {mode_prefix.title()} Encoder")
    _wandb_image(pca_enc_path, f"pca/encoder_{mode_prefix}")

    tsne_enc_path = os.path.join(output_dir, f"tsne_encoder_{mode_prefix}.png")
    plot_tsne(val_embs, val_labs, tsne_enc_path, title=f"Whisper {mode_prefix.title()} Encoder")
    _wandb_image(tsne_enc_path, f"tsne/encoder_{mode_prefix}")

    # Projection layer PCA + t-SNE (only for heads with project() method)
    if val_projs is not None:
        pca_proj_path = os.path.join(output_dir, f"pca_proj_{mode_prefix}.png")
        plot_pca_3d(val_projs, val_labs, pca_proj_path, title=f"Whisper {mode_prefix.title()} Projection (128d)")
        _wandb_image(pca_proj_path, f"pca/proj_{mode_prefix}")

        tsne_proj_path = os.path.join(output_dir, f"tsne_proj_{mode_prefix}.png")
        plot_tsne(val_projs, val_labs, tsne_proj_path, title=f"Whisper {mode_prefix.title()} Projection (128d)")
        _wandb_image(tsne_proj_path, f"tsne/proj_{mode_prefix}")

    return {
        "val_acc": split_results["val"]["acc"],
        "val_bal_acc": best_val_bal_acc,
        "test_acc": accuracy_score(test_labels_np, test_preds),
        "test_bal_acc": balanced_accuracy_score(test_labels_np, test_preds),
        "test_f1": f1_score(test_labels_np, test_preds, average='weighted'),
        "test_preds": test_preds,
        "test_labels": test_labels_np,
        "test_region_acc": test_region_acc,
        "test_per_class_acc": test_region_acc,
        "test_logits": split_results["test"]["logits"],
        "train_acc": split_results["train"]["acc"],
        "train_bal_acc": split_results["train"]["bal_acc"],
        "train_preds": split_results["train"]["preds"],
        "train_labels": split_results["train"]["labels"],
        "train_per_class_acc": split_results["train"]["per_class_acc"],
        "train_logits": split_results["train"]["logits"],
        "val_preds": split_results["val"]["preds"],
        "val_labels": split_results["val"]["labels"],
        "val_per_class_acc": split_results["val"]["per_class_acc"],
        "val_logits": split_results["val"]["logits"],
    }


def _build_backbone(backbone_type, backbone_config, device, ssl_checkpoint=None):
    """Build backbone and optionally load SSL checkpoint."""
    if backbone_type == "whisper_distill":
        bb = WhisperDistillBackbone(backbone_config).to(device)
    elif backbone_type == "whisper_distpred":
        bb = WhisperDistPredBackbone(backbone_config).to(device)
    elif backbone_type == "wav2vec2":
        bb = Wav2Vec2Backbone(backbone_config).to(device)
    else:
        bb = WhisperBackbone(backbone_config).to(device)
    if ssl_checkpoint and backbone_type in ("whisper_distill", "whisper_distpred", "wav2vec2"):
        ckpt = torch.load(ssl_checkpoint, map_location=device, weights_only=False)
        state_dict = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
        bb.load_state_dict(state_dict, strict=False)
    return bb


# ===================== Main ===================== #

def main():
    parser = argparse.ArgumentParser(
        description="Whisper pretrained encoder → 13-class brain region decoding")
    parser.add_argument("--compact_data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_id", type=str, default="openai/whisper-base",
                        help="HuggingFace model ID (whisper-tiny, whisper-base, whisper-small)")
    parser.add_argument("--backbone", type=str, default="whisper",
                        choices=["whisper", "whisper_distill", "whisper_distpred", "wav2vec2"],
                        help="Backbone type: whisper, whisper_distill (SSL trained), whisper_distpred, or wav2vec2")
    parser.add_argument("--ssl_checkpoint", type=str, default=None,
                        help="Path to SSL checkpoint (.pt) for whisper_distill backbone")
    parser.add_argument("--mode", type=str, nargs="+", default=["all"],
                        choices=["linear", "quick_linear", "mlp", "finetune", "full_finetune",
                                 "xyz_knn", "xyz_mlp", "coords_oracle", "all"])
    parser.add_argument("--probe_epochs", type=int, default=100)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--finetune_epochs", type=int, default=30)
    parser.add_argument("--finetune_lr_head", type=float, default=1e-3)
    parser.add_argument("--finetune_lr_backbone", type=float, default=1e-5)
    parser.add_argument("--unfreeze_layers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--finetune_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--atlas_depth", type=int, default=None,
                        help="Atlas hierarchy depth for labels (e.g. 6). "
                             "If set, reads label_maps from metadata.pkl.")
    parser.add_argument("--save_epoch_embeddings", action="store_true",
                        help="Save encoder embeddings + projections at every epoch "
                             "during finetune/full_finetune modes")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    log(f"Device: {device}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    # Init wandb
    if wandb is not None:
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "lfp2vec_training"),
            entity=os.environ.get("WANDB_ENTITY", "${WANDB_ENTITY}"),
            group="whisper_region_decoding",
            name=f"{args.backbone}_{args.mode}_{args.model_id.split('/')[-1]}"
                 + ("_ssl" if args.ssl_checkpoint else ""),
            config=vars(args),
        )

    # Build backbone
    backbone_config = {
        "pretrained_model": args.model_id,
        "rand_init": False,
    }

    if args.backbone == "whisper_distill":
        log(f"Loading WhisperDistillBackbone from {args.model_id}...")
        backbone = WhisperDistillBackbone(backbone_config).to(device)
        if args.ssl_checkpoint:
            log(f"Loading SSL checkpoint: {args.ssl_checkpoint}")
            ckpt = torch.load(args.ssl_checkpoint, map_location=device, weights_only=False)
            state_dict = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
            backbone.load_state_dict(state_dict, strict=False)
            log(f"SSL checkpoint loaded successfully")
        log(f"WhisperDistillBackbone: {backbone.get_num_params(trainable_only=False):,} params, "
            f"hidden_dim={backbone.hidden_dim}")
    elif args.backbone == "whisper_distpred":
        log(f"Loading WhisperDistPredBackbone from {args.model_id}...")
        backbone = WhisperDistPredBackbone(backbone_config).to(device)
        if args.ssl_checkpoint:
            log(f"Loading checkpoint: {args.ssl_checkpoint}")
            ckpt = torch.load(args.ssl_checkpoint, map_location=device, weights_only=False)
            state_dict = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
            backbone.load_state_dict(state_dict, strict=False)
            log(f"Checkpoint loaded successfully")
        log(f"WhisperDistPredBackbone: {backbone.get_num_params(trainable_only=False):,} params, "
            f"hidden_dim={backbone.hidden_dim}")
    elif args.backbone == "wav2vec2":
        log(f"Loading Wav2Vec2Backbone from {args.model_id}...")
        backbone = Wav2Vec2Backbone(backbone_config).to(device)
        if args.ssl_checkpoint:
            log(f"Loading SSL checkpoint: {args.ssl_checkpoint}")
            ckpt = torch.load(args.ssl_checkpoint, map_location=device, weights_only=False)
            state_dict = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
            backbone.load_state_dict(state_dict, strict=False)
            log(f"SSL checkpoint loaded successfully")
        log(f"Wav2Vec2Backbone: {backbone.get_num_params(trainable_only=False):,} params, "
            f"hidden_dim={backbone.hidden_dim}")
    else:
        log(f"Loading WhisperBackbone from {args.model_id}...")
        backbone = WhisperBackbone(backbone_config).to(device)
        log(f"WhisperBackbone: {backbone.get_num_params(trainable_only=False):,} params, "
            f"hidden_dim={backbone.hidden_dim}")

    _hidden_dim = backbone.hidden_dim  # save before potential del

    # Load data
    from blind_localization.data.lazyloader_dataset import CompactDataset

    # gpu_resample=True: keep data at native 1250 Hz; preprocess_batch() resamples to 16 kHz on GPU.
    # Without this, CompactDataset CPU-resamples to 16 kHz AND preprocess_batch double-resamples.
    ds_kwargs = dict(include_labels=True, verbose=True, gpu_resample=True,
                     atlas_depth=args.atlas_depth)
    train_ds = CompactDataset(os.path.join(args.compact_data_path, "train"), **ds_kwargs)
    val_ds = CompactDataset(os.path.join(args.compact_data_path, "val"), **ds_kwargs)
    test_ds = CompactDataset(os.path.join(args.compact_data_path, "test"), **ds_kwargs)
    log(f"Data: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # Set NUM_CLASSES and REGION_ID_TO_NAME dynamically for atlas data
    global NUM_CLASSES, REGION_ID_TO_NAME
    if args.atlas_depth is not None and train_ds._atlas_label_maps:
        label_map = train_ds.effective_label_map  # global intersection map, contiguous 0..N-1
        NUM_CLASSES = len(label_map)
        REGION_ID_TO_NAME = {v: k for k, v in label_map.items()}
        log(f"Atlas depth {args.atlas_depth} (global intersection): {NUM_CLASSES} classes "
            f"(cumulative had {len(train_ds.cumulative_label_map)})")
        log(f"Classes: {list(label_map.keys())[:20]}{'...' if len(label_map) > 20 else ''}")
        # Verify all splits use the same global label map source
        sources = {split: ds.global_label_map_source
                   for split, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]}
        log(f"Label map sources: {sources}")
        unique_sources = set(sources.values())
        if len(unique_sources) > 1:
            raise RuntimeError(
                f"Datasets use different global label maps: {sources}. "
                f"All splits must use the same label map family."
            )

    _loader_kw = dict(num_workers=args.num_workers, pin_memory=True)
    if args.num_workers > 0:
        _loader_kw.update(prefetch_factor=4, persistent_workers=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **_loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **_loader_kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **_loader_kw)

    if "all" in args.mode:
        run_modes = ["linear", "quick_linear", "mlp", "finetune", "full_finetune",
                     "xyz_knn", "xyz_mlp", "coords_oracle"]
    else:
        run_modes = args.mode
    all_results = {}

    # ---- Resume support ---- #
    _progress_path = os.path.join(args.output_dir, "eval_progress.pt")
    _emb_cache_path = os.path.join(args.output_dir, "eval_embeddings_cache.pt")
    _completed_modes = set()

    if os.path.exists(_progress_path):
        log(f"Found progress checkpoint: {_progress_path}")
        _progress = torch.load(_progress_path, map_location="cpu", weights_only=False)
        all_results = _progress.get("all_results", {})
        _completed_modes = set(_progress.get("completed_modes", []))
        log(f"Resuming — completed modes: {_completed_modes}")
        # Restore logits to tensors (they get saved as tensors)
        for _mk, _mv in all_results.items():
            for _lk in ["test_logits", "val_logits", "train_logits"]:
                if _lk in _mv and not torch.is_tensor(_mv[_lk]):
                    _mv[_lk] = torch.tensor(_mv[_lk])

    def _save_progress():
        """Save completed modes + results for resume."""
        torch.save({
            "all_results": all_results,
            "completed_modes": list(_completed_modes),
        }, _progress_path)
        log(f"Progress saved ({len(_completed_modes)} modes done)")

    def _mode_done(mode_name):
        """Mark a mode as completed and save progress."""
        _completed_modes.add(mode_name)
        _save_progress()

    def _add_probabilistic(mode_name, results):
        """Compute and log probabilistic metrics + radar/reliability plots."""
        if "test_logits" not in results:
            return
        test_logits = results["test_logits"]
        test_labels_t = torch.tensor(results["test_labels"], dtype=torch.long)
        prob_metrics = compute_probabilistic_metrics(test_logits, test_labels_t)
        results["prob_metrics"] = prob_metrics

        log(f"  [{mode_name}] ECE={prob_metrics['ece']:.4f}  "
            f"Brier={prob_metrics['brier_score']:.4f}  "
            f"Entropy={prob_metrics['mean_entropy']:.4f}  "
            f"Confidence={prob_metrics['mean_confidence']:.4f}")

        _wandb_log({
            f"{mode_name}/test_ece": prob_metrics["ece"],
            f"{mode_name}/test_brier": prob_metrics["brier_score"],
            f"{mode_name}/test_entropy": prob_metrics["mean_entropy"],
            f"{mode_name}/test_confidence": prob_metrics["mean_confidence"],
        })

        # Radar plot — test + val
        if results.get("test_region_acc"):
            radar_path = os.path.join(args.output_dir, f"radar_{mode_name}_test.png")
            plot_radar_accuracy(results["test_region_acc"], radar_path,
                                title=f"Whisper {mode_name.title()} Test")
            _wandb_image(radar_path, f"{mode_name}/radar_test")
        if results.get("val_per_class_acc"):
            radar_val_path = os.path.join(args.output_dir, f"radar_{mode_name}_val.png")
            plot_radar_accuracy(results["val_per_class_acc"], radar_val_path,
                                title=f"Whisper {mode_name.title()} Val")
            _wandb_image(radar_val_path, f"{mode_name}/radar_val")

        # Reliability diagram
        rel_path = os.path.join(args.output_dir, f"reliability_{mode_name}.png")
        plot_reliability_diagram(test_logits, test_labels_t, rel_path,
                                 title=f"Whisper {mode_name.title()}")
        _wandb_image(rel_path, f"{mode_name}/reliability_diagram")

    # ---- Modes that need embedding extraction (XYZ/coords modes) ---- #
    extract_modes = {"quick_linear", "xyz_knn", "xyz_mlp", "coords_oracle"}
    if extract_modes & set(run_modes):
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

        log("Extracting embeddings (frozen Whisper encoder)...")
        t0 = time.time()
        train_emb, train_labels, train_coords, train_xyz_preds = extract_embeddings(backbone, train_loader, device)
        val_emb, val_labels, val_coords, val_xyz_preds = extract_embeddings(backbone, val_loader, device)
        test_emb, test_labels, test_coords, test_xyz_preds = extract_embeddings(backbone, test_loader, device)
        log(f"Done in {time.time()-t0:.1f}s: train={train_emb.shape}, "
            f"val={val_emb.shape}, test={test_emb.shape}")
        if train_xyz_preds is not None:
            log(f"  XYZ predictions available: train={train_xyz_preds.shape}")
        if train_coords is not None:
            log(f"  True coords available: train={train_coords.shape}")

        # Save extracted embeddings to disk
        emb_dir = os.path.join(args.output_dir, "embeddings")
        os.makedirs(emb_dir, exist_ok=True)
        for split_name, emb, lbls in [("train", train_emb, train_labels),
                                        ("val", val_emb, val_labels),
                                        ("test", test_emb, test_labels)]:
            np.savez(os.path.join(emb_dir, f"frozen_{split_name}.npz"),
                     embeddings=emb.numpy(), labels=lbls.numpy())
        if train_coords is not None:
            for split_name, coords in [("train", train_coords), ("val", val_coords), ("test", test_coords)]:
                np.savez(os.path.join(emb_dir, f"coords_{split_name}.npz"),
                         coords=coords.numpy())
        if train_xyz_preds is not None:
            for split_name, xyz in [("train", train_xyz_preds), ("val", val_xyz_preds), ("test", test_xyz_preds)]:
                np.savez(os.path.join(emb_dir, f"xyz_preds_{split_name}.npz"),
                         xyz_preds=xyz.numpy())
        log(f"  Saved embeddings to {emb_dir}/")

        # PCA + t-SNE of raw encoder embeddings
        pca_path = os.path.join(args.output_dir, "pca_encoder.png")
        plot_pca_3d(val_emb, val_labels, pca_path, title="Whisper Encoder (pretrained)")
        _wandb_image(pca_path, "pca/encoder_pretrained")

        tsne_path = os.path.join(args.output_dir, "tsne_encoder.png")
        plot_tsne(val_emb, val_labels, tsne_path, title="Whisper Encoder (pretrained)")
        _wandb_image(tsne_path, "tsne/encoder_pretrained")

        if "quick_linear" in run_modes:
            log("=" * 40 + " QUICK LINEAR PROBE (matches training recipe) " + "=" * 40)
            # Matches _quick_linear_probe in train_ssl.py: no scheduler, 20 epochs, fixed lr=1e-3
            ql_head = nn.Linear(backbone.hidden_dim, NUM_CLASSES).to(device)
            ql_opt = torch.optim.AdamW(ql_head.parameters(), lr=1e-3, weight_decay=1e-4)
            ql_criterion = nn.CrossEntropyLoss()
            ql_best_val_acc = -1.0
            ql_best_bal_acc = -1.0
            ql_best_preds = None
            ql_best_state = {k: v.cpu().clone() for k, v in ql_head.state_dict().items()}
            for ep in range(20):
                ql_head.train()
                indices = torch.randperm(len(train_emb))
                for start in range(0, len(train_emb), 256):
                    idx = indices[start:start + 256]
                    logits = ql_head(train_emb[idx].to(device))
                    loss = ql_criterion(logits, train_labels[idx].long().to(device))
                    ql_opt.zero_grad()
                    loss.backward()
                    ql_opt.step()
                ql_head.eval()
                with torch.no_grad():
                    val_logits = ql_head(val_emb.to(device))
                    val_preds = val_logits.argmax(1).cpu()
                    val_acc = (val_preds == val_labels).float().mean().item()
                    val_bal_acc = balanced_accuracy_score(val_labels.numpy(), val_preds.numpy())
                    if val_bal_acc > ql_best_bal_acc:
                        ql_best_val_acc = val_acc
                        ql_best_preds = val_preds.clone()
                        ql_best_bal_acc = val_bal_acc
                        ql_best_state = {k: v.cpu().clone() for k, v in ql_head.state_dict().items()}
                if (ep + 1) % 5 == 0:
                    log(f"  [quick_linear] ep {ep+1}/20: val_acc={val_acc*100:.2f}% val_bal_acc={val_bal_acc*100:.2f}%")
            # Evaluate all splits with best model state
            ql_head.load_state_dict(ql_best_state)
            ql_head.eval()
            ql_split_results = {}
            for ql_sname, ql_semb, ql_slab in [
                ("train", train_emb, train_labels),
                ("val", val_emb, val_labels),
                ("test", test_emb, test_labels),
            ]:
                with torch.no_grad():
                    ql_logits = ql_head(ql_semb.to(device))
                    ql_preds = ql_logits.argmax(1).cpu().numpy()
                    ql_labels_np = ql_slab.numpy()
                ql_region = compute_region_metrics(ql_preds, ql_labels_np)
                ql_split_results[ql_sname] = {
                    "preds": ql_preds, "labels": ql_labels_np,
                    "logits": ql_logits.cpu(),
                    "acc": accuracy_score(ql_labels_np, ql_preds),
                    "bal_acc": balanced_accuracy_score(ql_labels_np, ql_preds),
                    "per_class_acc": ql_region["per_region_acc"],
                }
            ql_test_acc = accuracy_score(
                ql_split_results["test"]["labels"], ql_split_results["test"]["preds"])
            ql_test_bal_acc = ql_split_results["test"]["bal_acc"]
            ql_test_f1 = f1_score(
                ql_split_results["test"]["labels"], ql_split_results["test"]["preds"], average='weighted')
            # Save checkpoint
            if args.output_dir and ql_best_state is not None:
                ql_ckpt_path = os.path.join(args.output_dir, "best_quick_linear_head.pt")
                torch.save({"head_state_dict": ql_best_state, "mode": "quick_linear",
                             "val_bal_acc": ql_best_bal_acc, "hidden_dim": train_emb.shape[1]}, ql_ckpt_path)
                log(f"  Saved best quick_linear head to {ql_ckpt_path}")
            log(f"Quick Linear: val_acc={ql_best_val_acc*100:.2f}% val_bal_acc={ql_best_bal_acc*100:.2f}% "
                f"test_acc={ql_test_acc*100:.2f}% test_bal_acc={ql_test_bal_acc*100:.2f}% test_f1={ql_test_f1*100:.2f}%")
            all_results["quick_linear"] = {
                "val_acc": ql_best_val_acc, "val_bal_acc": ql_best_bal_acc,
                "test_acc": ql_test_acc, "test_bal_acc": ql_test_bal_acc, "test_f1": ql_test_f1,
                "test_preds": ql_split_results["test"]["preds"],
                "test_labels": ql_split_results["test"]["labels"],
                "test_logits": ql_split_results["test"]["logits"],
                "test_region_acc": ql_split_results["test"]["per_class_acc"],
                "test_per_class_acc": ql_split_results["test"]["per_class_acc"],
                "train_acc": ql_split_results["train"]["acc"],
                "train_bal_acc": ql_split_results["train"]["bal_acc"],
                "train_preds": ql_split_results["train"]["preds"],
                "train_labels": ql_split_results["train"]["labels"],
                "train_logits": ql_split_results["train"]["logits"],
                "train_per_class_acc": ql_split_results["train"]["per_class_acc"],
                "val_preds": ql_split_results["val"]["preds"],
                "val_labels": ql_split_results["val"]["labels"],
                "val_logits": ql_split_results["val"]["logits"],
                "val_per_class_acc": ql_split_results["val"]["per_class_acc"],
            }
            _wandb_log({
                "quick_linear/val_acc": ql_best_val_acc,
                "quick_linear/val_bal_acc": ql_best_bal_acc,
                "quick_linear/test_acc": ql_test_acc,
                "quick_linear/test_bal_acc": ql_test_bal_acc,
                "quick_linear/test_f1": ql_test_f1,
            })

    # ---- XYZ KNN mode ---- #
    if "xyz_knn" in run_modes:
        if train_xyz_preds is not None:
            log("=" * 40 + " XYZ KNN " + "=" * 40)
            results = xyz_knn_classify(
                train_xyz_preds, train_labels, val_xyz_preds, val_labels,
                test_xyz_preds, test_labels, k=5,
                output_dir=args.output_dir, mode_name="xyz_knn",
            )
            all_results["xyz_knn"] = results
            plot_confusion(results['test_labels'], results['test_preds'],
                           os.path.join(args.output_dir, "cm_xyz_knn_test.png"),
                           title="XYZ KNN (k=5) Test")
            plot_confusion(results['val_labels'], results['val_preds'],
                           os.path.join(args.output_dir, "cm_xyz_knn_val.png"),
                           title="XYZ KNN (k=5) Val")
            _wandb_image(os.path.join(args.output_dir, "cm_xyz_knn_test.png"), "confusion/xyz_knn_test")
            _wandb_log({
                "xyz_knn/test_acc": results["test_acc"],
                "xyz_knn/test_bal_acc": results["test_bal_acc"],
                "xyz_knn/test_f1": results["test_f1"],
                "xyz_knn/val_bal_acc": results["val_bal_acc"],
            })
            _add_probabilistic("xyz_knn", results)
        else:
            log("Skipping xyz_knn: no xyz_head in backbone")

    # ---- XYZ MLP mode ---- #
    if "xyz_mlp" in run_modes:
        if train_xyz_preds is not None:
            log("=" * 40 + " XYZ MLP " + "=" * 40)
            head = XYZClassifierHead(NUM_CLASSES, input_dim=3)
            results = train_probe(
                train_xyz_preds, train_labels, val_xyz_preds, val_labels,
                test_xyz_preds, test_labels, head, device,
                epochs=args.probe_epochs, lr=args.probe_lr, mode_name="xyz_mlp",
                output_dir=args.output_dir,
            )
            all_results["xyz_mlp"] = results
            log(f"XYZ MLP: val_bal_acc={results['val_bal_acc']*100:.2f}% "
                f"test_bal_acc={results['test_bal_acc']*100:.2f}% "
                f"test_f1={results['test_f1']*100:.2f}%")
            plot_confusion(results['test_labels'], results['test_preds'],
                           os.path.join(args.output_dir, "cm_xyz_mlp_test.png"),
                           title="XYZ MLP Test")
            plot_confusion(results['val_labels'], results['val_preds'],
                           os.path.join(args.output_dir, "cm_xyz_mlp_val.png"),
                           title="XYZ MLP Val")
            _wandb_image(os.path.join(args.output_dir, "cm_xyz_mlp_test.png"), "confusion/xyz_mlp_test")
            _wandb_log({
                "xyz_mlp/test_acc": results["test_acc"],
                "xyz_mlp/test_bal_acc": results["test_bal_acc"],
                "xyz_mlp/test_f1": results["test_f1"],
                "xyz_mlp/val_bal_acc": results["val_bal_acc"],
            })
            _add_probabilistic("xyz_mlp", results)
        else:
            log("Skipping xyz_mlp: no xyz_head in backbone")

    # ---- Coords Oracle mode ---- #
    if "coords_oracle" in run_modes:
        if train_coords is not None:
            log("=" * 40 + " COORDS ORACLE " + "=" * 40)
            head = XYZClassifierHead(NUM_CLASSES, input_dim=3)
            results = train_probe(
                train_coords, train_labels, val_coords, val_labels,
                test_coords, test_labels, head, device,
                epochs=args.probe_epochs, lr=args.probe_lr, mode_name="coords_oracle",
                output_dir=args.output_dir,
            )
            all_results["coords_oracle"] = results
            log(f"Coords Oracle: val_bal_acc={results['val_bal_acc']*100:.2f}% "
                f"test_bal_acc={results['test_bal_acc']*100:.2f}% "
                f"test_f1={results['test_f1']*100:.2f}%")
            plot_confusion(results['test_labels'], results['test_preds'],
                           os.path.join(args.output_dir, "cm_coords_oracle_test.png"),
                           title="Coords Oracle Test")
            plot_confusion(results['val_labels'], results['val_preds'],
                           os.path.join(args.output_dir, "cm_coords_oracle_val.png"),
                           title="Coords Oracle Val")
            _wandb_image(os.path.join(args.output_dir, "cm_coords_oracle_test.png"), "confusion/coords_oracle_test")
            _wandb_log({
                "coords_oracle/test_acc": results["test_acc"],
                "coords_oracle/test_bal_acc": results["test_bal_acc"],
                "coords_oracle/test_f1": results["test_f1"],
                "coords_oracle/val_bal_acc": results["val_bal_acc"],
            })
            _add_probabilistic("coords_oracle", results)
        else:
            log("Skipping coords_oracle: no coords in dataset")

    # ---- Extract embeddings once for frozen-backbone probes (linear + MLP) ---- #
    _frozen_modes = {"linear", "mlp"} & set(run_modes)
    _need_embeddings = bool(_frozen_modes) or not _frozen_modes.issubset(_completed_modes)
    if _frozen_modes:
        # Try loading cached embeddings from previous run
        if os.path.exists(_emb_cache_path):
            log(f"Loading cached embeddings from {_emb_cache_path}")
            _emb_cache = torch.load(_emb_cache_path, map_location="cpu", weights_only=False)
            _probe_train_emb = _emb_cache["train_emb"]
            _probe_train_labels = _emb_cache["train_labels"]
            _probe_val_emb = _emb_cache["val_emb"]
            _probe_val_labels = _emb_cache["val_labels"]
            _probe_test_emb = _emb_cache["test_emb"]
            _probe_test_labels = _emb_cache["test_labels"]
            log(f"Cached embeddings loaded: train={_probe_train_emb.shape}, "
                f"val={_probe_val_emb.shape}, test={_probe_test_emb.shape}")
            del _emb_cache
        else:
            log("=" * 40 + " EXTRACTING EMBEDDINGS (one-time) " + "=" * 40)
            torch.cuda.empty_cache()
            backbone = _build_backbone(args.backbone, backbone_config, device, args.ssl_checkpoint)
            backbone.eval()
            for p in backbone.parameters():
                p.requires_grad_(False)

            _ext_bs = max(args.batch_size, 512)
            _ext_loader_train = DataLoader(train_ds, batch_size=_ext_bs, shuffle=False, **_loader_kw)
            _ext_loader_val = DataLoader(val_ds, batch_size=_ext_bs, shuffle=False, **_loader_kw)
            _ext_loader_test = DataLoader(test_ds, batch_size=_ext_bs, shuffle=False, **_loader_kw)

            t0 = time.time()
            _probe_train_emb, _probe_train_labels, _, _ = extract_embeddings(backbone, _ext_loader_train, device)
            _probe_val_emb, _probe_val_labels, _, _ = extract_embeddings(backbone, _ext_loader_val, device)
            _probe_test_emb, _probe_test_labels, _, _ = extract_embeddings(backbone, _ext_loader_test, device)
            log(f"Embeddings extracted in {time.time()-t0:.1f}s: "
                f"train={_probe_train_emb.shape}, val={_probe_val_emb.shape}, test={_probe_test_emb.shape}")
            _hidden_dim = backbone.hidden_dim
            del backbone
            torch.cuda.empty_cache()

            # Cache embeddings for resume
            torch.save({
                "train_emb": _probe_train_emb, "train_labels": _probe_train_labels,
                "val_emb": _probe_val_emb, "val_labels": _probe_val_labels,
                "test_emb": _probe_test_emb, "test_labels": _probe_test_labels,
            }, _emb_cache_path)
            log(f"Embeddings cached to {_emb_cache_path}")

    # ---- Linear probe (on cached embeddings — GPU-resident) ---- #
    if "linear" in run_modes and "linear" not in _completed_modes:
        log("=" * 40 + " LINEAR PROBE " + "=" * 40)
        log(f"Linear probe on cached embeddings ({args.probe_epochs} epochs)...")
        linear_head = LinearHead(_probe_train_emb.shape[1], NUM_CLASSES)
        results = train_probe(
            _probe_train_emb, _probe_train_labels,
            _probe_val_emb, _probe_val_labels,
            _probe_test_emb, _probe_test_labels,
            linear_head, device,
            epochs=args.probe_epochs, lr=args.probe_lr, mode_name="linear",
            output_dir=args.output_dir,
        )
        all_results["linear"] = results
        log(f"Linear: val_bal_acc={results['val_bal_acc']*100:.2f}% "
            f"test_bal_acc={results['test_bal_acc']*100:.2f}% "
            f"test_f1={results['test_f1']*100:.2f}%")
        plot_confusion(results['test_labels'], results['test_preds'],
                       os.path.join(args.output_dir, "cm_linear_test.png"),
                       title="Whisper Linear Test")
        plot_confusion(results['val_labels'], results['val_preds'],
                       os.path.join(args.output_dir, "cm_linear_val.png"),
                       title="Whisper Linear Val")
        _wandb_image(os.path.join(args.output_dir, "cm_linear_test.png"), "confusion/linear_test")
        _wandb_image(os.path.join(args.output_dir, "cm_linear_val.png"), "confusion/linear_val")
        _wandb_log({
            "linear/test_acc": results["test_acc"],
            "linear/test_bal_acc": results["test_bal_acc"],
            "linear/test_f1": results["test_f1"],
            "linear/val_acc": results["val_acc"],
            "linear/val_bal_acc": results["val_bal_acc"],
        })
        _add_probabilistic("linear", results)
        _mode_done("linear")
    elif "linear" in _completed_modes:
        log("Skipping linear probe (already completed)")

    # ---- MLP probe (on cached embeddings — GPU-resident) ---- #
    if "mlp" in run_modes and "mlp" not in _completed_modes:
        log("=" * 40 + " MLP PROBE " + "=" * 40)
        log(f"MLP probe on cached embeddings ({args.probe_epochs} epochs)...")
        mlp_head = MLPHead(_probe_train_emb.shape[1], NUM_CLASSES)
        results = train_probe(
            _probe_train_emb, _probe_train_labels,
            _probe_val_emb, _probe_val_labels,
            _probe_test_emb, _probe_test_labels,
            mlp_head, device,
            epochs=args.probe_epochs, lr=args.probe_lr, mode_name="mlp",
            output_dir=args.output_dir,
        )
        all_results["mlp"] = results
        log(f"MLP: val_bal_acc={results['val_bal_acc']*100:.2f}% "
            f"test_bal_acc={results['test_bal_acc']*100:.2f}% "
            f"test_f1={results['test_f1']*100:.2f}%")
        plot_confusion(results['test_labels'], results['test_preds'],
                       os.path.join(args.output_dir, "cm_mlp_test.png"),
                       title="Whisper MLP Test")
        plot_confusion(results['val_labels'], results['val_preds'],
                       os.path.join(args.output_dir, "cm_mlp_val.png"),
                       title="Whisper MLP Val")
        _wandb_image(os.path.join(args.output_dir, "cm_mlp_test.png"), "confusion/mlp_test")
        _wandb_image(os.path.join(args.output_dir, "cm_mlp_val.png"), "confusion/mlp_val")
        _wandb_log({
            "mlp/test_acc": results["test_acc"],
            "mlp/test_bal_acc": results["test_bal_acc"],
            "mlp/test_f1": results["test_f1"],
            "mlp/val_acc": results["val_acc"],
            "mlp/val_bal_acc": results["val_bal_acc"],
        })
        _add_probabilistic("mlp", results)
        _mode_done("mlp")
    elif "mlp" in _completed_modes:
        log("Skipping MLP probe (already completed)")

    # ---- Fine-tune mode ---- #
    if "finetune" in run_modes and "finetune" not in _completed_modes:
        log("=" * 40 + " FINE-TUNE " + "=" * 40)
        torch.cuda.empty_cache()
        backbone = _build_backbone(args.backbone, backbone_config, device, args.ssl_checkpoint)

        ft_train = DataLoader(train_ds, batch_size=args.finetune_batch_size, shuffle=True,
                              drop_last=True, **_loader_kw)
        ft_val = DataLoader(val_ds, batch_size=args.finetune_batch_size, shuffle=False, **_loader_kw)
        ft_test = DataLoader(test_ds, batch_size=args.finetune_batch_size, shuffle=False, **_loader_kw)

        log(f"Fine-tuning (unfreeze last {args.unfreeze_layers} layers, "
            f"{args.finetune_epochs} epochs, batch_size={args.finetune_batch_size})...")
        results = finetune_train(
            backbone, ft_train, ft_val, ft_test, device,
            hidden_dim=backbone.hidden_dim, num_classes=NUM_CLASSES,
            unfreeze_layers=args.unfreeze_layers,
            epochs=args.finetune_epochs,
            lr_head=args.finetune_lr_head,
            lr_backbone=args.finetune_lr_backbone,
            output_dir=args.output_dir,
            save_epoch_embeddings=args.save_epoch_embeddings,
        )
        all_results["finetune"] = results
        log(f"Finetune: val_bal_acc={results['val_bal_acc']*100:.2f}% "
            f"test_bal_acc={results['test_bal_acc']*100:.2f}% "
            f"test_f1={results['test_f1']*100:.2f}%")
        plot_confusion(results['test_labels'], results['test_preds'],
                       os.path.join(args.output_dir, "cm_finetune_test.png"),
                       title="Whisper Finetune Test")
        plot_confusion(results['val_labels'], results['val_preds'],
                       os.path.join(args.output_dir, "cm_finetune_val.png"),
                       title="Whisper Finetune Val")
        _wandb_image(os.path.join(args.output_dir, "cm_finetune_test.png"), "confusion/finetune_test")
        _wandb_image(os.path.join(args.output_dir, "cm_finetune_val.png"), "confusion/finetune_val")
        _wandb_log({
            "finetune/test_acc": results["test_acc"],
            "finetune/test_bal_acc": results["test_bal_acc"],
            "finetune/test_f1": results["test_f1"],
            "finetune/val_acc": results["val_acc"],
            "finetune/val_bal_acc": results["val_bal_acc"],
        })
        _add_probabilistic("finetune", results)
        _mode_done("finetune")
    elif "finetune" in _completed_modes:
        log("Skipping finetune (already completed)")

    # ---- Full fine-tune mode (all layers unfrozen) ---- #
    if "full_finetune" in run_modes and "full_finetune" not in _completed_modes:
        log("=" * 40 + " FULL FINE-TUNE " + "=" * 40)
        torch.cuda.empty_cache()
        backbone = _build_backbone(args.backbone, backbone_config, device, args.ssl_checkpoint)

        ft_train = DataLoader(train_ds, batch_size=args.finetune_batch_size, shuffle=True,
                              drop_last=True, **_loader_kw)
        ft_val = DataLoader(val_ds, batch_size=args.finetune_batch_size, shuffle=False, **_loader_kw)
        ft_test = DataLoader(test_ds, batch_size=args.finetune_batch_size, shuffle=False, **_loader_kw)

        n_encoder_layers = len(backbone.encoder.layers)
        log(f"Full fine-tuning (unfreeze ALL {n_encoder_layers} layers, "
            f"{args.finetune_epochs} epochs, batch_size={args.finetune_batch_size})...")
        results = finetune_train(
            backbone, ft_train, ft_val, ft_test, device,
            hidden_dim=backbone.hidden_dim, num_classes=NUM_CLASSES,
            unfreeze_layers=n_encoder_layers,
            epochs=args.finetune_epochs,
            lr_head=args.finetune_lr_head,
            lr_backbone=args.finetune_lr_backbone,
            output_dir=args.output_dir,
            mode_prefix="full_finetune",
            save_epoch_embeddings=args.save_epoch_embeddings,
        )
        all_results["full_finetune"] = results
        log(f"Full Finetune: val_bal_acc={results['val_bal_acc']*100:.2f}% "
            f"test_bal_acc={results['test_bal_acc']*100:.2f}% "
            f"test_f1={results['test_f1']*100:.2f}%")
        plot_confusion(results['test_labels'], results['test_preds'],
                       os.path.join(args.output_dir, "cm_full_finetune_test.png"),
                       title="Whisper Full Finetune Test")
        plot_confusion(results['val_labels'], results['val_preds'],
                       os.path.join(args.output_dir, "cm_full_finetune_val.png"),
                       title="Whisper Full Finetune Val")
        _wandb_image(os.path.join(args.output_dir, "cm_full_finetune_test.png"), "confusion/full_finetune_test")
        _wandb_image(os.path.join(args.output_dir, "cm_full_finetune_val.png"), "confusion/full_finetune_val")
        _wandb_log({
            "full_finetune/test_acc": results["test_acc"],
            "full_finetune/test_bal_acc": results["test_bal_acc"],
            "full_finetune/test_f1": results["test_f1"],
            "full_finetune/val_acc": results["val_acc"],
            "full_finetune/val_bal_acc": results["val_bal_acc"],
        })
        _add_probabilistic("full_finetune", results)
        _mode_done("full_finetune")
    elif "full_finetune" in _completed_modes:
        log("Skipping full_finetune (already completed)")

    # ---- Additional analysis plots ---- #
    log("=" * 40 + " ANALYSIS PLOTS " + "=" * 40)

    # Use cached probe labels/embeddings (always available — linear/mlp modes run first)

    # 1. Class distribution
    try:
        log("Plotting class distribution...")
        cd_path = os.path.join(args.output_dir, "class_distribution.png")
        plot_class_distribution(_probe_train_labels, _probe_val_labels, _probe_test_labels,
                                cd_path, title=f"Whisper {args.backbone}")
        _wandb_image(cd_path, "analysis/class_distribution")
    except Exception as e:
        log(f"[WARN] Class distribution plot failed: {e}")

    # 2. PSD per region (from raw signals — uses val_loader directly)
    try:
        log("Computing PSD per region from raw LFP signals...")
        psd_path = os.path.join(args.output_dir, "psd_per_region.png")
        plot_psd_per_region(val_loader, _probe_val_labels, psd_path,
                            title=f"Whisper {args.backbone}", max_samples_per_class=200)
        _wandb_image(psd_path, "analysis/psd_per_region")
    except Exception as e:
        log(f"[WARN] PSD plot failed: {e}")

    # 3. Embedding similarity heatmap
    try:
        log("Plotting embedding cosine similarity...")
        sim_path = os.path.join(args.output_dir, "embedding_similarity.png")
        plot_embedding_similarity(_probe_val_emb, _probe_val_labels, sim_path,
                                  title=f"Whisper {args.backbone}")
        _wandb_image(sim_path, "analysis/embedding_similarity")
    except Exception as e:
        log(f"[WARN] Embedding similarity plot failed: {e}")

    # Per-mode analysis plots (top-K, P/R/F1)
    for mode_name, res in all_results.items():
        # 4. Top-K balanced accuracy curve (on validation set)
        if "val_logits" in res and "val_labels" in res:
            try:
                topk_path = os.path.join(args.output_dir, f"topk_{mode_name}.png")
                plot_topk_accuracy(res["val_logits"], res["val_labels"], topk_path,
                                   title=f"Whisper {mode_name.title()}", max_k=10,
                                   test_logits=res.get("test_logits"),
                                   test_labels=res.get("test_labels"))
                _wandb_image(topk_path, f"{mode_name}/topk_accuracy")
            except Exception as e:
                log(f"[WARN] Top-K plot failed for {mode_name}: {e}")

        # 5. Per-class Precision/Recall/F1
        if "test_preds" in res and "test_labels" in res:
            try:
                prf_path = os.path.join(args.output_dir, f"prf1_{mode_name}.png")
                plot_precision_recall_f1(res["test_labels"], res["test_preds"], prf_path,
                                         title=f"Whisper {mode_name.title()}")
                _wandb_image(prf_path, f"{mode_name}/precision_recall_f1")
            except Exception as e:
                log(f"[WARN] P/R/F1 plot failed for {mode_name}: {e}")

    log("Analysis plots complete.")

    # ---- Save predictions and logits per mode ---- #
    for mode_name, res in all_results.items():
        save_dict = {}
        for split in ["train", "val", "test"]:
            if f"{split}_preds" in res:
                save_dict[f"{split}_preds"] = res[f"{split}_preds"]
                save_dict[f"{split}_labels"] = res[f"{split}_labels"]
        if save_dict:
            np.savez(os.path.join(args.output_dir, f"predictions_{mode_name}.npz"), **save_dict)
        for split in ["train", "val", "test"]:
            if f"{split}_logits" in res and torch.is_tensor(res[f"{split}_logits"]):
                torch.save(res[f"{split}_logits"],
                           os.path.join(args.output_dir, f"logits_{mode_name}_{split}.pt"))

    # ---- Summary ---- #
    log("\n" + "=" * 60)
    log("RESULTS SUMMARY")
    log(f"Random baseline: {100/max(NUM_CLASSES,1):.2f}%")
    log(f"Model: {args.model_id}")
    log("=" * 60)
    for mode_name, res in all_results.items():
        prob_str = ""
        if "prob_metrics" in res:
            pm = res["prob_metrics"]
            prob_str = (f"  ECE={pm['ece']:.4f}  Brier={pm['brier_score']:.4f}  "
                        f"Entropy={pm['mean_entropy']:.4f}  Conf={pm['mean_confidence']:.4f}")
        log(f"  {mode_name:15s}: "
            f"val_acc={res.get('val_acc',0)*100:.2f}% val_bal={res['val_bal_acc']*100:.2f}%  "
            f"test_acc={res.get('test_acc',0)*100:.2f}% test_bal={res['test_bal_acc']*100:.2f}%  "
            f"test_f1={res['test_f1']*100:.2f}%"
            f"{prob_str}")
        if "test_region_acc" in res:
            for rname, racc in sorted(res["test_region_acc"].items()):
                log(f"    {rname:10s}: {racc*100:.1f}%")

    # Classification report for best mode
    if not all_results:
        log("No results to report.")
        return
    best_mode = max(all_results, key=lambda k: all_results[k]['test_bal_acc'])
    best_res = all_results[best_mode]
    unique_in_data = sorted(set(best_res['test_labels'].tolist()) | set(best_res['test_preds'].tolist()))
    report = classification_report(
        best_res['test_labels'], best_res['test_preds'],
        labels=unique_in_data,
        target_names=[REGION_ID_TO_NAME.get(i, f"C{i}") for i in unique_in_data],
        digits=3,
    )
    log(f"\nBest mode: {best_mode}")
    log(f"Classification Report:\n{report}")

    # Save summary with all-split results
    class_names = [REGION_ID_TO_NAME.get(i, f"C{i}") for i in sorted(REGION_ID_TO_NAME.keys())]
    summary = {
        "metadata": {
            "model": args.model_id,
            "backbone": args.backbone,
            "hidden_dim": _hidden_dim,
            "num_classes": NUM_CLASSES,
            "class_names": class_names,
            "ssl_checkpoint": args.ssl_checkpoint or None,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "results": {},
    }
    for k, v in all_results.items():
        mode_result = {
            "test_acc": v.get("test_acc"),
            "test_bal_acc": v["test_bal_acc"],
            "test_f1": v["test_f1"],
            "val_acc": v.get("val_acc"),
            "val_bal_acc": v["val_bal_acc"],
            "train_acc": v.get("train_acc"),
            "train_bal_acc": v.get("train_bal_acc"),
            "test_per_class_acc": v.get("test_per_class_acc", v.get("test_region_acc", {})),
            "train_per_class_acc": v.get("train_per_class_acc", {}),
            "val_per_class_acc": v.get("val_per_class_acc", {}),
        }
        if "prob_metrics" in v:
            mode_result["prob_metrics"] = v["prob_metrics"]
        summary["results"][k] = mode_result

    with open(os.path.join(args.output_dir, "results.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    log(f"\nResults saved to {args.output_dir}")

    if wandb is not None and wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
