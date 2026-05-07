#!/usr/bin/env python3
"""Evaluate pretrained encoders on 8-class spatial bin classification.

Adapted from eval_whisper_region.py — uses spatial bin labels instead of
brain region labels. The spatial bins are derived from Z-order curve on
electrode CCF coordinates (see script/build_spatial_bins.py).

Modes:
  1. linear:        Frozen encoder -> Linear(hidden_dim, 8)
  2. mlp:           Frozen encoder -> MLP(hidden_dim->256->128->8)
  3. finetune:      Unfreeze last N encoder layers + MLP head
  4. full_finetune: Unfreeze ALL encoder layers + MLP head

Usage:
    python eval_spatial_bins.py \
        --compact_data_path /path/to/compact_balanced_spatial_bins_k8 \
        --mode all --output_dir /scratch/$USER/results/spatial_bins
"""

import argparse
import json
import os
import pickle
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
REPO_ROOT_DIR = PROJECT_ROOT.parent
sys.path.insert(0, str(REPO_ROOT_DIR))

from backbones.whisper_backbone import WhisperBackbone
from backbones.whisper_distill_backbone import WhisperDistillBackbone
from utils.preprocessing import preprocess_batch

try:
    import wandb
except ImportError:
    wandb = None

NUM_CLASSES = 8

# Bin names will be loaded from metadata if available, otherwise generic
BIN_ID_TO_NAME = {i: f"Bin-{i}" for i in range(NUM_CLASSES)}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _wandb_log(d, **kwargs):
    if wandb is not None and wandb.run is not None:
        wandb.log(d, **kwargs)


def _wandb_image(path, key):
    if wandb is not None and wandb.run is not None and os.path.exists(path):
        wandb.log({key: wandb.Image(path)})


def load_bin_metadata(compact_data_path):
    """Load spatial bin metadata to create meaningful bin names."""
    global BIN_ID_TO_NAME, NUM_CLASSES
    metadata_path = Path(compact_data_path) / "metadata.pkl"
    if not metadata_path.exists():
        # Try parent directory
        metadata_path = Path(compact_data_path).parent / "metadata.pkl"
    if metadata_path.exists():
        with open(metadata_path, "rb") as f:
            meta = pickle.load(f)
        k = meta.get("k", 8)
        NUM_CLASSES = k
        centroids = meta.get("bin_centroids", {})
        counts = meta.get("bin_channel_counts", {})
        for bin_id in range(k):
            c = centroids.get(bin_id, (0, 0, 0))
            n = counts.get(bin_id, 0)
            BIN_ID_TO_NAME[bin_id] = f"B{bin_id}({n}ch)"
        log(f"Loaded metadata: {k} bins, {meta.get('n_channels', '?')} channels")
    else:
        log(f"WARNING: No metadata.pkl found, using generic bin names")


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
        return self.proj(x)


# ===================== Per-Bin Metrics ===================== #

def compute_bin_metrics(logits_or_preds, labels, criterion=None, logits=None):
    if isinstance(labels, torch.Tensor):
        labels_np = labels.cpu().numpy()
    else:
        labels_np = np.asarray(labels)
    if isinstance(logits_or_preds, torch.Tensor):
        preds_np = logits_or_preds.cpu().numpy()
    else:
        preds_np = np.asarray(logits_or_preds)
    if preds_np.ndim == 2:
        preds_np = preds_np.argmax(axis=1)

    result = {"per_bin_acc": {}, "per_bin_loss": {}}
    for bid in range(NUM_CLASSES):
        bname = BIN_ID_TO_NAME.get(bid, f"bin_{bid}")
        mask = labels_np == bid
        if mask.sum() == 0:
            continue
        result["per_bin_acc"][bname] = float(np.mean(preds_np[mask] == labels_np[mask]))
        if criterion is not None and logits is not None:
            bin_logits = logits[torch.tensor(mask)]
            bin_labels = torch.tensor(labels_np[mask], dtype=torch.long, device=logits.device)
            with torch.no_grad():
                bin_loss = criterion(bin_logits, bin_labels).item()
            result["per_bin_loss"][bname] = bin_loss
    return result


# ===================== Embedding Extraction ===================== #

@torch.no_grad()
def extract_embeddings(backbone, dataloader, device):
    backbone.eval()
    all_emb, all_labels = [], []
    for batch in dataloader:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            waveforms, labels = batch[0], batch[1]
        else:
            continue
        waveforms = waveforms.float().to(device, non_blocking=True)
        waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
        emb = backbone.encode(waveforms)
        all_emb.append(emb.cpu())
        all_labels.append(labels if torch.is_tensor(labels) else torch.tensor(labels))
    return torch.cat(all_emb, 0), torch.cat(all_labels, 0)


# ===================== Visualization ===================== #

def plot_pca_3d(embeddings, labels, save_path, title=""):
    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else embeddings
    lab_np = labels.numpy() if torch.is_tensor(labels) else labels
    pca = PCA(n_components=3)
    emb_3d = pca.fit_transform(emb_np)
    unique_labels = sorted(np.unique(lab_np))
    cmap = plt.cm.get_cmap('tab10', max(len(unique_labels), 8))
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    for i, lid in enumerate(unique_labels):
        mask = lab_np == lid
        name = BIN_ID_TO_NAME.get(int(lid), f"B{lid}")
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
    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else embeddings
    lab_np = labels.numpy() if torch.is_tensor(labels) else labels
    log(f"  Running t-SNE (perplexity={perplexity}, n={len(emb_np)})...")
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                max_iter=1000, init='pca', learning_rate='auto')
    emb_2d = tsne.fit_transform(emb_np)
    unique_labels = sorted(np.unique(lab_np))
    cmap = plt.cm.get_cmap('tab10', max(len(unique_labels), 8))
    fig, ax = plt.subplots(figsize=(14, 10))
    for i, lid in enumerate(unique_labels):
        mask = lab_np == lid
        name = BIN_ID_TO_NAME.get(int(lid), f"B{lid}")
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
    names = [BIN_ID_TO_NAME.get(int(l), f"B{l}") for l in unique]
    cm = confusion_matrix(labels, preds, labels=unique)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'{title} Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_bin_accuracy(per_bin_acc, save_path, title=""):
    bins = list(per_bin_acc.keys())
    accs = [per_bin_acc[b] * 100 for b in bins]
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(bins, accs, color=plt.cm.tab10(np.linspace(0, 1, len(bins))))
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(f'{title} Per-Bin Accuracy')
    ax.set_ylim(0, 105)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=8)
    random_acc = 100 / NUM_CLASSES
    ax.axhline(y=random_acc, color='red', linestyle='--',
               label=f'Random ({random_acc:.1f}%)')
    ax.legend()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ===================== Probabilistic Metrics ===================== #

def compute_probabilistic_metrics(logits, labels, n_bins=15):
    """Compute ECE, Brier score, mean entropy, mean confidence."""
    probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels_np).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if in_bin.sum() > 0:
            ece += in_bin.sum() * abs(accuracies[in_bin].mean() - confidences[in_bin].mean())
    ece /= len(labels_np)

    one_hot = np.eye(NUM_CLASSES)[labels_np]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    eps = 1e-10
    entropy = float(-np.sum(probs * np.log(probs + eps), axis=1).mean())
    mean_conf = float(confidences.mean())

    return {
        "ece": float(ece), "brier_score": brier,
        "mean_entropy": entropy, "mean_confidence": mean_conf,
    }


def plot_reliability_diagram(logits, labels, save_path, title="", n_bins=15):
    """Plot reliability diagram (calibration curve)."""
    probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels_np).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_centers, bin_accs = [], []
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if in_bin.sum() > 0:
            bin_centers.append((bin_boundaries[i] + bin_boundaries[i + 1]) / 2)
            bin_accs.append(accuracies[in_bin].mean())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={'height_ratios': [3, 1]})
    ax1.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    ax1.bar(bin_centers, bin_accs, width=1.0 / n_bins, alpha=0.3, edgecolor='b', label='Model')
    ax1.plot(bin_centers, bin_accs, 'bo-', markersize=5)
    ax1.set_ylabel('Accuracy')
    ax1.set_title(f'{title} Reliability Diagram')
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.legend()
    ax2.hist(confidences, bins=n_bins, range=(0, 1), edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Confidence'); ax2.set_ylabel('Count'); ax2.set_xlim(0, 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_radar_accuracy(per_class_acc, save_path, title=""):
    """Spider/radar chart of per-class accuracy."""
    classes = list(per_class_acc.keys())
    values = [per_class_acc[c] * 100 for c in classes]
    values += values[:1]
    angles = np.linspace(0, 2 * np.pi, len(classes), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.plot(angles, values, 'o-', linewidth=2)
    ax.fill(angles, values, alpha=0.25)
    ax.set_thetagrids(np.degrees(angles[:-1]), classes)
    ax.set_ylim(0, 100)
    ax.set_title(title, y=1.08)
    random_acc = 100 / NUM_CLASSES
    circle_angles = np.linspace(0, 2 * np.pi, 100)
    ax.plot(circle_angles, [random_acc] * 100, 'r--', alpha=0.5, label=f'Random ({random_acc:.1f}%)')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ===================== Probe Training ===================== #

def train_probe(train_emb, train_labels, val_emb, val_labels,
                test_emb, test_labels, head, device,
                epochs=100, lr=1e-3, weight_decay=1e-4, mode_name="linear",
                output_dir=""):
    head = head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(train_emb.to(device), train_labels.long().to(device))
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)

    val_emb_d = val_emb.to(device)
    val_labels_d = val_labels.long().to(device)

    best_val_bal_acc = 0.0
    best_state = None

    for epoch in range(epochs):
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

        all_train_logits = torch.cat(all_train_logits)
        all_train_labels_t = torch.cat(all_train_labels)
        train_preds = all_train_logits.argmax(1).cpu().numpy()
        train_labels_np = all_train_labels_t.cpu().numpy()
        train_bal_acc = balanced_accuracy_score(train_labels_np, train_preds)

        head.eval()
        with torch.no_grad():
            val_logits = head(val_emb_d)
            val_loss = criterion(val_logits, val_labels_d).item()
            val_preds = val_logits.argmax(1).cpu().numpy()
            val_labels_np = val_labels.numpy()
        val_bal_acc = balanced_accuracy_score(val_labels_np, val_preds)

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}

        log_dict = {
            f"{mode_name}/train_loss": avg_train_loss,
            f"{mode_name}/val_loss": val_loss,
            f"{mode_name}/train_bal_acc": train_bal_acc,
            f"{mode_name}/val_bal_acc": val_bal_acc,
            f"{mode_name}/epoch": epoch + 1,
        }
        _wandb_log(log_dict)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            log(f"  [{mode_name}] ep {epoch+1}/{epochs}: "
                f"train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
                f"train_bal_acc={train_bal_acc*100:.1f}% val_bal_acc={val_bal_acc*100:.1f}% "
                f"(best={best_val_bal_acc*100:.1f}%)")

    # Save best
    if output_dir and best_state is not None:
        ckpt_path = os.path.join(output_dir, f"best_{mode_name}_head.pt")
        torch.save({"head_state_dict": best_state, "mode": mode_name,
                     "val_bal_acc": best_val_bal_acc, "hidden_dim": train_emb.shape[1]}, ckpt_path)

    # Evaluate all splits with best model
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
        bin_metrics = compute_bin_metrics(preds, labels_np, criterion=criterion, logits=logits)
        split_results[split_name] = {
            "logits": logits.cpu(), "preds": preds, "labels": labels_np,
            "bal_acc": balanced_accuracy_score(labels_np, preds),
            "per_class_acc": bin_metrics["per_bin_acc"],
        }

    test_bin_acc = split_results["test"]["per_class_acc"]
    test_preds = split_results["test"]["preds"]
    test_labels_np = split_results["test"]["labels"]

    test_log = {}
    for bname, bacc in test_bin_acc.items():
        test_log[f"{mode_name}/test_bin_acc/{bname}"] = bacc
    _wandb_log(test_log)

    if test_bin_acc:
        bacc_path = os.path.join(output_dir, f"bin_acc_{mode_name}.png")
        plot_bin_accuracy(test_bin_acc, bacc_path,
                          title=f"Spatial Bins {mode_name.title()} Test")
        _wandb_image(bacc_path, f"{mode_name}/test_bin_acc_chart")

    if hasattr(head, 'project'):
        with torch.no_grad():
            val_proj = head.project(val_emb.to(device)).cpu()
        proj_pca_path = os.path.join(output_dir, f"pca_proj_{mode_name}.png")
        plot_pca_3d(val_proj, val_labels, proj_pca_path,
                    title=f"Spatial Bins {mode_name.title()} Projection (128d)")
        _wandb_image(proj_pca_path, f"pca/proj_{mode_name}")

    return {
        "val_bal_acc": best_val_bal_acc,
        "test_acc": accuracy_score(test_labels_np, test_preds),
        "test_bal_acc": balanced_accuracy_score(test_labels_np, test_preds),
        "test_f1": f1_score(test_labels_np, test_preds, average='weighted'),
        "test_preds": test_preds,
        "test_labels": test_labels_np,
        "test_bin_acc": test_bin_acc,
        "test_per_class_acc": test_bin_acc,
        "test_logits": split_results["test"]["logits"],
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


# ===================== Fine-tuning ===================== #

class FineTuneModel(nn.Module):
    def __init__(self, backbone, hidden_dim, num_classes, dropout=0.3):
        super().__init__()
        self.backbone = backbone
        self.head = MLPHead(hidden_dim, num_classes, dropout=dropout)

    def forward(self, input_values):
        emb = self.backbone.encode(input_values)
        return self.head(emb)


def finetune_train(backbone, train_loader, val_loader, test_loader,
                   device, hidden_dim, num_classes,
                   unfreeze_layers=4, epochs=30, lr_head=1e-3, lr_backbone=1e-5,
                   weight_decay=1e-4, output_dir="", mode_prefix="finetune"):
    encoder_layers = backbone.encoder.layers
    n_layers = len(encoder_layers)

    if unfreeze_layers >= n_layers:
        for p in backbone.parameters():
            p.requires_grad_(True)
    else:
        for p in backbone.parameters():
            p.requires_grad_(False)
        for layer in list(encoder_layers)[-unfreeze_layers:]:
            for p in layer.parameters():
                p.requires_grad_(True)

    model = FineTuneModel(backbone, hidden_dim, num_classes).to(device)
    backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    best_val_bal_acc = 0.0
    best_head_state = None
    best_backbone_state = None

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        all_preds, all_labels_ep = [], []
        for batch in train_loader:
            waveforms, labels = batch[0], batch[1]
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
            all_preds.append(logits.argmax(1).detach().cpu().numpy())
            all_labels_ep.append(labels.cpu().numpy())
        scheduler.step()

        train_preds = np.concatenate(all_preds)
        train_labels_np = np.concatenate(all_labels_ep)
        train_bal_acc = balanced_accuracy_score(train_labels_np, train_preds)
        avg_train_loss = epoch_loss / len(train_loader)

        model.eval()
        val_loss_sum, val_n = 0.0, 0
        val_preds_all, val_labels_all = [], []
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for batch in val_loader:
                waveforms, labels = batch[0], batch[1]
                waveforms = waveforms.float().to(device, non_blocking=True)
                waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                labels_d = labels.long().to(device)
                logits = model(waveforms)
                val_loss_sum += criterion(logits, labels_d).item() * labels_d.size(0)
                val_n += labels_d.size(0)
                val_preds_all.append(logits.argmax(1).cpu().numpy())
                val_labels_all.append(labels.numpy() if torch.is_tensor(labels) else np.array(labels))

        val_loss = val_loss_sum / val_n
        val_preds_np = np.concatenate(val_preds_all)
        val_labels_np = np.concatenate(val_labels_all)
        val_bal_acc = balanced_accuracy_score(val_labels_np, val_preds_np)

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_head_state = {k: v.clone() for k, v in model.head.state_dict().items()}
            best_backbone_state = {k: v.clone() for k, v in backbone.state_dict().items()}

        _wandb_log({
            f"{mode_prefix}/train_loss": avg_train_loss,
            f"{mode_prefix}/val_loss": val_loss,
            f"{mode_prefix}/train_bal_acc": train_bal_acc,
            f"{mode_prefix}/val_bal_acc": val_bal_acc,
            f"{mode_prefix}/epoch": epoch + 1,
        })

        log(f"  [{mode_prefix}] ep {epoch+1}/{epochs}: "
            f"train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_bal_acc={train_bal_acc*100:.1f}% val_bal_acc={val_bal_acc*100:.1f}% "
            f"(best={best_val_bal_acc*100:.1f}%)")

    # Save + test with best model
    if output_dir and best_head_state is not None:
        ckpt_path = os.path.join(output_dir, f"best_{mode_prefix}_checkpoint.pt")
        torch.save({
            "backbone_state_dict": best_backbone_state,
            "head_state_dict": best_head_state,
            "val_bal_acc": best_val_bal_acc,
        }, ckpt_path)

    model.head.load_state_dict(best_head_state)
    backbone.load_state_dict(best_backbone_state)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    model.eval()

    # Save finetuned embeddings + evaluate all splits
    emb_dir = os.path.join(output_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)
    split_results = {}
    for split_name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        s_preds, s_labels, s_logits, s_embs = [], [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for batch in loader:
                waveforms, labels = batch[0], batch[1]
                waveforms = waveforms.float().to(device, non_blocking=True)
                waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                emb = backbone.encode(waveforms)
                logits = model.head(emb)
                s_embs.append(emb.cpu())
                s_logits.append(logits.float())
                s_preds.append(logits.argmax(1).cpu().numpy())
                s_labels.append(labels.numpy() if torch.is_tensor(labels) else np.array(labels))
        preds_np = np.concatenate(s_preds)
        labels_np = np.concatenate(s_labels)
        logits_t = torch.cat(s_logits)
        embs_t = torch.cat(s_embs, 0)
        np.savez(os.path.join(emb_dir, f"{mode_prefix}_{split_name}.npz"),
                 embeddings=embs_t.numpy(), labels=labels_np)
        bin_metrics = compute_bin_metrics(preds_np, labels_np, criterion=criterion, logits=logits_t)
        split_results[split_name] = {
            "preds": preds_np, "labels": labels_np, "logits": logits_t.cpu(),
            "bal_acc": balanced_accuracy_score(labels_np, preds_np),
            "per_class_acc": bin_metrics["per_bin_acc"],
        }
    log(f"  Saved {mode_prefix} embeddings (all splits) to {emb_dir}/")

    test_preds = split_results["test"]["preds"]
    test_labels_np = split_results["test"]["labels"]

    return {
        "val_bal_acc": best_val_bal_acc,
        "test_acc": accuracy_score(test_labels_np, test_preds),
        "test_bal_acc": balanced_accuracy_score(test_labels_np, test_preds),
        "test_f1": f1_score(test_labels_np, test_preds, average='weighted'),
        "test_preds": test_preds,
        "test_labels": test_labels_np,
        "test_per_class_acc": split_results["test"]["per_class_acc"],
        "test_logits": split_results["test"]["logits"],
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


# ===================== Main ===================== #

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate pretrained encoders on spatial bin classification")
    parser.add_argument("--compact_data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_id", type=str, default="openai/whisper-base")
    parser.add_argument("--backbone", type=str, default="whisper",
                        choices=["whisper", "whisper_distill"])
    parser.add_argument("--ssl_checkpoint", type=str, default=None)
    parser.add_argument("--mode", type=str, default="all",
                        choices=["linear", "mlp", "finetune", "full_finetune", "all"])
    parser.add_argument("--probe_epochs", type=int, default=100)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--finetune_epochs", type=int, default=30)
    parser.add_argument("--finetune_lr_head", type=float, default=1e-3)
    parser.add_argument("--finetune_lr_backbone", type=float, default=1e-5)
    parser.add_argument("--unfreeze_layers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--finetune_batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load bin metadata for meaningful names
    load_bin_metadata(args.compact_data_path)

    # Init wandb
    if wandb is not None:
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", os.path.expandvars("${WANDB_PROJECT}")),
            entity=os.environ.get("WANDB_ENTITY", os.path.expandvars("${WANDB_ENTITY}")),
            group="spatial_bin_eval",
            name=f"spatial_bins_{args.backbone}_{args.mode}_{args.model_id.split('/')[-1]}"
                 + ("_ssl" if args.ssl_checkpoint else ""),
            config={**vars(args), "num_classes": NUM_CLASSES, "task": "spatial_bin_classification"},
        )

    # Build backbone
    backbone_config = {"pretrained_model": args.model_id, "rand_init": False}

    if args.backbone == "whisper_distill":
        log(f"Loading WhisperDistillBackbone from {args.model_id}...")
        backbone = WhisperDistillBackbone(backbone_config).to(device)
        if args.ssl_checkpoint:
            log(f"Loading SSL checkpoint: {args.ssl_checkpoint}")
            ckpt = torch.load(args.ssl_checkpoint, map_location=device, weights_only=False)
            state_dict = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
            backbone.load_state_dict(state_dict, strict=False)
    else:
        log(f"Loading WhisperBackbone from {args.model_id}...")
        backbone = WhisperBackbone(backbone_config).to(device)

    log(f"Backbone: {backbone.get_num_params(trainable_only=False):,} params, "
        f"hidden_dim={backbone.hidden_dim}")

    # Load data
    from data.lazyloader_dataset import CompactDataset

    # gpu_resample=True: keep data at native 1250 Hz; preprocess_batch() resamples on GPU.
    ds_kwargs = dict(include_labels=True, verbose=True, gpu_resample=True)
    train_ds = CompactDataset(os.path.join(args.compact_data_path, "train"), **ds_kwargs)
    val_ds = CompactDataset(os.path.join(args.compact_data_path, "val"), **ds_kwargs)
    test_ds = CompactDataset(os.path.join(args.compact_data_path, "test"), **ds_kwargs)
    log(f"Data: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    run_modes = ["linear", "mlp", "finetune", "full_finetune"] if args.mode == "all" else [args.mode]
    all_results = {}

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
        per_class = results.get("test_per_class_acc", results.get("test_bin_acc"))
        if per_class:
            radar_path = os.path.join(args.output_dir, f"radar_{mode_name}.png")
            plot_radar_accuracy(per_class, radar_path,
                                title=f"Spatial Bins {mode_name.title()} Per-Class Accuracy")
            _wandb_image(radar_path, f"{mode_name}/radar_accuracy")
        rel_path = os.path.join(args.output_dir, f"reliability_{mode_name}.png")
        plot_reliability_diagram(test_logits, test_labels_t, rel_path,
                                 title=f"Spatial Bins {mode_name.title()}")
        _wandb_image(rel_path, f"{mode_name}/reliability_diagram")

    # ---- Frozen probe modes ---- #
    if "linear" in run_modes or "mlp" in run_modes:
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

        log("Extracting embeddings (frozen encoder)...")
        t0 = time.time()
        train_emb, train_labels = extract_embeddings(backbone, train_loader, device)
        val_emb, val_labels = extract_embeddings(backbone, val_loader, device)
        test_emb, test_labels = extract_embeddings(backbone, test_loader, device)
        log(f"Done in {time.time()-t0:.1f}s: train={train_emb.shape}")

        # Save extracted embeddings to disk
        emb_dir = os.path.join(args.output_dir, "embeddings")
        os.makedirs(emb_dir, exist_ok=True)
        for split_name, emb, lbls in [("train", train_emb, train_labels),
                                        ("val", val_emb, val_labels),
                                        ("test", test_emb, test_labels)]:
            np.savez(os.path.join(emb_dir, f"frozen_{split_name}.npz"),
                     embeddings=emb.numpy(), labels=lbls.numpy())
        log(f"  Saved frozen embeddings to {emb_dir}/")

        # PCA + t-SNE of raw encoder embeddings
        pca_path = os.path.join(args.output_dir, "pca_encoder.png")
        plot_pca_3d(val_emb, val_labels, pca_path, title="Encoder (pretrained)")
        _wandb_image(pca_path, "pca/encoder_pretrained")

        tsne_path = os.path.join(args.output_dir, "tsne_encoder.png")
        plot_tsne(val_emb, val_labels, tsne_path, title="Encoder (pretrained)")
        _wandb_image(tsne_path, "tsne/encoder_pretrained")

        if "linear" in run_modes:
            log("=" * 40 + " LINEAR PROBE " + "=" * 40)
            head = LinearHead(backbone.hidden_dim, NUM_CLASSES)
            results = train_probe(
                train_emb, train_labels, val_emb, val_labels,
                test_emb, test_labels, head, device,
                epochs=args.probe_epochs, lr=args.probe_lr, mode_name="linear",
                output_dir=args.output_dir,
            )
            all_results["linear"] = results
            log(f"Linear: test_bal_acc={results['test_bal_acc']*100:.2f}%")
            plot_confusion(results['test_labels'], results['test_preds'],
                           os.path.join(args.output_dir, "cm_linear.png"),
                           title="Spatial Bins Linear")
            _wandb_image(os.path.join(args.output_dir, "cm_linear.png"), "confusion/linear")
            _wandb_log({
                "linear/test_acc": results["test_acc"],
                "linear/test_bal_acc": results["test_bal_acc"],
                "linear/test_f1": results["test_f1"],
            })
            _add_probabilistic("linear", results)

        if "mlp" in run_modes:
            log("=" * 40 + " MLP PROBE " + "=" * 40)
            head = MLPHead(backbone.hidden_dim, NUM_CLASSES)
            results = train_probe(
                train_emb, train_labels, val_emb, val_labels,
                test_emb, test_labels, head, device,
                epochs=args.probe_epochs, lr=args.probe_lr, mode_name="mlp",
                output_dir=args.output_dir,
            )
            all_results["mlp"] = results
            log(f"MLP: test_bal_acc={results['test_bal_acc']*100:.2f}%")
            plot_confusion(results['test_labels'], results['test_preds'],
                           os.path.join(args.output_dir, "cm_mlp.png"),
                           title="Spatial Bins MLP")
            _wandb_image(os.path.join(args.output_dir, "cm_mlp.png"), "confusion/mlp")
            _wandb_log({
                "mlp/test_acc": results["test_acc"],
                "mlp/test_bal_acc": results["test_bal_acc"],
                "mlp/test_f1": results["test_f1"],
            })
            _add_probabilistic("mlp", results)

    # ---- Fine-tune modes ---- #
    if "finetune" in run_modes:
        log("=" * 40 + " FINE-TUNE " + "=" * 40)
        torch.cuda.empty_cache()
        if args.backbone == "whisper_distill":
            backbone = WhisperDistillBackbone(backbone_config).to(device)
            if args.ssl_checkpoint:
                ckpt = torch.load(args.ssl_checkpoint, map_location=device, weights_only=False)
                state_dict = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
                backbone.load_state_dict(state_dict, strict=False)
        else:
            backbone = WhisperBackbone(backbone_config).to(device)

        ft_train = DataLoader(train_ds, batch_size=args.finetune_batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
        ft_val = DataLoader(val_ds, batch_size=args.finetune_batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        ft_test = DataLoader(test_ds, batch_size=args.finetune_batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

        results = finetune_train(
            backbone, ft_train, ft_val, ft_test, device,
            hidden_dim=backbone.hidden_dim, num_classes=NUM_CLASSES,
            unfreeze_layers=args.unfreeze_layers, epochs=args.finetune_epochs,
            lr_head=args.finetune_lr_head, lr_backbone=args.finetune_lr_backbone,
            output_dir=args.output_dir,
        )
        all_results["finetune"] = results
        log(f"Finetune: test_bal_acc={results['test_bal_acc']*100:.2f}%")
        plot_confusion(results['test_labels'], results['test_preds'],
                       os.path.join(args.output_dir, "cm_finetune.png"),
                       title="Spatial Bins Finetune")
        _wandb_image(os.path.join(args.output_dir, "cm_finetune.png"), "confusion/finetune")
        _wandb_log({
            "finetune/test_acc": results["test_acc"],
            "finetune/test_bal_acc": results["test_bal_acc"],
            "finetune/test_f1": results["test_f1"],
        })
        _add_probabilistic("finetune", results)

    if "full_finetune" in run_modes:
        log("=" * 40 + " FULL FINE-TUNE " + "=" * 40)
        torch.cuda.empty_cache()
        if args.backbone == "whisper_distill":
            backbone = WhisperDistillBackbone(backbone_config).to(device)
            if args.ssl_checkpoint:
                ckpt = torch.load(args.ssl_checkpoint, map_location=device, weights_only=False)
                state_dict = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
                backbone.load_state_dict(state_dict, strict=False)
        else:
            backbone = WhisperBackbone(backbone_config).to(device)

        ft_train = DataLoader(train_ds, batch_size=args.finetune_batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
        ft_val = DataLoader(val_ds, batch_size=args.finetune_batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        ft_test = DataLoader(test_ds, batch_size=args.finetune_batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

        n_encoder_layers = len(backbone.encoder.layers)
        results = finetune_train(
            backbone, ft_train, ft_val, ft_test, device,
            hidden_dim=backbone.hidden_dim, num_classes=NUM_CLASSES,
            unfreeze_layers=n_encoder_layers, epochs=args.finetune_epochs,
            lr_head=args.finetune_lr_head, lr_backbone=args.finetune_lr_backbone,
            output_dir=args.output_dir, mode_prefix="full_finetune",
        )
        all_results["full_finetune"] = results
        log(f"Full Finetune: test_bal_acc={results['test_bal_acc']*100:.2f}%")
        plot_confusion(results['test_labels'], results['test_preds'],
                       os.path.join(args.output_dir, "cm_full_finetune.png"),
                       title="Spatial Bins Full Finetune")
        _wandb_image(os.path.join(args.output_dir, "cm_full_finetune.png"), "confusion/full_finetune")
        _wandb_log({
            "full_finetune/test_acc": results["test_acc"],
            "full_finetune/test_bal_acc": results["test_bal_acc"],
            "full_finetune/test_f1": results["test_f1"],
        })
        _add_probabilistic("full_finetune", results)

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
    log("RESULTS SUMMARY — SPATIAL BIN CLASSIFICATION")
    log(f"Random baseline: {100/NUM_CLASSES:.2f}%")
    log(f"Model: {args.model_id}")
    log("=" * 60)
    for mode_name, res in all_results.items():
        prob_str = ""
        if "prob_metrics" in res:
            pm = res["prob_metrics"]
            prob_str = (f"  ECE={pm['ece']:.4f}  Brier={pm['brier_score']:.4f}  "
                        f"Entropy={pm['mean_entropy']:.4f}  Conf={pm['mean_confidence']:.4f}")
        log(f"  {mode_name:15s}: test_bal_acc={res['test_bal_acc']*100:.2f}%  "
            f"test_f1={res['test_f1']*100:.2f}%  val_bal_acc={res['val_bal_acc']*100:.2f}%"
            f"{prob_str}")
        per_class = res.get("test_per_class_acc", res.get("test_bin_acc", {}))
        if per_class:
            for bname, bacc in sorted(per_class.items()):
                log(f"    {bname:15s}: {bacc*100:.1f}%")

    # Classification report for best mode
    if all_results:
        best_mode = max(all_results, key=lambda k: all_results[k]['test_bal_acc'])
        best_res = all_results[best_mode]
        report = classification_report(
            best_res['test_labels'], best_res['test_preds'],
            target_names=[BIN_ID_TO_NAME.get(i, f"B{i}") for i in range(NUM_CLASSES)],
            digits=3,
        )
        log(f"\nBest mode: {best_mode}")
        log(f"Classification Report:\n{report}")

    # Save summary with all-split results
    class_names = [BIN_ID_TO_NAME.get(i, f"B{i}") for i in range(NUM_CLASSES)]
    summary = {
        "metadata": {
            "task": "spatial_bin_classification",
            "model": args.model_id,
            "backbone": args.backbone,
            "hidden_dim": backbone.hidden_dim,
            "num_classes": NUM_CLASSES,
            "class_names": class_names,
            "ssl_checkpoint": args.ssl_checkpoint or None,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "results": {},
    }
    for k, v in all_results.items():
        mode_result = {
            "test_bal_acc": v["test_bal_acc"],
            "test_f1": v["test_f1"],
            "test_acc": v.get("test_acc"),
            "val_bal_acc": v["val_bal_acc"],
            "test_per_class_acc": v.get("test_per_class_acc", v.get("test_bin_acc", {})),
            "train_bal_acc": v.get("train_bal_acc"),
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
