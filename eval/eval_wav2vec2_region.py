#!/usr/bin/env python3
"""Wav2Vec2 SSL pretrained encoder -> 13-class brain region classification.

Loads SSL pre-trained Wav2Vec2ForPreTraining checkpoint, extracts encoder
embeddings, and evaluates via linear probe, MLP probe, and end-to-end
fine-tuning.

Outputs:
  - CSV with train/val/test per-region accuracies for all modes
  - Interactive PCA and t-SNE HTML plots (Plotly)
  - Static PCA/t-SNE PNGs, confusion matrices, region accuracy bar charts
  - results.json summary

Modes:
  1. linear:   Frozen encoder -> Linear(768, 13)
  2. mlp:      Frozen encoder -> MLP(768->256->128->13)
  3. finetune: Unfreeze last N encoder layers + MLP head, end-to-end

Usage:
    python eval_wav2vec2_region.py \
        --ssl_checkpoint ${CKPT_DIR}/ssl_resume_.../best_model \
        --compact_data_path /path/to/compact_balanced_session_level \
        --mode all --output_dir ${WORKSPACE}/results/wav2vec2_region
"""

import argparse
import csv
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
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
ALPHABRAIN_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(ALPHABRAIN_ROOT))

from utils.preprocessing import preprocess_batch

try:
    import wandb
except ImportError:
    wandb = None

from transformers import Wav2Vec2ForPreTraining

REGION_ID_TO_NAME = {
    0: 'VIS', 1: 'HPF', 2: 'OLF', 3: 'AMY', 4: 'CTX-STR', 5: 'TH-GEN',
    6: 'VIS-TH', 7: 'AUD-TH', 8: 'SM-TH', 9: 'RT-ZI', 10: 'MB-Tect',
    11: 'MB-Teg', 12: 'Misc',
}
NUM_CLASSES = 13
HIDDEN_DIM = 768  # Wav2Vec2 encoder hidden size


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


# ===================== Per-Region Metrics ===================== #

def compute_region_metrics(preds, labels, criterion=None, logits=None):
    if isinstance(labels, torch.Tensor):
        labels_np = labels.cpu().numpy()
    else:
        labels_np = np.asarray(labels)

    if isinstance(preds, torch.Tensor):
        preds_np = preds.cpu().numpy()
    else:
        preds_np = np.asarray(preds)

    if preds_np.ndim == 2:
        preds_np = preds_np.argmax(axis=1)

    result = {"per_region_acc": {}, "per_region_loss": {}}

    for rid in range(NUM_CLASSES):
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


def plot_region_accuracy(per_region_acc, save_path, title=""):
    regions = list(per_region_acc.keys())
    accs = [per_region_acc[r] * 100 for r in regions]

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(regions, accs, color=plt.cm.tab20(np.linspace(0, 1, len(regions))))
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(f'{title} Per-Region Accuracy')
    ax.set_ylim(0, 105)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=8)
    ax.axhline(y=100 / NUM_CLASSES, color='red', linestyle='--', label=f'Random ({100/NUM_CLASSES:.1f}%)')
    ax.legend()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ===================== Wav2Vec2 Encoder Wrapper ===================== #

class Wav2Vec2Encoder:
    """Wraps Wav2Vec2ForPreTraining to extract encoder embeddings."""

    def __init__(self, checkpoint_path, device, no_ssl=False):
        if no_ssl:
            from transformers import Wav2Vec2Model
            log("Loading pretrained facebook/wav2vec2-base (no SSL on LFP)")
            self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
            self.model.config.mask_time_prob = 0.0
            self.model.config.apply_spec_augment = False
            self._is_base_model = True
        else:
            log(f"Loading Wav2Vec2 SSL checkpoint from {checkpoint_path}")
            self.model = Wav2Vec2ForPreTraining.from_pretrained(checkpoint_path)
            self.model.config.mask_time_prob = 0.0
            self.model.config.apply_spec_augment = False
            self._is_base_model = False
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.hidden_dim = self.model.config.hidden_size  # 768
        self.needs_resampling = True
        n_params = sum(p.numel() for p in self.model.parameters())
        log(f"Wav2Vec2 encoder: {n_params:,} params, hidden_dim={self.hidden_dim}")

    def _wav2vec2(self):
        """Return the wav2vec2 sub-module regardless of wrapper type."""
        if self._is_base_model:
            return self.model  # Wav2Vec2Model IS the encoder
        return self.model.wav2vec2  # Wav2Vec2ForPreTraining wraps it

    def parameters(self):
        return self._wav2vec2().parameters()

    @property
    def encoder(self):
        return self._wav2vec2().encoder

    def eval(self):
        self.model.eval()
        return self

    def train(self):
        self.model.train()
        return self

    @torch.no_grad()
    def encode(self, input_values):
        """Extract mean-pooled encoder embeddings (768-d)."""
        outputs = self._wav2vec2()(input_values, output_hidden_states=False)
        # Mean pool over time: (B, T, 768) -> (B, 768)
        return outputs.last_hidden_state.mean(dim=1)

    def to(self, device):
        self.model.to(device)
        self.device = device
        return self

    def state_dict(self):
        return self._wav2vec2().state_dict()

    def load_state_dict(self, state_dict):
        self._wav2vec2().load_state_dict(state_dict)


# ===================== Embedding Extraction ===================== #

@torch.no_grad()
def extract_embeddings(encoder, dataloader, device):
    encoder.eval()
    all_emb, all_labels = [], []

    for batch in dataloader:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            waveforms, labels = batch[0], batch[1]
        else:
            continue

        waveforms = waveforms.float().to(device, non_blocking=True)
        waveforms = preprocess_batch(waveforms, encoder.needs_resampling)
        emb = encoder.encode(waveforms)

        all_emb.append(emb.cpu())
        all_labels.append(labels if torch.is_tensor(labels) else torch.tensor(labels))

    return torch.cat(all_emb, 0), torch.cat(all_labels, 0)


# ===================== Visualization ===================== #

def plot_pca_3d(embeddings, labels, save_path, title=""):
    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else embeddings
    lab_np = labels.numpy() if torch.is_tensor(labels) else labels

    scaler = StandardScaler()
    emb_scaled = scaler.fit_transform(emb_np)
    pca = PCA(n_components=3, random_state=0)
    emb_3d = pca.fit_transform(emb_scaled)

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
    return var_explained, emb_3d, lab_np


def plot_pca_3d_interactive(embeddings, labels, save_path_html, title=""):
    """Generate interactive Plotly 3D PCA and save as HTML."""
    if go is None:
        log("  Plotly not available, skipping interactive PCA")
        return None

    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else embeddings
    lab_np = labels.numpy() if torch.is_tensor(labels) else labels

    scaler = StandardScaler()
    emb_scaled = scaler.fit_transform(emb_np)
    pca = PCA(n_components=3, random_state=0)
    emb_3d = pca.fit_transform(emb_scaled)
    var = pca.explained_variance_ratio_

    unique_labels = sorted(np.unique(lab_np))
    cmap = plt.cm.get_cmap('tab20', max(len(unique_labels), 13))

    traces = []
    for i, lid in enumerate(unique_labels):
        mask = lab_np == lid
        name = REGION_ID_TO_NAME.get(int(lid), f"C{lid}")
        r, g, b, _ = cmap(i)
        color_str = f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"
        traces.append(go.Scatter3d(
            x=emb_3d[mask, 0].tolist(),
            y=emb_3d[mask, 1].tolist(),
            z=emb_3d[mask, 2].tolist(),
            mode="markers",
            marker=dict(size=2, color=color_str, opacity=0.6),
            name=f"{name} ({mask.sum()})",
            hovertemplate=f"{name}<br>PC1:%{{x:.2f}}<br>PC2:%{{y:.2f}}<br>PC3:%{{z:.2f}}<extra></extra>",
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"{title} (var={sum(var)*100:.1f}%)",
        scene=dict(
            xaxis_title=f"PC1 ({var[0]*100:.1f}%)",
            yaxis_title=f"PC2 ({var[1]*100:.1f}%)",
            zaxis_title=f"PC3 ({var[2]*100:.1f}%)",
        ),
        width=900, height=700,
    )
    fig.write_html(save_path_html)
    log(f"  Interactive PCA saved: {save_path_html}")
    return fig


def plot_tsne(embeddings, labels, save_path, title="", perplexity=30):
    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else embeddings
    lab_np = labels.numpy() if torch.is_tensor(labels) else labels

    scaler = StandardScaler()
    emb_scaled = scaler.fit_transform(emb_np)

    log(f"  Running t-SNE (perplexity={perplexity}, n={len(emb_np)})...")
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                max_iter=1000, init='pca', learning_rate='auto')
    emb_2d = tsne.fit_transform(emb_scaled)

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
    return emb_2d, lab_np


def plot_tsne_interactive(embeddings, labels, save_path_html, title="", perplexity=30):
    """Generate interactive Plotly 2D t-SNE and save as HTML."""
    if go is None:
        log("  Plotly not available, skipping interactive t-SNE")
        return None

    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else embeddings
    lab_np = labels.numpy() if torch.is_tensor(labels) else labels

    scaler = StandardScaler()
    emb_scaled = scaler.fit_transform(emb_np)

    log(f"  Running t-SNE for interactive plot (perplexity={perplexity}, n={len(emb_np)})...")
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                max_iter=1000, init='pca', learning_rate='auto')
    emb_2d = tsne.fit_transform(emb_scaled)

    unique_labels = sorted(np.unique(lab_np))
    cmap = plt.cm.get_cmap('tab20', max(len(unique_labels), 13))

    traces = []
    for i, lid in enumerate(unique_labels):
        mask = lab_np == lid
        name = REGION_ID_TO_NAME.get(int(lid), f"C{lid}")
        r, g, b, _ = cmap(i)
        color_str = f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"
        traces.append(go.Scatter(
            x=emb_2d[mask, 0].tolist(),
            y=emb_2d[mask, 1].tolist(),
            mode="markers",
            marker=dict(size=3, color=color_str, opacity=0.6),
            name=f"{name} ({mask.sum()})",
            hovertemplate=f"{name}<br>tSNE1:%{{x:.2f}}<br>tSNE2:%{{y:.2f}}<extra></extra>",
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title,
        xaxis_title="t-SNE 1",
        yaxis_title="t-SNE 2",
        width=900, height=700,
    )
    fig.write_html(save_path_html)
    log(f"  Interactive t-SNE saved: {save_path_html}")
    return fig


def plot_confusion(labels, preds, save_path, title=""):
    unique = sorted(np.unique(np.concatenate([labels, preds])))
    names = [REGION_ID_TO_NAME.get(int(l), f"C{l}") for l in unique]
    cm = confusion_matrix(labels, preds, labels=unique)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'{title} Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ===================== CSV Results ===================== #

def build_results_csv(all_results, output_dir):
    """Build CSV with train/val/test per-region accuracies for all modes."""
    csv_path = os.path.join(output_dir, "region_accuracies.csv")
    region_names = [REGION_ID_TO_NAME[i] for i in range(NUM_CLASSES)]

    rows = []
    for mode_name, res in all_results.items():
        for split_name in ["train", "val", "test"]:
            key = f"{split_name}_region_acc"
            if key not in res:
                continue
            row = {
                "mode": mode_name,
                "split": split_name,
                "overall_acc": res.get(f"{split_name}_acc", ""),
                "balanced_acc": res.get(f"{split_name}_bal_acc", ""),
                "f1_weighted": res.get(f"{split_name}_f1", ""),
            }
            for rname in region_names:
                row[rname] = res[key].get(rname, "")
            rows.append(row)

    fieldnames = ["mode", "split", "overall_acc", "balanced_acc", "f1_weighted"] + region_names
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    log(f"Region accuracies CSV saved: {csv_path}")
    return csv_path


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

        all_train_logits = torch.cat(all_train_logits)
        all_train_labels_t = torch.cat(all_train_labels)
        train_preds = all_train_logits.argmax(1).cpu().numpy()
        train_labels_np = all_train_labels_t.cpu().numpy()
        train_acc = accuracy_score(train_labels_np, train_preds)
        train_bal_acc = balanced_accuracy_score(train_labels_np, train_preds)
        train_region = compute_region_metrics(train_preds, train_labels_np, criterion=criterion, logits=all_train_logits)

        # ---- Val ---- #
        head.eval()
        with torch.no_grad():
            val_logits = head(val_emb_d)
            val_loss = criterion(val_logits, val_labels_d).item()
            val_preds = val_logits.argmax(1).cpu().numpy()
            val_labels_np = val_labels.numpy()

        val_acc = accuracy_score(val_labels_np, val_preds)
        val_bal_acc = balanced_accuracy_score(val_labels_np, val_preds)
        val_region = compute_region_metrics(val_preds, val_labels_np, criterion=criterion, logits=val_logits)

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
        for rname, racc in val_region["per_region_acc"].items():
            log_dict[f"{mode_name}/val_region_acc/{rname}"] = racc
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

    # ---- Best model -> evaluate all splits ---- #
    head.load_state_dict(best_state)
    head.eval()

    results = {"val_bal_acc": best_val_bal_acc}

    for split_name, emb, labels in [("train", train_emb, train_labels),
                                     ("val", val_emb, val_labels),
                                     ("test", test_emb, test_labels)]:
        with torch.no_grad():
            logits = head(emb.to(device))
            preds = logits.argmax(1).cpu().numpy()
            labels_np = labels.numpy()

        region = compute_region_metrics(preds, labels_np, criterion=criterion, logits=logits)

        results[f"{split_name}_acc"] = accuracy_score(labels_np, preds)
        results[f"{split_name}_bal_acc"] = balanced_accuracy_score(labels_np, preds)
        results[f"{split_name}_f1"] = f1_score(labels_np, preds, average='weighted')
        results[f"{split_name}_region_acc"] = region["per_region_acc"]
        results[f"{split_name}_preds"] = preds
        results[f"{split_name}_labels"] = labels_np

    # Test confusion matrix
    plot_confusion(results['test_labels'], results['test_preds'],
                   os.path.join(output_dir, f"cm_{mode_name}.png"),
                   title=f"Wav2Vec2 SSL {mode_name.title()}")
    _wandb_image(os.path.join(output_dir, f"cm_{mode_name}.png"), f"confusion/{mode_name}")

    # Test region accuracy bar chart
    if results["test_region_acc"]:
        racc_path = os.path.join(output_dir, f"region_acc_{mode_name}.png")
        plot_region_accuracy(results["test_region_acc"], racc_path,
                             title=f"Wav2Vec2 SSL {mode_name.title()} Test")
        _wandb_image(racc_path, f"{mode_name}/test_region_acc_chart")

    # Projection layer PCA + t-SNE (for MLP head)
    if hasattr(head, 'project'):
        with torch.no_grad():
            val_proj = head.project(val_emb.to(device)).cpu()

        proj_pca_path = os.path.join(output_dir, f"pca_proj_{mode_name}.png")
        plot_pca_3d(val_proj, val_labels, proj_pca_path,
                    title=f"Wav2Vec2 SSL {mode_name.title()} Projection (128d)")
        _wandb_image(proj_pca_path, f"pca/proj_{mode_name}")

        proj_pca_html = os.path.join(output_dir, f"pca_proj_{mode_name}.html")
        plot_pca_3d_interactive(val_proj, val_labels, proj_pca_html,
                                title=f"Wav2Vec2 SSL {mode_name.title()} Projection (128d)")

        proj_tsne_path = os.path.join(output_dir, f"tsne_proj_{mode_name}.png")
        plot_tsne(val_proj, val_labels, proj_tsne_path,
                  title=f"Wav2Vec2 SSL {mode_name.title()} Projection (128d)")
        _wandb_image(proj_tsne_path, f"tsne/proj_{mode_name}")

        proj_tsne_html = os.path.join(output_dir, f"tsne_proj_{mode_name}.html")
        plot_tsne_interactive(val_proj, val_labels, proj_tsne_html,
                              title=f"Wav2Vec2 SSL {mode_name.title()} Projection (128d)")

    return results


# ===================== Fine-tuning ===================== #

class FineTuneModel(nn.Module):
    def __init__(self, encoder, hidden_dim, num_classes, dropout=0.3):
        super().__init__()
        self.encoder = encoder
        self.head = MLPHead(hidden_dim, num_classes, dropout=dropout)

    def forward(self, input_values):
        emb = self.encoder.encode(input_values)
        return self.head(emb)


def finetune_train(encoder, train_loader, val_loader, test_loader,
                   device, hidden_dim, num_classes,
                   unfreeze_layers=4, epochs=30, lr_head=1e-3, lr_backbone=1e-5,
                   weight_decay=1e-4, output_dir=""):
    for p in encoder.parameters():
        p.requires_grad_(False)

    encoder_layers = encoder.encoder.layers
    n_layers = len(encoder_layers)
    for layer in list(encoder_layers)[-unfreeze_layers:]:
        for p in layer.parameters():
            p.requires_grad_(True)

    unfrozen = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in encoder.parameters())
    log(f"  Unfroze last {unfreeze_layers}/{n_layers} layers: "
        f"{unfrozen:,}/{total_params:,} params trainable ({100*unfrozen/total_params:.1f}%)")

    model = FineTuneModel(encoder, hidden_dim, num_classes).to(device)

    backbone_params = [p for p in encoder.parameters() if p.requires_grad]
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
        # ---- Train ---- #
        model.train()
        epoch_loss = 0.0
        all_preds, all_labels_ep = [], []

        for batch in train_loader:
            waveforms, labels = batch[0], batch[1]
            waveforms = waveforms.float().to(device, non_blocking=True)
            waveforms = preprocess_batch(waveforms, encoder.needs_resampling)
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
        avg_train_loss = epoch_loss / len(train_loader)
        train_preds = np.concatenate(all_preds)
        train_labels_np = np.concatenate(all_labels_ep)
        train_acc = accuracy_score(train_labels_np, train_preds)
        train_bal_acc = balanced_accuracy_score(train_labels_np, train_preds)

        # ---- Val ---- #
        model.eval()
        val_loss_sum, val_n = 0.0, 0
        val_preds_all, val_labels_all = [], []
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for batch in val_loader:
                waveforms, labels = batch[0], batch[1]
                waveforms = waveforms.float().to(device, non_blocking=True)
                waveforms = preprocess_batch(waveforms, encoder.needs_resampling)
                labels_d = labels.long().to(device)

                logits = model(waveforms)
                val_loss_sum += criterion(logits, labels_d).item() * labels_d.size(0)
                val_n += labels_d.size(0)
                val_preds_all.append(logits.argmax(1).cpu().numpy())
                val_labels_all.append(labels.numpy() if torch.is_tensor(labels) else np.array(labels))

        val_loss = val_loss_sum / val_n
        val_preds_np = np.concatenate(val_preds_all)
        val_labels_np = np.concatenate(val_labels_all)
        val_acc = accuracy_score(val_labels_np, val_preds_np)
        val_bal_acc = balanced_accuracy_score(val_labels_np, val_preds_np)

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_head_state = {k: v.clone() for k, v in model.head.state_dict().items()}
            best_backbone_state = {k: v.clone() for k, v in encoder.state_dict().items()}

        # ---- W&B per-epoch ---- #
        log_dict = {
            "finetune/train_loss": avg_train_loss,
            "finetune/val_loss": val_loss,
            "finetune/train_acc": train_acc,
            "finetune/train_bal_acc": train_bal_acc,
            "finetune/val_acc": val_acc,
            "finetune/val_bal_acc": val_bal_acc,
            "finetune/epoch": epoch + 1,
        }
        _wandb_log(log_dict)

        log(f"  [finetune] ep {epoch+1}/{epochs}: "
            f"train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_bal_acc={train_bal_acc*100:.1f}% val_bal_acc={val_bal_acc*100:.1f}% "
            f"(best={best_val_bal_acc*100:.1f}%)")

    # ---- Save best checkpoint ---- #
    if output_dir and best_head_state is not None:
        ckpt_path = os.path.join(output_dir, "best_finetune_checkpoint.pt")
        torch.save({
            "backbone_state_dict": best_backbone_state,
            "head_state_dict": best_head_state,
            "mode": "finetune",
            "val_bal_acc": best_val_bal_acc,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
            "unfreeze_layers": unfreeze_layers,
        }, ckpt_path)
        log(f"  Saved best finetune checkpoint to {ckpt_path}")

    # ---- Best model -> evaluate all splits ---- #
    model.head.load_state_dict(best_head_state)
    encoder.load_state_dict(best_backbone_state)
    model.eval()

    results = {"val_bal_acc": best_val_bal_acc}

    for split_name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        all_preds_s, all_labels_s = [], []
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for batch in loader:
                waveforms, labels = batch[0], batch[1]
                waveforms = waveforms.float().to(device, non_blocking=True)
                waveforms = preprocess_batch(waveforms, encoder.needs_resampling)
                logits = model(waveforms)
                all_preds_s.append(logits.argmax(1).cpu().numpy())
                all_labels_s.append(labels.numpy() if torch.is_tensor(labels) else np.array(labels))

        preds = np.concatenate(all_preds_s)
        labels_np = np.concatenate(all_labels_s)
        region = compute_region_metrics(preds, labels_np)

        results[f"{split_name}_acc"] = accuracy_score(labels_np, preds)
        results[f"{split_name}_bal_acc"] = balanced_accuracy_score(labels_np, preds)
        results[f"{split_name}_f1"] = f1_score(labels_np, preds, average='weighted')
        results[f"{split_name}_region_acc"] = region["per_region_acc"]
        results[f"{split_name}_preds"] = preds
        results[f"{split_name}_labels"] = labels_np

    # Plots
    plot_confusion(results['test_labels'], results['test_preds'],
                   os.path.join(output_dir, "cm_finetune.png"),
                   title="Wav2Vec2 SSL Finetune")
    _wandb_image(os.path.join(output_dir, "cm_finetune.png"), "confusion/finetune")

    if results["test_region_acc"]:
        racc_path = os.path.join(output_dir, "region_acc_finetune.png")
        plot_region_accuracy(results["test_region_acc"], racc_path,
                             title="Wav2Vec2 SSL Finetune Test")
        _wandb_image(racc_path, "finetune/test_region_acc_chart")

    # Finetuned encoder PCA + t-SNE (val set)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    model.eval()

    val_embs, val_projs, val_labs = [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for batch in val_loader:
            waveforms, labels = batch[0], batch[1]
            waveforms = waveforms.float().to(device, non_blocking=True)
            waveforms = preprocess_batch(waveforms, encoder.needs_resampling)
            emb = encoder.encode(waveforms)
            proj = model.head.project(emb)
            val_embs.append(emb.cpu())
            val_projs.append(proj.float().cpu())
            val_labs.append(labels if torch.is_tensor(labels) else torch.tensor(labels))

    val_embs = torch.cat(val_embs, 0)
    val_projs = torch.cat(val_projs, 0)
    val_labs = torch.cat(val_labs, 0)

    # Encoder embeddings
    pca_enc_path = os.path.join(output_dir, "pca_encoder_finetune.png")
    plot_pca_3d(val_embs, val_labs, pca_enc_path, title="Wav2Vec2 SSL Finetuned Encoder")
    _wandb_image(pca_enc_path, "pca/encoder_finetune")
    plot_pca_3d_interactive(val_embs, val_labs,
                            os.path.join(output_dir, "pca_encoder_finetune.html"),
                            title="Wav2Vec2 SSL Finetuned Encoder (768d)")

    tsne_enc_path = os.path.join(output_dir, "tsne_encoder_finetune.png")
    plot_tsne(val_embs, val_labs, tsne_enc_path, title="Wav2Vec2 SSL Finetuned Encoder")
    _wandb_image(tsne_enc_path, "tsne/encoder_finetune")
    plot_tsne_interactive(val_embs, val_labs,
                          os.path.join(output_dir, "tsne_encoder_finetune.html"),
                          title="Wav2Vec2 SSL Finetuned Encoder (768d)")

    # Projection layer
    pca_proj_path = os.path.join(output_dir, "pca_proj_finetune.png")
    plot_pca_3d(val_projs, val_labs, pca_proj_path, title="Wav2Vec2 SSL Finetune Projection (128d)")
    _wandb_image(pca_proj_path, "pca/proj_finetune")
    plot_pca_3d_interactive(val_projs, val_labs,
                            os.path.join(output_dir, "pca_proj_finetune.html"),
                            title="Wav2Vec2 SSL Finetune Projection (128d)")

    tsne_proj_path = os.path.join(output_dir, "tsne_proj_finetune.png")
    plot_tsne(val_projs, val_labs, tsne_proj_path, title="Wav2Vec2 SSL Finetune Projection (128d)")
    _wandb_image(tsne_proj_path, "tsne/proj_finetune")
    plot_tsne_interactive(val_projs, val_labs,
                          os.path.join(output_dir, "tsne_proj_finetune.html"),
                          title="Wav2Vec2 SSL Finetune Projection (128d)")

    return results


# ===================== Main ===================== #

def main():
    parser = argparse.ArgumentParser(
        description="Wav2Vec2 SSL encoder -> 13-class brain region decoding")
    parser.add_argument("--ssl_checkpoint", type=str, default=None,
                        help="Path to SSL pre-trained Wav2Vec2ForPreTraining model dir")
    parser.add_argument("--no_ssl", action="store_true", default=False,
                        help="Use pretrained facebook/wav2vec2-base (no SSL on LFP)")
    parser.add_argument("--compact_data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--mode", type=str, default="all",
                        choices=["linear", "mlp", "finetune", "all"])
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

    # Init wandb
    if wandb is not None:
        run_prefix = "wav2vec2_baseline" if args.no_ssl else "wav2vec2_ssl"
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "lfp2vec_training"),
            entity=os.environ.get("WANDB_ENTITY", "${WANDB_ENTITY}"),
            group="wav2vec2_region_decoding",
            name=f"{run_prefix}_{args.mode}",
            config=vars(args),
        )

    # Validate args
    if not args.no_ssl and not args.ssl_checkpoint:
        raise ValueError("Must provide --ssl_checkpoint or --no_ssl")

    # Load encoder
    encoder = Wav2Vec2Encoder(args.ssl_checkpoint, device, no_ssl=args.no_ssl)
    checkpoint_label = "facebook/wav2vec2-base (no SSL)" if args.no_ssl else args.ssl_checkpoint

    # Load data
    from blind_localization.data.lazyloader_dataset import CompactDataset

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

    run_modes = ["linear", "mlp", "finetune"] if args.mode == "all" else [args.mode]
    all_results = {}

    # ---- Frozen probe modes ---- #
    if "linear" in run_modes or "mlp" in run_modes:
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad_(False)

        log("Extracting embeddings (frozen Wav2Vec2 SSL encoder)...")
        t0 = time.time()
        train_emb, train_labels = extract_embeddings(encoder, train_loader, device)
        val_emb, val_labels = extract_embeddings(encoder, val_loader, device)
        test_emb, test_labels = extract_embeddings(encoder, test_loader, device)
        log(f"Done in {time.time()-t0:.1f}s: train={train_emb.shape}, "
            f"val={val_emb.shape}, test={test_emb.shape}")

        # PCA + t-SNE of raw SSL encoder embeddings (val set)
        pca_path = os.path.join(args.output_dir, "pca_encoder_ssl.png")
        plot_pca_3d(val_emb, val_labels, pca_path, title="Wav2Vec2 SSL Encoder (pretrained)")
        _wandb_image(pca_path, "pca/encoder_ssl")
        plot_pca_3d_interactive(val_emb, val_labels,
                                os.path.join(args.output_dir, "pca_encoder_ssl.html"),
                                title="Wav2Vec2 SSL Encoder (768d)")

        tsne_path = os.path.join(args.output_dir, "tsne_encoder_ssl.png")
        plot_tsne(val_emb, val_labels, tsne_path, title="Wav2Vec2 SSL Encoder (pretrained)")
        _wandb_image(tsne_path, "tsne/encoder_ssl")
        plot_tsne_interactive(val_emb, val_labels,
                              os.path.join(args.output_dir, "tsne_encoder_ssl.html"),
                              title="Wav2Vec2 SSL Encoder (768d)")

        if "linear" in run_modes:
            log("=" * 40 + " LINEAR PROBE " + "=" * 40)
            head = LinearHead(HIDDEN_DIM, NUM_CLASSES)
            results = train_probe(
                train_emb, train_labels, val_emb, val_labels,
                test_emb, test_labels, head, device,
                epochs=args.probe_epochs, lr=args.probe_lr, mode_name="linear",
                output_dir=args.output_dir,
            )
            all_results["linear"] = results
            log(f"Linear: val_bal_acc={results['val_bal_acc']*100:.2f}% "
                f"test_bal_acc={results['test_bal_acc']*100:.2f}% "
                f"test_f1={results['test_f1']*100:.2f}%")
            _wandb_log({
                "linear/test_acc": results["test_acc"],
                "linear/test_bal_acc": results["test_bal_acc"],
                "linear/test_f1": results["test_f1"],
                "linear/val_bal_acc": results["val_bal_acc"],
            })

        if "mlp" in run_modes:
            log("=" * 40 + " MLP PROBE " + "=" * 40)
            head = MLPHead(HIDDEN_DIM, NUM_CLASSES)
            results = train_probe(
                train_emb, train_labels, val_emb, val_labels,
                test_emb, test_labels, head, device,
                epochs=args.probe_epochs, lr=args.probe_lr, mode_name="mlp",
                output_dir=args.output_dir,
            )
            all_results["mlp"] = results
            log(f"MLP: val_bal_acc={results['val_bal_acc']*100:.2f}% "
                f"test_bal_acc={results['test_bal_acc']*100:.2f}% "
                f"test_f1={results['test_f1']*100:.2f}%")
            _wandb_log({
                "mlp/test_acc": results["test_acc"],
                "mlp/test_bal_acc": results["test_bal_acc"],
                "mlp/test_f1": results["test_f1"],
                "mlp/val_bal_acc": results["val_bal_acc"],
            })

    # ---- Fine-tune mode ---- #
    if "finetune" in run_modes:
        log("=" * 40 + " FINE-TUNE " + "=" * 40)
        if 'train_emb' in dir():
            del train_emb, val_emb, test_emb, train_labels, val_labels, test_labels
        torch.cuda.empty_cache()

        # Reload encoder fresh for fine-tuning
        encoder = Wav2Vec2Encoder(args.ssl_checkpoint, device, no_ssl=args.no_ssl)

        ft_train = DataLoader(train_ds, batch_size=args.finetune_batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
        ft_val = DataLoader(val_ds, batch_size=args.finetune_batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        ft_test = DataLoader(test_ds, batch_size=args.finetune_batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

        log(f"Fine-tuning (unfreeze last {args.unfreeze_layers} layers, "
            f"{args.finetune_epochs} epochs, batch_size={args.finetune_batch_size})...")
        results = finetune_train(
            encoder, ft_train, ft_val, ft_test, device,
            hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES,
            unfreeze_layers=args.unfreeze_layers,
            epochs=args.finetune_epochs,
            lr_head=args.finetune_lr_head,
            lr_backbone=args.finetune_lr_backbone,
            output_dir=args.output_dir,
        )
        all_results["finetune"] = results
        log(f"Finetune: val_bal_acc={results['val_bal_acc']*100:.2f}% "
            f"test_bal_acc={results['test_bal_acc']*100:.2f}% "
            f"test_f1={results['test_f1']*100:.2f}%")
        _wandb_log({
            "finetune/test_acc": results["test_acc"],
            "finetune/test_bal_acc": results["test_bal_acc"],
            "finetune/test_f1": results["test_f1"],
            "finetune/val_bal_acc": results["val_bal_acc"],
        })

    # ---- Build CSV ---- #
    csv_path = build_results_csv(all_results, args.output_dir)

    # ---- Summary ---- #
    log("\n" + "=" * 60)
    log("RESULTS SUMMARY")
    log(f"Random baseline: {100/NUM_CLASSES:.2f}%")
    log(f"Checkpoint: {checkpoint_label}")
    log("=" * 60)
    for mode_name, res in all_results.items():
        log(f"  {mode_name:10s}: test_bal_acc={res['test_bal_acc']*100:.2f}%  "
            f"test_f1={res['test_f1']*100:.2f}%  val_bal_acc={res['val_bal_acc']*100:.2f}%")
        if "test_region_acc" in res:
            for rname, racc in sorted(res["test_region_acc"].items()):
                log(f"    {rname:10s}: {racc*100:.1f}%")

    # Classification report for best mode
    best_mode = max(all_results, key=lambda k: all_results[k]['test_bal_acc'])
    best_res = all_results[best_mode]
    report = classification_report(
        best_res['test_labels'], best_res['test_preds'],
        target_names=[REGION_ID_TO_NAME.get(i, f"C{i}") for i in range(NUM_CLASSES)],
        digits=3,
    )
    log(f"\nBest mode: {best_mode}")
    log(f"Classification Report:\n{report}")

    # Save summary
    summary = {
        "ssl_checkpoint": checkpoint_label,
        "hidden_dim": HIDDEN_DIM,
        "random_baseline": 1.0 / NUM_CLASSES,
        "results": {},
    }
    for k, v in all_results.items():
        summary["results"][k] = {
            "val_bal_acc": v["val_bal_acc"],
            "train_acc": v.get("train_acc"),
            "train_bal_acc": v.get("train_bal_acc"),
            "val_acc": v.get("val_acc"),
            "test_acc": v["test_acc"],
            "test_bal_acc": v["test_bal_acc"],
            "test_f1": v["test_f1"],
            "train_region_acc": v.get("train_region_acc", {}),
            "val_region_acc": v.get("val_region_acc", {}),
            "test_region_acc": v.get("test_region_acc", {}),
        }

    with open(os.path.join(args.output_dir, "results.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    log(f"\nResults saved to {args.output_dir}")
    log(f"CSV: {csv_path}")

    if wandb is not None and wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
