#!/usr/bin/env python3
"""Downstream evaluation for SSL-pretrained backbones (frozen backbone only).

Modes:
  linear  — Frozen backbone → Linear(D, num_classes)
  mlp     — Frozen backbone → MLP(D→256→128→num_classes)
  all     — Run both linear and mlp

Train/val: compact_atlas_25k  |  Test: compact_atlas_eval_sets (set1..set5)
Probe depth: 9 (105 effective classes)

Outputs per run (in output_dir/):
  embeddings/  — backbone .npz + prediction .npz for train/val/each test set
  per_class_bar_{linear,mlp}.png  — precision/recall/F1 per class, mean±std over 5 sets
  pca_*.png    — 2D/3D PCA of backbone and projected embeddings
  confusion_matrix*.png
  eval_summary.json

Usage:
    python eval_linear_probe.py --backbone whisper_distill --config ... --checkpoint ...
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, classification_report,
    confusion_matrix
)
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
ALPHABRAIN_ROOT = PROJECT_ROOT.parent / "repo"
sys.path.insert(0, str(ALPHABRAIN_ROOT))

from backbones import get_backbone
from utils.preprocessing import preprocess_batch

try:
    import wandb
except ImportError:
    wandb = None


PROBE_DEPTH = 9  # Allen atlas hierarchy — cumulative leaf classes across depths 0..9


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wandb_log_image(path, key):
    """Log an image file to wandb if available."""
    if wandb is not None and wandb.run is not None and os.path.exists(path):
        wandb.log({key: wandb.Image(path)})


# ===================== Classifier Heads ===================== #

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
        """Return 128-dim intermediate representation (no final classifier)."""
        return self.proj(x)


# ===================== Embedding Extraction ===================== #

@torch.no_grad()
def extract_embeddings(backbone, dataloader, device, max_samples=None):
    """Extract frozen embeddings + labels + coords from a dataloader."""
    backbone.eval()
    all_emb, all_labels, all_coords = [], [], []
    n = 0

    for batch in dataloader:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            waveforms, labels = batch[0], batch[1]
            coords = batch[2] if len(batch) >= 3 else None
        else:
            continue

        waveforms = waveforms.float().to(device, non_blocking=True)
        waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
        emb = backbone.encode(waveforms)  # [B, hidden_dim]

        all_emb.append(emb.cpu())
        all_labels.append(labels if torch.is_tensor(labels) else torch.tensor(labels))
        if coords is not None:
            all_coords.append(coords if torch.is_tensor(coords) else torch.tensor(coords))
        n += emb.shape[0]

        if max_samples and n >= max_samples:
            break

    all_emb = torch.cat(all_emb, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_coords = torch.cat(all_coords, dim=0) if all_coords else None
    if max_samples:
        all_emb = all_emb[:max_samples]
        all_labels = all_labels[:max_samples]
        if all_coords is not None:
            all_coords = all_coords[:max_samples]
    return all_emb, all_labels, all_coords


# ===================== Probe Training (frozen backbone) ===================== #

def train_probe(train_emb, train_labels, val_emb, val_labels,
                test_emb, test_labels, head, device,
                epochs=100, lr=1e-3, weight_decay=1e-4, mode_name="linear",
                output_dir=None):
    """Train a classifier head on frozen embeddings."""
    head = head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(train_emb.to(device), train_labels.long().to(device))
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        head.train()
        epoch_loss = 0.0
        for emb_batch, label_batch in train_loader:
            optimizer.zero_grad()
            logits = head(emb_batch)
            loss = criterion(logits, label_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        # Val eval
        head.eval()
        with torch.no_grad():
            val_logits = head(val_emb.to(device))
            val_preds = val_logits.argmax(dim=1).cpu().numpy()
            val_acc = accuracy_score(val_labels.numpy(), val_preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}

        if (epoch + 1) % 20 == 0:
            avg_loss = epoch_loss / len(train_loader)
            log(f"  [{mode_name}] epoch {epoch+1}/{epochs}: loss={avg_loss:.4f} "
                f"val_acc={val_acc*100:.2f}% (best={best_val_acc*100:.2f}%)")

    # Load best and eval on test
    head.load_state_dict(best_state)
    head.eval()

    # Save best checkpoint
    if output_dir and best_state is not None:
        ckpt_path = os.path.join(output_dir, f"best_{mode_name}_head.pt")
        torch.save({"head_state_dict": best_state, "mode": mode_name,
                     "val_acc": best_val_acc, "hidden_dim": train_emb.shape[1]}, ckpt_path)
        log(f"  Saved best {mode_name} head to {ckpt_path}")

    with torch.no_grad():
        test_logits = head(test_emb.to(device))
        test_preds = test_logits.argmax(dim=1).cpu().numpy()
        test_labels_np = test_labels.numpy()

    test_acc = accuracy_score(test_labels_np, test_preds)
    test_f1 = f1_score(test_labels_np, test_preds, average='weighted')

    return {
        "val_acc": best_val_acc,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "test_preds": test_preds,
        "test_labels": test_labels_np,
    }


# ===================== Visualization ===================== #

def plot_pca_2d_3d(embeddings, labels, save_dir, title_prefix=""):
    """Generate 2D and 3D PCA plots with proper region labels."""
    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else embeddings
    lab_np = labels.numpy() if torch.is_tensor(labels) else labels

    std_per_dim = np.std(emb_np, axis=0)
    log(f"  Embedding stats: mean_std={np.mean(std_per_dim):.6f}, "
        f"max_std={np.max(std_per_dim):.6f}, min_std={np.min(std_per_dim):.6f}, "
        f"effective_rank={np.sum(std_per_dim > 1e-6)}/{emb_np.shape[1]}")

    pca = PCA(n_components=min(50, emb_np.shape[1]))
    emb_pca = pca.fit_transform(emb_np)

    n_comp = len(pca.explained_variance_ratio_)
    pc_strs = [f"PC{i+1}={pca.explained_variance_ratio_[i]*100:.1f}%"
               for i in range(min(3, n_comp))]
    top_k = min(10, n_comp)
    log(f"  PCA variance: {', '.join(pc_strs)}, "
        f"top{top_k}={sum(pca.explained_variance_ratio_[:top_k])*100:.1f}%")

    unique_labels = np.unique(lab_np)
    cmap = plt.cm.get_cmap('tab20', max(len(unique_labels), 13))

    # 2D PCA
    fig, ax = plt.subplots(figsize=(12, 9))
    for i, lid in enumerate(sorted(unique_labels)):
        mask = lab_np == lid
        name = f"Class {int(lid)}"
        ax.scatter(emb_pca[mask, 0], emb_pca[mask, 1],
                   c=[cmap(i)], label=f"{name} (n={mask.sum()})",
                   alpha=0.5, s=15)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title(f'{title_prefix} 2D PCA ({len(emb_np)} samples)')
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "pca_2d.png"), dpi=150, bbox_inches='tight')
    plt.close()

    # 3D PCA
    fig = plt.figure(figsize=(14, 10))
    ax3d = fig.add_subplot(111, projection='3d')
    for i, lid in enumerate(sorted(unique_labels)):
        mask = lab_np == lid
        name = f"Class {int(lid)}"
        ax3d.scatter(emb_pca[mask, 0], emb_pca[mask, 1], emb_pca[mask, 2],
                     c=[cmap(i)], label=f"{name} (n={mask.sum()})",
                     alpha=0.5, s=15)
    ax3d.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax3d.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax3d.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)')
    ax3d.set_title(f'{title_prefix} 3D PCA ({len(emb_np)} samples)')
    ax3d.legend(loc='center left', bbox_to_anchor=(1.15, 0.5), fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "pca_3d.png"), dpi=150, bbox_inches='tight')
    plt.close()

    return {
        "explained_variance_top3": pca.explained_variance_ratio_[:3].tolist(),
        "explained_variance_top10": float(sum(pca.explained_variance_ratio_[:10])),
        "effective_rank": int(np.sum(std_per_dim > 1e-6)),
    }


def plot_confusion_matrix(labels, preds, save_dir, title_prefix=""):
    """Plot confusion matrix."""
    unique = sorted(np.unique(np.concatenate([labels, preds])))
    names = [f"C{int(l)}" for l in unique]
    cm = confusion_matrix(labels, preds, labels=unique)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'{title_prefix} Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150, bbox_inches='tight')
    plt.close()


def plot_per_class_bar(per_set_preds, per_set_labels, save_dir,
                       id_to_name, title_prefix="", mode_name="linear"):
    """Bar chart with error bars: per-class precision/recall/F1 across eval sets.

    per_set_preds:  dict {set_name -> np.ndarray of preds}
    per_set_labels: dict {set_name -> np.ndarray of labels}
    """
    from sklearn.metrics import precision_recall_fscore_support

    set_names = list(per_set_preds.keys())
    all_labels = np.concatenate(list(per_set_labels.values()))
    classes = sorted(np.unique(all_labels).astype(int))
    n_cls = len(classes)

    # Collect per-class metrics across sets: shape [n_sets, n_classes]
    prec_all, rec_all, f1_all = [], [], []
    for sn in set_names:
        p, r, f, _ = precision_recall_fscore_support(
            per_set_labels[sn], per_set_preds[sn],
            labels=classes, zero_division=0, average=None,
        )
        prec_all.append(p)
        rec_all.append(r)
        f1_all.append(f)

    prec_all = np.array(prec_all)  # [n_sets, n_classes]
    rec_all  = np.array(rec_all)
    f1_all   = np.array(f1_all)

    prec_mean, prec_std = prec_all.mean(0), prec_all.std(0)
    rec_mean,  rec_std  = rec_all.mean(0),  rec_all.std(0)
    f1_mean,   f1_std   = f1_all.mean(0),   f1_all.std(0)

    class_names = [id_to_name.get(c, f"C{c}") for c in classes]
    x = np.arange(n_cls)
    width = 0.28

    fig, ax = plt.subplots(figsize=(max(16, n_cls * 0.35), 6))
    ax.bar(x - width, prec_mean, width, yerr=prec_std, label='Precision',
           capsize=3, alpha=0.8, color='steelblue')
    ax.bar(x,         rec_mean,  width, yerr=rec_std,  label='Recall',
           capsize=3, alpha=0.8, color='darkorange')
    ax.bar(x + width, f1_mean,   width, yerr=f1_std,   label='F1',
           capsize=3, alpha=0.8, color='seagreen')

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title(f'{title_prefix} Per-Class Metrics (mean ± std over {len(set_names)} eval sets)')
    ax.legend(loc='upper right')
    ax.axhline(1.0 / n_cls, color='red', linestyle='--', linewidth=0.8, label='random')
    plt.tight_layout()
    fname = os.path.join(save_dir, f"per_class_bar_{mode_name}.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    log(f"  Saved per-class bar chart: {fname}")
    return fname


# ===================== Main ===================== #

def main():
    parser = argparse.ArgumentParser(description="Downstream evaluation for SSL backbones")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="none",
                        help="Path to SSL checkpoint .pt, or 'none' to use raw HF pretrained weights")
    # train/val data: compact_atlas_25k; test data: compact_atlas_eval_sets (set1..setN)
    DEFAULT_TRAIN_PATH = str(Path("/scratch") / os.environ.get("USER", "user") /
                             "LFP2Vec/repo/blind_localization/data/atlas_data/compact_atlas_25k")
    DEFAULT_TEST_PATH  = str(Path("/scratch") / os.environ.get("USER", "user") /
                             "LFP2Vec/repo/blind_localization/data/atlas_data/compact_atlas_eval_sets")
    parser.add_argument("--train_data_path", type=str, default=DEFAULT_TRAIN_PATH,
                        help="compact_atlas_25k root (has train/ and val/ subdirs)")
    parser.add_argument("--test_data_path", type=str, default=DEFAULT_TEST_PATH,
                        help="compact_atlas_eval_sets root (has set1..setN subdirs with test/)")
    parser.add_argument("--compact_data_path", type=str, default="",
                        help="Legacy: overrides both train and test paths if set")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--mode", type=str, default="linear",
                        choices=["linear", "mlp", "all"],
                        help="Eval mode: linear, mlp, or all (both)")
    parser.add_argument("--probe_epochs", type=int, default=100)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    # Legacy --compact_data_path overrides both train and test
    if args.compact_data_path:
        args.train_data_path = args.compact_data_path
        args.test_data_path  = args.compact_data_path

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["backbone"] = args.backbone

    # Output dir
    output_dir = args.output_dir or \
        f"/scratch/{os.environ.get('USER', 'user')}/ray_results/eval/{args.backbone}_{args.mode}"
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    log(f"Mode: {args.mode}")
    log(f"Train/val data: {args.train_data_path}")
    log(f"Test data:      {args.test_data_path}")

    # Init wandb
    if wandb is not None:
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "lfp2vec_training"),
            entity=os.environ.get("WANDB_ENTITY", None),
            group=f"eval_{args.backbone}",
            name=f"eval_{args.backbone}_{args.mode}",
            config={**config, "mode": args.mode, "probe_epochs": args.probe_epochs,
                    "probe_depth": PROBE_DEPTH},
        )

    # Build backbone and load checkpoint
    log("Loading backbone...")
    backbone = get_backbone(args.backbone, config).to(device)
    log(f"Backbone: {backbone.get_num_params():,} params, hidden_dim={backbone.hidden_dim}")

    if args.checkpoint.lower() == "none":
        ckpt = {}
        log("No SSL checkpoint — using raw HF pretrained weights")
    else:
        ckpt = torch.load(args.checkpoint, map_location=device)
        backbone.load_state_dict(ckpt["backbone_state_dict"])
        log(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}, "
            f"val_loss={ckpt.get('val_loss', '?')}")

    # Load data
    from blind_localization.data.lazyloader_dataset import CompactDataset

    # Resolve number of classes from metadata.
    # Prefer fine_id_to_acr (leaf-level classes shared across all splits) → 116 classes.
    # Falls back to per-depth effective maps for legacy datasets.
    import pickle as _pickle
    _meta_path = os.path.join(args.train_data_path, "metadata.pkl")
    with open(_meta_path, "rb") as _f:
        _meta = _pickle.load(_f)
    _fid2acr = _meta.get("fine_id_to_acr", {})
    if _fid2acr:
        _acr_sorted = sorted(set(_fid2acr.values()))
        num_classes = len(_acr_sorted)
        id_to_name = {i: acr for i, acr in enumerate(_acr_sorted)}
    else:
        _eff_maps = _meta.get("effective_label_maps_by_depth", {}).get(PROBE_DEPTH)
        if _eff_maps:
            num_classes = max(_eff_maps.values()) + 1
        else:
            num_classes = _meta.get("effective_num_classes_by_depth", {}).get(PROBE_DEPTH)
            if num_classes is None:
                num_classes = _meta.get("num_classes_by_depth", {}).get(PROBE_DEPTH, 106)
        id_to_name = _meta.get("effective_id_to_name_by_depth", {}).get(PROBE_DEPTH, {})
    log(f"Probe depth={PROBE_DEPTH}, num_classes={num_classes}")

    # gpu_resample=True: keep data at native 1250 Hz; preprocess_batch() resamples on GPU.
    train_ds = CompactDataset(os.path.join(args.train_data_path, "train"),
                              include_labels=True, gpu_resample=True, atlas_depth=PROBE_DEPTH)
    val_ds   = CompactDataset(os.path.join(args.train_data_path, "val"),
                              include_labels=True, gpu_resample=True, atlas_depth=PROBE_DEPTH)
    log(f"Train/val data: train={len(train_ds)}, val={len(val_ds)}")

    # Test sets: two layouts supported:
    #   (A) compact_atlas_eval_sets/set1..setN  — each subdir has a test/ subdir
    #   (B) compact_atlas_lp_eval/test_fold1..N — each subdir IS a CompactDataset (has compact_index.pkl)
    def _is_compact_dataset(p):
        return (p / "compact_index.pkl").is_file()

    subdirs = sorted(d for d in Path(args.test_data_path).iterdir() if d.is_dir())
    # Layout A: subdirs with test/ inside
    layout_a = [d for d in subdirs if (d / "test").is_dir()]
    # Layout B: subdirs that are themselves CompactDatasets (exclude train/val — used for probe fitting)
    layout_b = [d for d in subdirs if _is_compact_dataset(d) and not (d / "test").is_dir()
                and d.name not in ("train", "val")]

    if layout_a:
        test_set_dirs = layout_a
        test_paths = [d / "test" for d in test_set_dirs]
        test_names = [d.name for d in test_set_dirs]
    elif layout_b:
        test_set_dirs = layout_b
        test_paths = layout_b
        test_names = [d.name for d in layout_b]
    else:
        # Fallback: test_data_path itself has a test/ subdir
        test_set_dirs = [Path(args.test_data_path)]
        test_paths = [Path(args.test_data_path) / "test"]
        test_names = [Path(args.test_data_path).name]
    log(f"Test sets: {test_names}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # Build test loaders (one per eval set)
    test_loaders = []
    for name, path in zip(test_names, test_paths):
        tds = CompactDataset(str(path), include_labels=True,
                             gpu_resample=True, atlas_depth=PROBE_DEPTH)
        test_loaders.append((name, DataLoader(tds, batch_size=args.batch_size, shuffle=False,
                                              num_workers=args.num_workers, pin_memory=True)))
    log(f"Test samples per set: { {n: len(dl.dataset) for n, dl in test_loaders} }")

    all_results = {}
    run_modes = ["linear", "mlp"] if args.mode == "all" else [args.mode]

    # ---- Frozen probe modes (linear / mlp) ---- #
    if "linear" in run_modes or "mlp" in run_modes:
        # Extract embeddings once (frozen backbone)
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

        emb_dir = os.path.join(output_dir, "embeddings")
        os.makedirs(emb_dir, exist_ok=True)

        # Check if all embeddings are already cached
        test_set_names = [n for n, _ in test_loaders]
        cached_files = (
            [os.path.join(emb_dir, "train_emb.npz"), os.path.join(emb_dir, "val_emb.npz")]
            + [os.path.join(emb_dir, f"test_{n}_emb.npz") for n in test_set_names]
        )
        all_cached = all(os.path.exists(f) for f in cached_files)

        if all_cached:
            log("Loading cached embeddings (skipping extraction)...")
            t0 = time.time()
            _tr = np.load(os.path.join(emb_dir, "train_emb.npz"), allow_pickle=True)
            train_emb    = torch.from_numpy(_tr["embeddings"])
            train_labels = torch.from_numpy(_tr["labels"])
            _vl = np.load(os.path.join(emb_dir, "val_emb.npz"), allow_pickle=True)
            val_emb    = torch.from_numpy(_vl["embeddings"])
            val_labels = torch.from_numpy(_vl["labels"])
            test_embs = {}
            for set_name in test_set_names:
                _t = np.load(os.path.join(emb_dir, f"test_{set_name}_emb.npz"), allow_pickle=True)
                test_embs[set_name] = (torch.from_numpy(_t["embeddings"]), torch.from_numpy(_t["labels"]))
            log(f"Cached embeddings loaded in {time.time()-t0:.1f}s")
        else:
            log("Extracting embeddings (frozen backbone)...")
            t0 = time.time()
            train_emb, train_labels, train_coords = extract_embeddings(backbone, train_loader, device)
            val_emb,   val_labels,   val_coords  = extract_embeddings(backbone, val_loader,   device)

            _save_kw = lambda e, l, c: dict(embeddings=e.numpy(), labels=l.numpy(),
                                             **({"coords": c.numpy()} if c is not None else {}))
            np.savez(os.path.join(emb_dir, "train_emb.npz"), **_save_kw(train_emb, train_labels, train_coords))
            np.savez(os.path.join(emb_dir, "val_emb.npz"), **_save_kw(val_emb, val_labels, val_coords))
            log(f"Saved backbone embeddings: train={train_emb.shape}, val={val_emb.shape}"
                f"{', with coords' if train_coords is not None else ''}")

            test_embs = {}
            for set_name, tloader in test_loaders:
                t_emb, t_lbl, t_coords = extract_embeddings(backbone, tloader, device)
                test_embs[set_name] = (t_emb, t_lbl)
                np.savez(os.path.join(emb_dir, f"test_{set_name}_emb.npz"),
                         **_save_kw(t_emb, t_lbl, t_coords))
                log(f"Saved test embeddings [{set_name}]: {t_emb.shape}")

            log(f"All embeddings extracted in {time.time()-t0:.1f}s")

        # PCA on val
        log("Generating PCA plots...")
        pca_stats = plot_pca_2d_3d(val_emb, val_labels, output_dir,
                                   title_prefix=f"{args.backbone} SSL")
        wandb_log_image(os.path.join(output_dir, "pca_2d.png"), "pca/ssl_2d")
        wandb_log_image(os.path.join(output_dir, "pca_3d.png"), "pca/ssl_3d")
        if wandb is not None and wandb.run is not None:
            wandb.log({"pca/ssl_pc1": pca_stats["explained_variance_top3"][0],
                        "pca/ssl_pc2": pca_stats["explained_variance_top3"][1],
                        "pca/ssl_pc3": pca_stats["explained_variance_top3"][2]})

        if "linear" in run_modes:
            log("Training linear probe...")
            head = LinearHead(backbone.hidden_dim, num_classes)
            # Use first test set for head selection (val_acc), then eval all sets
            first_test_emb, first_test_lbl = list(test_embs.values())[0]
            results = train_probe(
                train_emb, train_labels, val_emb, val_labels,
                first_test_emb, first_test_lbl,
                head, device, epochs=args.probe_epochs, lr=args.probe_lr,
                mode_name="linear", output_dir=output_dir,
            )
            # Evaluate on ALL eval sets
            head.eval()
            per_set_accs = {}
            per_set_bal_accs = {}
            for set_name, (t_emb, t_lbl) in test_embs.items():
                with torch.no_grad():
                    t_logits = head(t_emb.to(device))
                    t_preds = t_logits.argmax(dim=1).cpu().numpy()
                t_lbl_np = t_lbl.numpy()
                per_set_accs[set_name]     = accuracy_score(t_lbl_np, t_preds)
                per_set_bal_accs[set_name] = balanced_accuracy_score(t_lbl_np, t_preds)
                np.savez(os.path.join(emb_dir, f"test_{set_name}_linear_preds.npz"),
                         preds=t_preds, labels=t_lbl_np)
                log(f"  Linear [{set_name}]: acc={per_set_accs[set_name]*100:.2f}%  "
                    f"bal_acc={per_set_bal_accs[set_name]*100:.2f}%")
            results["per_set_acc"]     = per_set_accs
            results["per_set_bal_acc"] = per_set_bal_accs
            # Mean±std computed only over test_fold* sets (excludes 'test' and any non-fold sets)
            fold_accs     = [v for k, v in per_set_accs.items()     if k.startswith("test_fold")]
            fold_bal_accs = [v for k, v in per_set_bal_accs.items() if k.startswith("test_fold")]
            results["mean_test_acc"]     = float(np.mean(fold_accs))     if fold_accs     else float(np.mean(list(per_set_accs.values())))
            results["std_test_acc"]      = float(np.std(fold_accs))      if fold_accs     else float(np.std(list(per_set_accs.values())))
            results["mean_test_bal_acc"] = float(np.mean(fold_bal_accs)) if fold_bal_accs else float(np.mean(list(per_set_bal_accs.values())))
            results["std_test_bal_acc"]  = float(np.std(fold_bal_accs))  if fold_bal_accs else float(np.std(list(per_set_bal_accs.values())))
            all_results["linear"] = results
            log(f"Linear MEAN (folds): acc={results['mean_test_acc']*100:.2f}%±{results['std_test_acc']*100:.2f}%  "
                f"bal_acc={results['mean_test_bal_acc']*100:.2f}%±{results['std_test_bal_acc']*100:.2f}%  "
                f"val={results['val_acc']*100:.2f}%")
            # Confusion matrix from first eval set (representative)
            first_set = list(test_embs.keys())[0]
            plot_confusion_matrix(results['test_labels'], results['test_preds'],
                                  output_dir,
                                  title_prefix=f"{args.backbone} Linear [{first_set}]")
            wandb_log_image(os.path.join(output_dir, "confusion_matrix.png"), "confusion/linear")
            # Per-class bar chart with error bars across all eval sets
            _pset_preds  = {sn: np.load(os.path.join(emb_dir, f"test_{sn}_linear_preds.npz"))["preds"]
                            for sn in test_embs}
            _pset_labels = {sn: np.load(os.path.join(emb_dir, f"test_{sn}_linear_preds.npz"))["labels"]
                            for sn in test_embs}
            bar_path = plot_per_class_bar(_pset_preds, _pset_labels, output_dir,
                                          id_to_name, title_prefix=args.backbone,
                                          mode_name="linear")
            wandb_log_image(bar_path, "per_class/linear_bar")
            if wandb is not None and wandb.run is not None:
                wandb.log({"linear/mean_test_acc": results["mean_test_acc"],
                            "linear/mean_test_bal_acc": results["mean_test_bal_acc"],
                            "linear/val_acc": results["val_acc"],
                            **{f"linear/test_acc_{k}": v for k, v in per_set_accs.items()},
                            **{f"linear/test_bal_acc_{k}": v for k, v in per_set_bal_accs.items()}})
            # Save val predictions + linear projection embeddings
            with torch.no_grad():
                linear_proj = head(val_emb.to(device)).cpu()
            val_preds_np = linear_proj.argmax(dim=1).numpy()
            np.savez(os.path.join(emb_dir, "val_linear_preds.npz"),
                     preds=val_preds_np, labels=val_labels.numpy())
            np.savez(os.path.join(emb_dir, "val_linear_proj.npz"),
                     embeddings=linear_proj.numpy(), labels=val_labels.numpy())
            log(f"PCA of linear probe projection ({num_classes}-dim logits):")
            pca_lp = plot_pca_2d_3d(linear_proj, val_labels, output_dir,
                                     title_prefix=f"{args.backbone} Linear Proj")
            os.rename(os.path.join(output_dir, "pca_2d.png"),
                      os.path.join(output_dir, "pca_2d_linear_proj.png"))
            os.rename(os.path.join(output_dir, "pca_3d.png"),
                      os.path.join(output_dir, "pca_3d_linear_proj.png"))
            wandb_log_image(os.path.join(output_dir, "pca_3d_linear_proj.png"), "pca/linear_proj_3d")
            if wandb is not None and wandb.run is not None:
                wandb.log({"pca/linear_proj_pc1": pca_lp["explained_variance_top3"][0],
                            "pca/linear_proj_pc2": pca_lp["explained_variance_top3"][1],
                            "pca/linear_proj_pc3": pca_lp["explained_variance_top3"][2]})

        if "mlp" in run_modes:
            log("Training MLP probe...")
            head = MLPHead(backbone.hidden_dim, num_classes)
            first_test_emb, first_test_lbl = list(test_embs.values())[0]
            results = train_probe(
                train_emb, train_labels, val_emb, val_labels,
                first_test_emb, first_test_lbl,
                head, device, epochs=args.probe_epochs, lr=args.probe_lr,
                mode_name="mlp", output_dir=output_dir,
            )
            head.eval()
            per_set_accs = {}
            per_set_bal_accs = {}
            for set_name, (t_emb, t_lbl) in test_embs.items():
                with torch.no_grad():
                    t_logits = head(t_emb.to(device))
                    t_preds  = t_logits.argmax(dim=1).cpu().numpy()
                t_lbl_np = t_lbl.numpy()
                per_set_accs[set_name]     = accuracy_score(t_lbl_np, t_preds)
                per_set_bal_accs[set_name] = balanced_accuracy_score(t_lbl_np, t_preds)
                np.savez(os.path.join(emb_dir, f"test_{set_name}_mlp_preds.npz"),
                         preds=t_preds, labels=t_lbl_np)
                log(f"  MLP [{set_name}]: acc={per_set_accs[set_name]*100:.2f}%  "
                    f"bal_acc={per_set_bal_accs[set_name]*100:.2f}%")
            results["per_set_acc"]     = per_set_accs
            results["per_set_bal_acc"] = per_set_bal_accs
            # Mean±std computed only over test_fold* sets (excludes 'test' and any non-fold sets)
            fold_accs     = [v for k, v in per_set_accs.items()     if k.startswith("test_fold")]
            fold_bal_accs = [v for k, v in per_set_bal_accs.items() if k.startswith("test_fold")]
            results["mean_test_acc"]     = float(np.mean(fold_accs))     if fold_accs     else float(np.mean(list(per_set_accs.values())))
            results["std_test_acc"]      = float(np.std(fold_accs))      if fold_accs     else float(np.std(list(per_set_accs.values())))
            results["mean_test_bal_acc"] = float(np.mean(fold_bal_accs)) if fold_bal_accs else float(np.mean(list(per_set_bal_accs.values())))
            results["std_test_bal_acc"]  = float(np.std(fold_bal_accs))  if fold_bal_accs else float(np.std(list(per_set_bal_accs.values())))
            all_results["mlp"] = results
            log(f"MLP MEAN (folds): acc={results['mean_test_acc']*100:.2f}%±{results['std_test_acc']*100:.2f}%  "
                f"bal_acc={results['mean_test_bal_acc']*100:.2f}%±{results['std_test_bal_acc']*100:.2f}%  "
                f"val={results['val_acc']*100:.2f}%")
            first_set = list(test_embs.keys())[0]
            plot_confusion_matrix(results['test_labels'], results['test_preds'],
                                  output_dir, title_prefix=f"{args.backbone} MLP [{first_set}]")
            os.rename(os.path.join(output_dir, "confusion_matrix.png"),
                      os.path.join(output_dir, "confusion_matrix_mlp.png"))
            wandb_log_image(os.path.join(output_dir, "confusion_matrix_mlp.png"), "confusion/mlp")
            _pset_preds  = {sn: np.load(os.path.join(emb_dir, f"test_{sn}_mlp_preds.npz"))["preds"]
                            for sn in test_embs}
            _pset_labels = {sn: np.load(os.path.join(emb_dir, f"test_{sn}_mlp_preds.npz"))["labels"]
                            for sn in test_embs}
            bar_path = plot_per_class_bar(_pset_preds, _pset_labels, output_dir,
                                          id_to_name, title_prefix=args.backbone,
                                          mode_name="mlp")
            wandb_log_image(bar_path, "per_class/mlp_bar")
            if wandb is not None and wandb.run is not None:
                wandb.log({"mlp/mean_test_acc": results["mean_test_acc"],
                            "mlp/mean_test_bal_acc": results["mean_test_bal_acc"],
                            "mlp/val_acc": results["val_acc"],
                            **{f"mlp/test_acc_{k}": v for k, v in per_set_accs.items()},
                            **{f"mlp/test_bal_acc_{k}": v for k, v in per_set_bal_accs.items()}})
            # PCA of MLP intermediate projection (128-dim) + save .npz
            head.eval()
            with torch.no_grad():
                mlp_proj = head.project(val_emb.to(device)).cpu()
            with torch.no_grad():
                val_mlp_logits = head(val_emb.to(device))
            val_mlp_preds_np = val_mlp_logits.argmax(dim=1).cpu().numpy()
            np.savez(os.path.join(emb_dir, "val_mlp_preds.npz"),
                     preds=val_mlp_preds_np, labels=val_labels.numpy())
            np.savez(os.path.join(emb_dir, "val_mlp_proj.npz"),
                     embeddings=mlp_proj.numpy(), labels=val_labels.numpy())
            log("PCA of MLP probe projection (128-dim intermediate):")
            pca_mp = plot_pca_2d_3d(mlp_proj, val_labels, output_dir,
                                     title_prefix=f"{args.backbone} MLP Proj (128d)")
            os.rename(os.path.join(output_dir, "pca_2d.png"),
                      os.path.join(output_dir, "pca_2d_mlp_proj.png"))
            os.rename(os.path.join(output_dir, "pca_3d.png"),
                      os.path.join(output_dir, "pca_3d_mlp_proj.png"))
            wandb_log_image(os.path.join(output_dir, "pca_3d_mlp_proj.png"), "pca/mlp_proj_3d")
            if wandb is not None and wandb.run is not None:
                wandb.log({"pca/mlp_proj_pc1": pca_mp["explained_variance_top3"][0],
                            "pca/mlp_proj_pc2": pca_mp["explained_variance_top3"][1],
                            "pca/mlp_proj_pc3": pca_mp["explained_variance_top3"][2]})

    # ---- Summary ---- #
    log("\n========== RESULTS SUMMARY ==========")
    log(f"Random baseline: {100/num_classes:.2f}% (depth={PROBE_DEPTH}, {num_classes} classes)")
    for mode_name, res in all_results.items():
        mean_bal = res.get("mean_test_bal_acc", res.get("test_acc", 0))
        std_bal  = res.get("std_test_bal_acc", 0.0)
        mean_acc = res.get("mean_test_acc", res.get("test_acc", 0))
        std_acc  = res.get("std_test_acc", 0.0)
        log(f"  {mode_name:10s}: bal_acc={mean_bal*100:.2f}%±{std_bal*100:.2f}%  "
            f"acc={mean_acc*100:.2f}%±{std_acc*100:.2f}%  val_acc={res['val_acc']*100:.2f}%")
        if "per_set_bal_acc" in res:
            for sn, ba in res["per_set_bal_acc"].items():
                log(f"    [{sn}] bal_acc={ba*100:.2f}%  acc={res['per_set_acc'][sn]*100:.2f}%")

    # Print best classification report
    best_mode = max(all_results, key=lambda k: all_results[k].get("mean_test_bal_acc",
                                                                    all_results[k].get("test_acc", 0)))
    best_res = all_results[best_mode]
    report = classification_report(
        best_res['test_labels'], best_res['test_preds'],
        labels=list(range(num_classes)),
        target_names=[id_to_name.get(i, f"C{i}") for i in range(num_classes)],
        digits=3,
        zero_division=0,
    )
    log(f"\nBest mode: {best_mode}")
    log(f"Classification Report:\n{report}")

    summary = {
        "backbone": args.backbone,
        "checkpoint": args.checkpoint,
        "ssl_epoch": ckpt.get("epoch", None) if ckpt else None,
        "ssl_val_loss": ckpt.get("val_loss", None) if ckpt else None,
        "probe_depth": PROBE_DEPTH,
        "num_classes": num_classes,
        "random_baseline": 1.0 / num_classes,
        "hidden_dim": backbone.hidden_dim,
        "results": {k: {
            "val_acc": v["val_acc"],
            "mean_test_acc": v.get("mean_test_acc", v.get("test_acc")),
            "mean_test_bal_acc": v.get("mean_test_bal_acc"),
            "per_set_acc": v.get("per_set_acc"),
            "per_set_bal_acc": v.get("per_set_bal_acc"),
        } for k, v in all_results.items()},
    }

    with open(os.path.join(output_dir, "eval_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    log(f"\nResults saved to {output_dir}")

    if wandb is not None and wandb.run is not None:
        wandb.log({"summary": summary})
        wandb.finish()


if __name__ == "__main__":
    main()
