#!/usr/bin/env python3
"""End-to-end finetune evaluation for SSL-pretrained backbones.

Modes:
  ft2   — Unfreeze last 2 transformer layers + MLP head
  full  — Unfreeze entire backbone (lower LR) + MLP head
  all   — Run both ft2 and full

Train/val: compact_atlas_25k  |  Test: compact_atlas_eval_sets (set1..set5)
Probe depth: 9 (105 effective classes)

Outputs per run (in output_dir/):
  embeddings/  — post-finetune backbone .npz + prediction .npz per split/set
  per_class_bar_{ft2,full}.png  — precision/recall/F1 per class, mean±std over 5 sets
  pca_*.png    — 2D/3D PCA of post-finetune backbone embeddings (val)
  confusion_matrix*.png
  eval_summary.json

Usage:
    python eval_finetune_probe.py --backbone whisper_distill --config ... --checkpoint ...
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, classification_report,
    confusion_matrix, precision_recall_fscore_support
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


PROBE_DEPTH = 9  # Allen atlas depth (105 effective classes)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wandb_log_image(path, key):
    if wandb is not None and wandb.run is not None and os.path.exists(path):
        wandb.log({key: wandb.Image(path)})


# ===================== Classifier Head ===================== #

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


class FineTuneModel(nn.Module):
    def __init__(self, backbone, hidden_dim, num_classes):
        super().__init__()
        self.backbone = backbone
        self.head = MLPHead(hidden_dim, num_classes)

    def forward(self, input_values):
        emb = self.backbone.encode(input_values)
        return self.head(emb)


# ===================== Embedding Extraction ===================== #

@torch.no_grad()
def extract_embeddings(backbone, dataloader, device, max_samples=None):
    backbone.eval()
    all_emb, all_labels = [], []
    n = 0
    for batch in dataloader:
        if not (isinstance(batch, (list, tuple)) and len(batch) >= 2):
            continue
        waveforms, labels = batch[0], batch[1]
        waveforms = waveforms.float().to(device, non_blocking=True)
        waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
        emb = backbone.encode(waveforms)
        all_emb.append(emb.cpu())
        all_labels.append(labels if torch.is_tensor(labels) else torch.tensor(labels))
        n += emb.shape[0]
        if max_samples and n >= max_samples:
            break
    all_emb = torch.cat(all_emb, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    if max_samples:
        all_emb, all_labels = all_emb[:max_samples], all_labels[:max_samples]
    return all_emb, all_labels


# ===================== Unfreeze helpers ===================== #

def unfreeze_top_k_layers(backbone, k):
    """Freeze all params then unfreeze the top-k transformer layers."""
    for p in backbone.parameters():
        p.requires_grad_(False)
    if k == 0:
        return 0

    encoder_layers = None
    if hasattr(backbone, 'student'):
        s = backbone.student
        # whisper_distill: WhisperEncoder stores layers directly at student.layers
        if hasattr(s, 'layers'):
            encoder_layers = s.layers
        # data2vec / other: student.encoder.layers
        elif hasattr(s, 'encoder') and hasattr(s.encoder, 'layers'):
            encoder_layers = s.encoder.layers
    elif hasattr(backbone, 'model'):
        m = backbone.model
        if hasattr(m, 'wav2vec2') and hasattr(m.wav2vec2, 'encoder'):
            encoder_layers = m.wav2vec2.encoder.layers
        elif hasattr(m, 'encoder') and hasattr(m.encoder, 'layers'):
            encoder_layers = m.encoder.layers

    if encoder_layers is None:
        log("  WARNING: encoder layers not found — unfreezing entire backbone")
        for p in backbone.parameters():
            p.requires_grad_(True)
        return sum(p.numel() for p in backbone.parameters())

    for layer in list(encoder_layers)[-k:]:
        for p in layer.parameters():
            p.requires_grad_(True)

    unfrozen = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    total = sum(p.numel() for p in backbone.parameters())
    log(f"  Unfroze last {k}/{len(encoder_layers)} layers: "
        f"{unfrozen:,}/{total:,} params ({100*unfrozen/total:.1f}%)")
    return unfrozen


def unfreeze_full(backbone, lr_scale=1.0):
    """Unfreeze entire backbone."""
    for p in backbone.parameters():
        p.requires_grad_(True)
    total = sum(p.numel() for p in backbone.parameters())
    log(f"  Full unfreeze: {total:,} params trainable")
    return total


# ===================== Finetune Training ===================== #

def finetune_train(backbone, train_loader, val_loader, device,
                   num_classes, lr_head, lr_backbone,
                   epochs, weight_decay, output_dir, mode_name):
    """Train FineTuneModel end-to-end. Returns best model state + val_acc."""
    model = FineTuneModel(backbone, backbone.hidden_dim, num_classes).to(device)

    backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params,     "lr": lr_head},
    ], weight_decay=weight_decay)

    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        epoch_loss, correct, total = 0.0, 0, 0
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
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        scheduler.step()
        train_acc = correct / total

        # Val
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                waveforms, labels = batch[0], batch[1]
                waveforms = waveforms.float().to(device, non_blocking=True)
                waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                labels = labels.long().to(device)
                preds = model(waveforms).argmax(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / val_total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            log(f"  [{mode_name}] ep {epoch+1}/{epochs}: "
                f"loss={epoch_loss/len(train_loader):.4f} "
                f"train={train_acc*100:.2f}% val={val_acc*100:.2f}% "
                f"(best={best_val_acc*100:.2f}%)")

    # Load best
    model.load_state_dict(best_model_state)

    # Save checkpoint
    if output_dir:
        ckpt_path = os.path.join(output_dir, f"best_{mode_name}_checkpoint.pt")
        torch.save({"model_state_dict": best_model_state, "val_acc": best_val_acc,
                    "num_classes": num_classes, "hidden_dim": backbone.hidden_dim}, ckpt_path)
        log(f"  Saved best {mode_name} checkpoint to {ckpt_path}")

    return model, best_val_acc


# ===================== Evaluation on test sets ===================== #

def eval_on_test_sets(model, backbone, test_loaders, device, emb_dir, mode_name):
    """Evaluate finetuned model on all eval sets. Save preds + post-ft embeddings."""
    model.eval()
    backbone.eval()

    per_set_accs, per_set_bal_accs = {}, {}
    first_preds, first_labels = None, None

    for set_name, tloader in test_loaders:
        all_preds, all_labels, all_emb = [], [], []
        with torch.no_grad():
            for batch in tloader:
                waveforms, labels = batch[0], batch[1]
                waveforms = waveforms.float().to(device, non_blocking=True)
                waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
                emb = backbone.encode(waveforms)
                logits = model.head(emb)
                preds = logits.argmax(1)
                all_preds.append(preds.cpu().numpy())
                all_emb.append(emb.cpu().numpy())
                all_labels.append(labels.numpy() if torch.is_tensor(labels)
                                   else np.array(labels))

        preds_np  = np.concatenate(all_preds)
        labels_np = np.concatenate(all_labels)
        emb_np    = np.concatenate(all_emb)

        per_set_accs[set_name]     = accuracy_score(labels_np, preds_np)
        per_set_bal_accs[set_name] = balanced_accuracy_score(labels_np, preds_np)

        np.savez(os.path.join(emb_dir, f"test_{set_name}_{mode_name}_emb.npz"),
                 embeddings=emb_np, labels=labels_np)
        np.savez(os.path.join(emb_dir, f"test_{set_name}_{mode_name}_preds.npz"),
                 preds=preds_np, labels=labels_np)

        log(f"  [{mode_name}] {set_name}: acc={per_set_accs[set_name]*100:.2f}%  "
            f"bal_acc={per_set_bal_accs[set_name]*100:.2f}%")

        if first_preds is None:
            first_preds, first_labels = preds_np, labels_np

    return per_set_accs, per_set_bal_accs, first_preds, first_labels


# ===================== Visualization ===================== #

def plot_pca_2d_3d(embeddings, labels, save_dir, title_prefix=""):
    emb_np = embeddings.numpy() if torch.is_tensor(embeddings) else np.array(embeddings)
    lab_np = labels.numpy() if torch.is_tensor(labels) else np.array(labels)

    std_per_dim = np.std(emb_np, axis=0)
    log(f"  Embedding stats: mean_std={np.mean(std_per_dim):.6f}, "
        f"eff_rank={np.sum(std_per_dim > 1e-6)}/{emb_np.shape[1]}")

    pca = PCA(n_components=min(50, emb_np.shape[1]))
    emb_pca = pca.fit_transform(emb_np)
    top_k = min(10, len(pca.explained_variance_ratio_))
    log(f"  PCA top{top_k}={sum(pca.explained_variance_ratio_[:top_k])*100:.1f}%")

    unique_labels = np.unique(lab_np)
    cmap = plt.cm.get_cmap('tab20', max(len(unique_labels), 20))

    # 2D
    fig, ax = plt.subplots(figsize=(12, 9))
    for i, lid in enumerate(sorted(unique_labels)):
        mask = lab_np == lid
        ax.scatter(emb_pca[mask, 0], emb_pca[mask, 1], c=[cmap(i)],
                   label=f"C{int(lid)} (n={mask.sum()})", alpha=0.5, s=15)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title(f'{title_prefix} 2D PCA ({len(emb_np)} samples)')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "pca_2d.png"), dpi=150, bbox_inches='tight')
    plt.close()

    # 3D
    fig = plt.figure(figsize=(14, 10))
    ax3d = fig.add_subplot(111, projection='3d')
    for i, lid in enumerate(sorted(unique_labels)):
        mask = lab_np == lid
        ax3d.scatter(emb_pca[mask, 0], emb_pca[mask, 1], emb_pca[mask, 2],
                     c=[cmap(i)], alpha=0.5, s=15)
    ax3d.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax3d.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax3d.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)')
    ax3d.set_title(f'{title_prefix} 3D PCA')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "pca_3d.png"), dpi=150, bbox_inches='tight')
    plt.close()

    return {"explained_variance_top3": pca.explained_variance_ratio_[:3].tolist(),
            "effective_rank": int(np.sum(std_per_dim > 1e-6))}


def plot_confusion_matrix(labels, preds, save_dir, title_prefix=""):
    unique = sorted(np.unique(np.concatenate([labels, preds])))
    names = [f"C{int(l)}" for l in unique]
    cm = confusion_matrix(labels, preds, labels=unique)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=names,
                yticklabels=names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'{title_prefix} Confusion Matrix')
    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def plot_per_class_bar(per_set_preds, per_set_labels, save_dir,
                       id_to_name, title_prefix="", mode_name="ft2"):
    set_names = list(per_set_preds.keys())
    all_labels = np.concatenate(list(per_set_labels.values()))
    classes = sorted(np.unique(all_labels).astype(int))
    n_cls = len(classes)

    prec_all, rec_all, f1_all = [], [], []
    for sn in set_names:
        p, r, f, _ = precision_recall_fscore_support(
            per_set_labels[sn], per_set_preds[sn],
            labels=classes, zero_division=0, average=None)
        prec_all.append(p); rec_all.append(r); f1_all.append(f)

    prec_all, rec_all, f1_all = np.array(prec_all), np.array(rec_all), np.array(f1_all)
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
    ax.set_title(f'{title_prefix} Per-Class Metrics [{mode_name}] '
                 f'(mean ± std over {len(set_names)} eval sets)')
    ax.legend(loc='upper right')
    ax.axhline(1.0 / n_cls, color='red', linestyle='--', linewidth=0.8)
    plt.tight_layout()
    fname = os.path.join(save_dir, f"per_class_bar_{mode_name}.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    log(f"  Saved per-class bar chart: {fname}")
    return fname


# ===================== Main ===================== #

def main():
    parser = argparse.ArgumentParser(description="Finetune probe evaluation for SSL backbones")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)

    DEFAULT_TRAIN = str(Path("/scratch") / os.environ.get("USER", "user") /
                        "LFP2Vec/repo/blind_localization/data/atlas_data/compact_atlas_25k")
    DEFAULT_TEST  = str(Path("/scratch") / os.environ.get("USER", "user") /
                        "LFP2Vec/repo/blind_localization/data/atlas_data/compact_atlas_eval_sets")
    parser.add_argument("--train_data_path", type=str, default=DEFAULT_TRAIN)
    parser.add_argument("--test_data_path",  type=str, default=DEFAULT_TEST)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--mode", type=str, default="ft2",
                        choices=["ft2", "full", "all"],
                        help="ft2=last 2 layers, full=entire backbone, all=both")

    # ft2 mode LRs
    parser.add_argument("--ft2_lr_head",     type=float, default=1e-3)
    parser.add_argument("--ft2_lr_backbone", type=float, default=1e-5)
    # full mode LR (same for backbone + head but lower)
    parser.add_argument("--full_lr_head",     type=float, default=5e-4)
    parser.add_argument("--full_lr_backbone", type=float, default=1e-6)

    parser.add_argument("--finetune_epochs", type=int, default=30)
    parser.add_argument("--weight_decay",    type=float, default=1e-4)
    parser.add_argument("--batch_size",      type=int, default=16)
    parser.add_argument("--num_workers",     type=int, default=4)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["backbone"] = args.backbone

    output_dir = args.output_dir or \
        f"/scratch/{os.environ.get('USER', 'user')}/ray_results/eval_ft/{args.backbone}_{args.mode}"
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | Mode: {args.mode}")
    log(f"Train/val: {args.train_data_path}")
    log(f"Test:      {args.test_data_path}")

    if wandb is not None:
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "lfp2vec_eval"),
            entity=os.environ.get("WANDB_ENTITY", None),
            group=f"eval_ft_{args.backbone}",
            name=f"eval_ft_{args.backbone}_{args.mode}",
            config={**config, "mode": args.mode, "finetune_epochs": args.finetune_epochs,
                    "probe_depth": PROBE_DEPTH},
        )

    # Resolve num_classes from metadata
    import pickle as _pickle
    with open(os.path.join(args.train_data_path, "metadata.pkl"), "rb") as _f:
        _meta = _pickle.load(_f)
    # Use max label ID + 1 to avoid CUDA assert when label IDs are non-contiguous
    # (e.g. 'dhc' = ID 105 exists in effective_label_maps but effective_num_classes_by_depth=105)
    _eff_maps = _meta.get("effective_label_maps_by_depth", {}).get(PROBE_DEPTH)
    if _eff_maps:
        num_classes = max(_eff_maps.values()) + 1
    else:
        num_classes = _meta.get("effective_num_classes_by_depth", {}).get(PROBE_DEPTH)
        if num_classes is None:
            num_classes = _meta.get("num_classes_by_depth", {}).get(PROBE_DEPTH, 106)
    id_to_name = _meta.get("effective_id_to_name_by_depth", {}).get(PROBE_DEPTH, {})
    log(f"Probe depth={PROBE_DEPTH}, num_classes={num_classes}")

    from blind_localization.data.lazyloader_dataset import CompactDataset

    train_ds = CompactDataset(os.path.join(args.train_data_path, "train"),
                              include_labels=True, gpu_resample=True, atlas_depth=PROBE_DEPTH)
    val_ds   = CompactDataset(os.path.join(args.train_data_path, "val"),
                              include_labels=True, gpu_resample=True, atlas_depth=PROBE_DEPTH)
    log(f"Train={len(train_ds)}, val={len(val_ds)}")

    test_set_dirs = sorted(
        d for d in Path(args.test_data_path).iterdir()
        if d.is_dir() and (d / "test").is_dir()
    )
    if not test_set_dirs:
        test_set_dirs = [Path(args.test_data_path)]

    test_loaders = []
    for sd in test_set_dirs:
        tds = CompactDataset(str(sd / "test"), include_labels=True,
                             gpu_resample=True, atlas_depth=PROBE_DEPTH)
        test_loaders.append((sd.name, DataLoader(tds, batch_size=args.batch_size,
                                                  shuffle=False, num_workers=args.num_workers,
                                                  pin_memory=True)))
    log(f"Test sets: {[n for n, _ in test_loaders]}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    emb_dir = os.path.join(output_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)

    run_modes = ["ft2", "full"] if args.mode == "all" else [args.mode]
    all_results = {}

    for mode_name in run_modes:
        log(f"\n{'='*50}")
        log(f"Mode: {mode_name}")
        log(f"{'='*50}")

        # Reload backbone fresh for each mode
        backbone = get_backbone(args.backbone, config).to(device)
        ckpt = torch.load(args.checkpoint, map_location=device)
        backbone.load_state_dict(ckpt["backbone_state_dict"])
        log(f"Loaded checkpoint ep={ckpt.get('epoch','?')} val_loss={ckpt.get('val_loss','?')}")

        if mode_name == "ft2":
            unfreeze_top_k_layers(backbone, k=2)
            lr_head, lr_backbone = args.ft2_lr_head, args.ft2_lr_backbone
        else:  # full
            unfreeze_full(backbone)
            lr_head, lr_backbone = args.full_lr_head, args.full_lr_backbone

        log(f"  lr_head={lr_head}, lr_backbone={lr_backbone}, epochs={args.finetune_epochs}")

        model, best_val_acc = finetune_train(
            backbone, train_loader, val_loader, device,
            num_classes=num_classes,
            lr_head=lr_head, lr_backbone=lr_backbone,
            epochs=args.finetune_epochs,
            weight_decay=args.weight_decay,
            output_dir=output_dir,
            mode_name=mode_name,
        )
        log(f"  Best val_acc: {best_val_acc*100:.2f}%")

        # Evaluate on all test sets
        per_set_accs, per_set_bal_accs, first_preds, first_labels = eval_on_test_sets(
            model, backbone, test_loaders, device, emb_dir, mode_name
        )

        mean_acc     = float(np.mean(list(per_set_accs.values())))
        std_acc      = float(np.std(list(per_set_accs.values())))
        mean_bal_acc = float(np.mean(list(per_set_bal_accs.values())))
        std_bal_acc  = float(np.std(list(per_set_bal_accs.values())))
        log(f"  MEAN: acc={mean_acc*100:.2f}%±{std_acc*100:.2f}%  bal_acc={mean_bal_acc*100:.2f}%±{std_bal_acc*100:.2f}%")

        # Save val embeddings (post-finetune backbone)
        log("  Extracting post-finetune val embeddings...")
        val_emb, val_labels = extract_embeddings(backbone, val_loader, device)
        np.savez(os.path.join(emb_dir, f"val_{mode_name}_emb.npz"),
                 embeddings=val_emb.numpy(), labels=val_labels.numpy())

        # Val predictions
        model.eval()
        with torch.no_grad():
            val_logits = model.head(val_emb.to(device))
        val_preds_np = val_logits.argmax(1).cpu().numpy()
        np.savez(os.path.join(emb_dir, f"val_{mode_name}_preds.npz"),
                 preds=val_preds_np, labels=val_labels.numpy())

        # PCA
        log("  Generating PCA plots...")
        pca_stats = plot_pca_2d_3d(val_emb, val_labels, output_dir,
                                    title_prefix=f"{args.backbone} {mode_name}")
        os.rename(os.path.join(output_dir, "pca_2d.png"),
                  os.path.join(output_dir, f"pca_2d_{mode_name}.png"))
        os.rename(os.path.join(output_dir, "pca_3d.png"),
                  os.path.join(output_dir, f"pca_3d_{mode_name}.png"))
        wandb_log_image(os.path.join(output_dir, f"pca_2d_{mode_name}.png"), f"pca/{mode_name}_2d")
        wandb_log_image(os.path.join(output_dir, f"pca_3d_{mode_name}.png"), f"pca/{mode_name}_3d")

        # Confusion matrix (first set)
        first_set = list(per_set_accs.keys())[0]
        cm_path = plot_confusion_matrix(first_labels, first_preds, output_dir,
                                         title_prefix=f"{args.backbone} {mode_name} [{first_set}]")
        os.rename(cm_path, os.path.join(output_dir, f"confusion_matrix_{mode_name}.png"))
        wandb_log_image(os.path.join(output_dir, f"confusion_matrix_{mode_name}.png"),
                        f"confusion/{mode_name}")

        # Per-class bar chart
        _pset_preds  = {sn: np.load(os.path.join(emb_dir, f"test_{sn}_{mode_name}_preds.npz"))["preds"]
                        for sn, _ in test_loaders}
        _pset_labels = {sn: np.load(os.path.join(emb_dir, f"test_{sn}_{mode_name}_preds.npz"))["labels"]
                        for sn, _ in test_loaders}
        bar_path = plot_per_class_bar(_pset_preds, _pset_labels, output_dir,
                                       id_to_name, title_prefix=args.backbone,
                                       mode_name=mode_name)
        wandb_log_image(bar_path, f"per_class/{mode_name}_bar")

        if wandb is not None and wandb.run is not None:
            wandb.log({
                f"{mode_name}/mean_test_acc":     mean_acc,
                f"{mode_name}/std_test_acc":      std_acc,
                f"{mode_name}/mean_test_bal_acc": mean_bal_acc,
                f"{mode_name}/std_test_bal_acc":  std_bal_acc,
                f"{mode_name}/val_acc":           best_val_acc,
                f"{mode_name}/eff_rank":          pca_stats["effective_rank"],
                **{f"{mode_name}/test_acc_{k}":     v for k, v in per_set_accs.items()},
                **{f"{mode_name}/test_bal_acc_{k}": v for k, v in per_set_bal_accs.items()},
            })

        all_results[mode_name] = {
            "val_acc":           best_val_acc,
            "mean_test_acc":     mean_acc,
            "std_test_acc":      std_acc,
            "mean_test_bal_acc": mean_bal_acc,
            "std_test_bal_acc":  std_bal_acc,
            "per_set_acc":       per_set_accs,
            "per_set_bal_acc":   per_set_bal_accs,
        }

        # Free GPU memory before next mode
        del model, backbone
        torch.cuda.empty_cache()

    # ---- Summary ---- #
    log("\n========== RESULTS SUMMARY ==========")
    log(f"Random baseline: {100/num_classes:.2f}% (depth={PROBE_DEPTH}, {num_classes} classes)")
    for mode_name, res in all_results.items():
        log(f"  {mode_name:6s}: bal_acc={res['mean_test_bal_acc']*100:.2f}%±{res['std_test_bal_acc']*100:.2f}%  "
            f"acc={res['mean_test_acc']*100:.2f}%±{res['std_test_acc']*100:.2f}%  val_acc={res['val_acc']*100:.2f}%")
        for sn, ba in res["per_set_bal_acc"].items():
            log(f"    [{sn}] bal_acc={ba*100:.2f}%  acc={res['per_set_acc'][sn]*100:.2f}%")

    # Classification report for best mode
    best_mode = max(all_results, key=lambda k: all_results[k]["mean_test_bal_acc"])
    first_set_name = test_set_dirs[0].name
    best_preds  = np.load(os.path.join(emb_dir, f"test_{first_set_name}_{best_mode}_preds.npz"))["preds"]
    best_labels = np.load(os.path.join(emb_dir, f"test_{first_set_name}_{best_mode}_preds.npz"))["labels"]
    report = classification_report(
        best_labels, best_preds,
        labels=list(range(num_classes)),
        target_names=[id_to_name.get(i, f"C{i}") for i in range(num_classes)],
        digits=3, zero_division=0,
    )
    log(f"\nBest mode: {best_mode} [{first_set_name}]")
    log(f"Classification Report:\n{report}")

    summary = {
        "backbone":       args.backbone,
        "checkpoint":     args.checkpoint,
        "ssl_epoch":      ckpt.get("epoch"),
        "ssl_val_loss":   ckpt.get("val_loss"),
        "probe_depth":    PROBE_DEPTH,
        "num_classes":    num_classes,
        "random_baseline": 1.0 / num_classes,
        "results":        all_results,
    }
    with open(os.path.join(output_dir, "eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"\nResults saved to {output_dir}")

    if wandb is not None and wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
