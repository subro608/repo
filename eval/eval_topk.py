#!/usr/bin/env python3
"""Fast top-k evaluation of SSL checkpoints.

Extracts embeddings once, trains linear + MLP probes on cached GPU tensors,
reports top-1 through top-k accuracy. Finishes in minutes, not hours.

Usage:
    python eval_topk.py \
        --compact_data_path /path/to/compact_data \
        --ssl_checkpoint /path/to/checkpoint.pt \
        --output_dir /path/to/output \
        --atlas_depth 9 --top_k 5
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
from sklearn.metrics import balanced_accuracy_score, f1_score, classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
ALPHABRAIN_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(ALPHABRAIN_ROOT))

from backbones.whisper_distill_backbone import WhisperDistillBackbone
from backbones.wav2vec2_backbone import Wav2Vec2Backbone
from utils.preprocessing import preprocess_batch

try:
    import wandb
except ImportError:
    wandb = None

NUM_CLASSES = 13
REGION_ID_TO_NAME = {}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================== Top-K Metrics ===================== #

def topk_accuracy(logits, labels, k):
    """Compute top-k accuracy from logits tensor and labels tensor (both on same device)."""
    if k >= logits.shape[1]:
        return 1.0
    _, topk_preds = logits.topk(k, dim=1)
    correct = topk_preds.eq(labels.unsqueeze(1)).any(dim=1)
    return correct.float().mean().item()


def topk_balanced_accuracy(logits, labels, k):
    """Compute top-k balanced accuracy (macro-averaged per-class top-k recall)."""
    if k >= logits.shape[1]:
        return 1.0
    _, topk_preds = logits.topk(k, dim=1)
    correct = topk_preds.eq(labels.unsqueeze(1)).any(dim=1)

    labels_np = labels.cpu().numpy()
    correct_np = correct.cpu().numpy()
    classes = np.unique(labels_np)
    per_class_recall = []
    for c in classes:
        mask = labels_np == c
        if mask.sum() > 0:
            per_class_recall.append(correct_np[mask].mean())
    return float(np.mean(per_class_recall))


def compute_all_topk(logits, labels, max_k=5):
    """Compute top-1 through top-k accuracy and balanced accuracy."""
    results = {}
    for k in range(1, max_k + 1):
        results[f"top{k}_acc"] = topk_accuracy(logits, labels, k)
        results[f"top{k}_bal_acc"] = topk_balanced_accuracy(logits, labels, k)
    return results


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


# ===================== Embedding Extraction ===================== #

@torch.no_grad()
def extract_embeddings(backbone, dataloader, device):
    """Extract frozen embeddings with AMP. Filters label == -1."""
    backbone.eval()
    all_emb, all_labels = [], []

    for batch in dataloader:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            waveforms, labels = batch[0], batch[1]
        else:
            continue

        waveforms = waveforms.float().to(device, non_blocking=True)
        waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
        with torch.amp.autocast("cuda"):
            emb = backbone.encode(waveforms)
        emb = emb.float()

        if torch.is_tensor(labels):
            valid = labels >= 0
        else:
            labels = torch.tensor(labels)
            valid = labels >= 0

        if not valid.all():
            emb = emb[valid]
            labels = labels[valid]

        all_emb.append(emb.cpu())
        all_labels.append(labels)

    return torch.cat(all_emb, 0), torch.cat(all_labels, 0)


# ===================== Probe Training ===================== #

def train_probe(train_emb, train_labels, val_emb, val_labels,
                test_emb, test_labels, head, device,
                epochs=80, lr=1e-3, weight_decay=1e-4, mode_name="linear",
                top_k=5):
    """Train probe on cached embeddings, return top-k metrics."""
    head = head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(train_emb.to(device), train_labels.long().to(device))
    train_loader = DataLoader(train_ds, batch_size=1024, shuffle=True)

    val_emb_d = val_emb.to(device)
    val_labels_d = val_labels.long().to(device)

    best_val_bal_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        head.train()
        for emb_batch, label_batch in train_loader:
            optimizer.zero_grad()
            logits = head(emb_batch)
            loss = criterion(logits, label_batch)
            loss.backward()
            optimizer.step()
        scheduler.step()

        head.eval()
        with torch.no_grad():
            val_logits = head(val_emb_d)
            val_preds = val_logits.argmax(1).cpu().numpy()
            val_bal_acc = balanced_accuracy_score(val_labels.numpy(), val_preds)

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}

        if (epoch + 1) % 20 == 0 or epoch == 0:
            val_topk = compute_all_topk(val_logits, val_labels_d, top_k)
            topk_str = " ".join(f"top{k}={val_topk[f'top{k}_bal_acc']*100:.1f}%"
                                for k in range(1, top_k + 1))
            log(f"  [{mode_name}] ep {epoch+1}/{epochs}: {topk_str}")

    # Evaluate best model on all splits
    head.load_state_dict(best_state)
    head.eval()

    results = {"val_bal_acc": best_val_bal_acc}

    for split_name, emb, labels in [
        ("train", train_emb, train_labels),
        ("val", val_emb, val_labels),
        ("test", test_emb, test_labels),
    ]:
        with torch.no_grad():
            logits = head(emb.to(device))
            labels_d = labels.long().to(device)

        topk = compute_all_topk(logits, labels_d, top_k)
        preds = logits.argmax(1).cpu().numpy()
        labels_np = labels.numpy()

        for metric_name, value in topk.items():
            results[f"{split_name}_{metric_name}"] = value

        results[f"{split_name}_f1"] = f1_score(labels_np, preds, average='weighted')
        results[f"{split_name}_logits"] = logits.cpu()
        results[f"{split_name}_preds"] = preds
        results[f"{split_name}_labels"] = labels_np

    return results


# ===================== Main ===================== #

def main():
    parser = argparse.ArgumentParser(description="Fast top-k evaluation of SSL checkpoints")
    parser.add_argument("--compact_data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_id", type=str, default="openai/whisper-base")
    parser.add_argument("--backbone", type=str, default="whisper_distill",
                        choices=["whisper_distill", "wav2vec2"])
    parser.add_argument("--ssl_checkpoint", type=str, default=None)
    parser.add_argument("--atlas_depth", type=int, default=9)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--probe_epochs", type=int, default=80)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    # Build backbone
    backbone_config = {"pretrained_model": args.model_id, "rand_init": False}

    if args.backbone == "whisper_distill":
        backbone = WhisperDistillBackbone(backbone_config).to(device)
    else:
        backbone = Wav2Vec2Backbone(backbone_config).to(device)

    if args.ssl_checkpoint:
        log(f"Loading SSL checkpoint: {args.ssl_checkpoint}")
        ckpt = torch.load(args.ssl_checkpoint, map_location=device, weights_only=False)
        state_dict = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
        backbone.load_state_dict(state_dict, strict=False)
        log("SSL checkpoint loaded")
    else:
        log("No SSL checkpoint — using pretrained weights only")

    log(f"Backbone: {backbone.get_num_params(trainable_only=False):,} params, "
        f"hidden_dim={backbone.hidden_dim}")

    # Load data
    from blind_localization.data.lazyloader_dataset import CompactDataset

    global NUM_CLASSES, REGION_ID_TO_NAME

    ds_kwargs = dict(include_labels=True, verbose=True, gpu_resample=True,
                     atlas_depth=args.atlas_depth)
    train_ds = CompactDataset(os.path.join(args.compact_data_path, "train"), **ds_kwargs)
    val_ds = CompactDataset(os.path.join(args.compact_data_path, "val"), **ds_kwargs)
    test_ds = CompactDataset(os.path.join(args.compact_data_path, "test"), **ds_kwargs)
    log(f"Data: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    if args.atlas_depth is not None and train_ds._atlas_label_maps:
        label_map = train_ds.effective_label_map
        NUM_CLASSES = len(label_map)
        REGION_ID_TO_NAME = {v: k for k, v in label_map.items()}
        log(f"Atlas depth {args.atlas_depth}: {NUM_CLASSES} classes")

    # Extract embeddings once
    log("=" * 60)
    log("EXTRACTING EMBEDDINGS")
    log("=" * 60)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    ext_loader_train = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=True,
                                  prefetch_factor=4, persistent_workers=True)
    ext_loader_val = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True,
                                prefetch_factor=4, persistent_workers=True)
    ext_loader_test = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True,
                                 prefetch_factor=4, persistent_workers=True)

    t0 = time.time()
    train_emb, train_labels = extract_embeddings(backbone, ext_loader_train, device)
    val_emb, val_labels = extract_embeddings(backbone, ext_loader_val, device)
    test_emb, test_labels = extract_embeddings(backbone, ext_loader_test, device)
    log(f"Extracted in {time.time()-t0:.1f}s: train={train_emb.shape}, "
        f"val={val_emb.shape}, test={test_emb.shape}")

    del backbone
    torch.cuda.empty_cache()

    all_results = {}

    # Linear probe
    log("=" * 60)
    log("LINEAR PROBE")
    log("=" * 60)
    linear_head = LinearHead(train_emb.shape[1], NUM_CLASSES)
    results = train_probe(
        train_emb, train_labels, val_emb, val_labels, test_emb, test_labels,
        linear_head, device, epochs=args.probe_epochs, lr=args.probe_lr,
        mode_name="linear", top_k=args.top_k,
    )
    all_results["linear"] = results

    # Print results table
    log(f"\nLinear probe results (top-1 to top-{args.top_k}):")
    for split in ["val", "test"]:
        accs = " | ".join(f"top{k}={results[f'{split}_top{k}_bal_acc']*100:.2f}%"
                          for k in range(1, args.top_k + 1))
        log(f"  {split}: {accs} | f1={results[f'{split}_f1']*100:.2f}%")

    # MLP probe
    log("=" * 60)
    log("MLP PROBE")
    log("=" * 60)
    mlp_head = MLPHead(train_emb.shape[1], NUM_CLASSES)
    results = train_probe(
        train_emb, train_labels, val_emb, val_labels, test_emb, test_labels,
        mlp_head, device, epochs=args.probe_epochs, lr=args.probe_lr,
        mode_name="mlp", top_k=args.top_k,
    )
    all_results["mlp"] = results

    log(f"\nMLP probe results (top-1 to top-{args.top_k}):")
    for split in ["val", "test"]:
        accs = " | ".join(f"top{k}={results[f'{split}_top{k}_bal_acc']*100:.2f}%"
                          for k in range(1, args.top_k + 1))
        log(f"  {split}: {accs} | f1={results[f'{split}_f1']*100:.2f}%")

    # Summary table
    log("\n" + "=" * 60)
    log("SUMMARY")
    log("=" * 60)
    header = f"{'Mode':<10}"
    for k in range(1, args.top_k + 1):
        header += f" | {'top'+str(k)+' bal':>10}"
    header += f" | {'F1':>8}"
    log(header)
    log("-" * len(header))

    for mode_name, res in all_results.items():
        row = f"{mode_name:<10}"
        for k in range(1, args.top_k + 1):
            row += f" | {res[f'test_top{k}_bal_acc']*100:>9.2f}%"
        row += f" | {res['test_f1']*100:>7.2f}%"
        log(row)

    # Save results
    save_results = {}
    for mode_name, res in all_results.items():
        save_results[mode_name] = {
            k: v for k, v in res.items()
            if not isinstance(v, (torch.Tensor, np.ndarray))
        }
    results_path = os.path.join(args.output_dir, "topk_results.json")
    with open(results_path, "w") as f:
        json.dump(save_results, f, indent=2)
    log(f"\nResults saved to {results_path}")

    # Save per-class report for top-1
    for mode_name, res in all_results.items():
        report = classification_report(
            res["test_labels"], res["test_preds"],
            target_names=[REGION_ID_TO_NAME.get(i, f"C{i}") for i in range(NUM_CLASSES)],
            zero_division=0,
        )
        report_path = os.path.join(args.output_dir, f"report_{mode_name}.txt")
        with open(report_path, "w") as f:
            f.write(report)

    log("Done.")


if __name__ == "__main__":
    main()
