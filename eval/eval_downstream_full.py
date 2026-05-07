#!/usr/bin/env python3
"""Full downstream evaluation pipeline: XYZ regression + region classification.

End-to-end: loads checkpoint → extracts embeddings with coords → trains & evaluates:
  1. XYZ coordinate regression (Ridge + MLP) — R², Spearman ρ, euclidean error
  2. Allen brain region classification (linear probe) — balanced accuracy, per-class
  3. Error analysis — worst samples, per-region error stats, error histograms

Usage:
    python3 eval_downstream_full.py \
        --backbone wav2vec2 \
        --config configs/wav2vec2_quantizer_best_v3.yaml \
        --checkpoint /path/to/ssl_wav2vec2_best_valloss.pt \
        --results-dir /path/to/output/ \
        --label quant_v3_5k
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
import yaml

from scipy.stats import spearmanr
from sklearn.metrics import (
    r2_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.linear_model import Ridge

import nrrd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data.lazyloader_dataset import CompactDataset
from backbones import get_backbone
from utils.preprocessing import preprocess_batch

# ── Constants ──
LP_EVAL_DIR = os.path.expandvars("${REPO_ROOT}/${DATA_DIR}/atlas_data/eval")
PROBE_DEPTH = 9
AXIS_NAMES = ["AP", "DV", "ML"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ANNOTATION_PATH = os.path.expandvars("${REPO_ROOT}/data/allen_ccf/annotation_25.nrrd")
STRUCTURE_TREE_PATH = os.path.expandvars("${REPO_ROOT}/data/allen_ccf/structure_tree.json")


class AtlasLookup:
    """Direct CCF atlas lookup: coords (µm) → structure_id → label_id.

    Loads the Allen CCF annotation volume (25µm) and walks the structure
    hierarchy to map any structure_id to one of the fine_id_map labels.
    """

    def __init__(self, fine_id_map: dict):
        """
        Args:
            fine_id_map: {atlas_structure_id: remapped_label_id} for the 116 classes.
        """
        self.fine_id_map = fine_id_map
        self.annotation, _ = nrrd.read(ANNOTATION_PATH)

        with open(STRUCTURE_TREE_PATH) as f:
            tree = json.load(f)

        # Build structure_id → parent_structure_id
        self._parent = {}
        for node in tree:
            self._parent[node["id"]] = node.get("parent_structure_id")

        # Pre-compute: for every structure_id in the annotation volume,
        # find the matching label by walking up ancestors.
        unique_sids = np.unique(self.annotation)
        self._sid_to_label = {}
        for sid in unique_sids:
            sid = int(sid)
            cur = sid
            while cur is not None:
                if cur in self.fine_id_map:
                    self._sid_to_label[sid] = self.fine_id_map[cur]
                    break
                cur = self._parent.get(cur)
            # If no match found (e.g. sid=0 outside brain), leave unmapped

        n_mapped = len(self._sid_to_label)
        log(f"[AtlasLookup] {n_mapped}/{len(unique_sids)} structure IDs mapped to labels")

    def lookup(self, coords: np.ndarray) -> np.ndarray:
        """Map (N, 3) coords in µm to label IDs. Returns -1 for unmapped.

        Args:
            coords: (N, 3) array of (AP, DV, ML) coordinates in micrometers.

        Returns:
            (N,) array of integer label IDs, -1 for out-of-bounds or unmapped.
        """
        voxels = np.floor(coords / 25.0).astype(np.int64)
        shape = np.array(self.annotation.shape)

        labels = np.full(len(voxels), -1, dtype=np.int64)

        # Mark in-bounds samples
        in_bounds = np.all((voxels >= 0) & (voxels < shape), axis=1)

        if in_bounds.any():
            valid_voxels = voxels[in_bounds]
            sids = self.annotation[valid_voxels[:, 0], valid_voxels[:, 1], valid_voxels[:, 2]]
            for i, sid in enumerate(sids):
                label = self._sid_to_label.get(int(sid))
                if label is not None:
                    labels[np.flatnonzero(in_bounds)[i]] = label

        return labels


def log(msg):
    print(f"[eval] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════
# 1. EMBEDDING EXTRACTION
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_embeddings(backbone, split_dir, batch_size=64, num_workers=0):
    """Extract embeddings + labels + coords from a split."""
    ds = CompactDataset(split_dir, include_labels=True,
                        gpu_resample=True, atlas_depth=PROBE_DEPTH)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=True)

    all_emb, all_labels, all_coords = [], [], []
    backbone.eval()
    for batch in dl:
        waveforms, labels, coords = batch[0], batch[1], batch[2]
        waveforms = waveforms.float().to(DEVICE, non_blocking=True)
        waveforms = preprocess_batch(waveforms, backbone.needs_resampling)
        emb = backbone.encode(waveforms)
        all_emb.append(emb.cpu())
        all_labels.append(labels)
        all_coords.append(coords)

    return {
        "embeddings": torch.cat(all_emb, 0).numpy(),
        "labels": torch.cat(all_labels, 0).numpy(),
        "coords": torch.cat(all_coords, 0).numpy(),
    }


def extract_all_splits(backbone, batch_size=64, num_workers=0):
    """Extract embeddings for train, val, and all test folds."""
    splits = {}
    for name in ["train", "val"] + [f"test_fold{i}" for i in range(1, 6)]:
        split_dir = os.path.join(LP_EVAL_DIR, name)
        if not os.path.isdir(split_dir):
            continue
        t0 = time.time()
        splits[name] = extract_embeddings(backbone, split_dir, batch_size, num_workers)
        log(f"  {name}: {splits[name]['embeddings'].shape[0]} samples, "
            f"{time.time()-t0:.1f}s")
    return splits


# ═══════════════════════════════════════════════════════════════════
# 2. XYZ COORDINATE REGRESSION
# ═══════════════════════════════════════════════════════════════════

class XYZPredictor(nn.Module):
    def __init__(self, input_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp_xyz(X_train, Y_train, X_val, Y_val, epochs=200, lr=1e-3, batch_size=1024):
    """Train MLP for XYZ regression with early stopping."""
    y_mean = Y_train.mean(axis=0)
    y_std = Y_train.std(axis=0)
    Y_train_n = (Y_train - y_mean) / y_std
    Y_val_n = (Y_val - y_mean) / y_std

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(Y_train_n))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    model = XYZPredictor(input_dim=X_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.SmoothL1Loss()

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            xv = torch.tensor(X_val).to(DEVICE)
            yv = torch.tensor(Y_val_n).to(DEVICE)
            val_loss = criterion(model(xv), yv).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= 15:
            log(f"    MLP early stop at epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    model.to(DEVICE).eval()

    # Wrap to output in original scale
    def predict(X):
        ds = TensorDataset(torch.tensor(X))
        dl = DataLoader(ds, batch_size=4096, shuffle=False)
        preds = []
        with torch.no_grad():
            for (xb,) in dl:
                out = model(xb.to(DEVICE)).cpu().numpy()
                preds.append(out * y_std + y_mean)
        return np.concatenate(preds, 0)

    return predict


def eval_xyz(predict_fn, X, Y_true, split_name):
    """Evaluate XYZ predictions: R², Spearman ρ, euclidean error."""
    Y_pred = predict_fn(X)
    errors = np.sqrt(((Y_true - Y_pred) ** 2).sum(axis=1))  # µm

    r2 = {ax: r2_score(Y_true[:, i], Y_pred[:, i]) for i, ax in enumerate(AXIS_NAMES)}
    rho = {}
    for i, ax in enumerate(AXIS_NAMES):
        r, _ = spearmanr(Y_true[:, i], Y_pred[:, i])
        rho[ax] = r

    return {
        "split": split_name,
        "n_samples": len(Y_true),
        "r2_AP": r2["AP"], "r2_DV": r2["DV"], "r2_ML": r2["ML"],
        "r2_mean": np.mean(list(r2.values())),
        "rho_AP": rho["AP"], "rho_DV": rho["DV"], "rho_ML": rho["ML"],
        "rho_mean": np.mean(list(rho.values())),
        "mean_error_um": float(errors.mean()),
        "median_error_um": float(np.median(errors)),
        "p90_error_um": float(np.percentile(errors, 90)),
        "p95_error_um": float(np.percentile(errors, 95)),
        "max_error_um": float(errors.max()),
    }, errors, Y_pred


# ═══════════════════════════════════════════════════════════════════
# 3. REGION CLASSIFICATION (LINEAR PROBE)
# ═══════════════════════════════════════════════════════════════════

def train_linear_probe(X_train, y_train, X_val, y_val, num_classes,
                       epochs=50, lr=1e-3, batch_size=1024):
    """Train a linear probe for region classification."""
    model = nn.Linear(X_train.shape[1], num_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    best_val_acc = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            xv = torch.tensor(X_val).to(DEVICE)
            preds = model(xv).argmax(dim=1).cpu().numpy()
            val_acc = balanced_accuracy_score(y_val, preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(DEVICE).eval()
    log(f"    Linear probe best val bal_acc: {best_val_acc:.4f}")

    def predict(X):
        with torch.no_grad():
            ds = TensorDataset(torch.tensor(X))
            dl = DataLoader(ds, batch_size=4096, shuffle=False)
            preds = []
            for (xb,) in dl:
                preds.append(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
            return np.concatenate(preds, 0)

    return predict, best_val_acc


def train_mlp_classifier(X_train, y_train, X_val, y_val, num_classes,
                         epochs=50, lr=1e-3, batch_size=1024, input_dim=None):
    """Train an MLP classifier (2 hidden layers)."""
    if input_dim is None:
        input_dim = X_train.shape[1]

    model = nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.BatchNorm1d(256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, 128),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(128, num_classes),
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                             torch.tensor(y_train, dtype=torch.long))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    best_val_acc = 0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            xv = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
            preds = model(xv).argmax(dim=1).cpu().numpy()
            val_acc = balanced_accuracy_score(y_val, preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 15:
            log(f"    MLP classifier early stop at epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    model.to(DEVICE).eval()
    log(f"    MLP classifier best val bal_acc: {best_val_acc:.4f}")

    def predict(X):
        with torch.no_grad():
            ds = TensorDataset(torch.tensor(X, dtype=torch.float32))
            dl = DataLoader(ds, batch_size=4096, shuffle=False)
            preds = []
            for (xb,) in dl:
                preds.append(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
            return np.concatenate(preds, 0)

    return predict, best_val_acc


def eval_classification(predict_fn, X, y_true, split_name, num_classes, id_to_name=None):
    """Evaluate classification: balanced accuracy, per-class report."""
    y_pred = predict_fn(X)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    labels_present = sorted(set(y_true) | set(y_pred))

    report = classification_report(
        y_true, y_pred,
        labels=list(range(num_classes)),
        output_dict=True,
        zero_division=0,
    )

    return {
        "split": split_name,
        "n_samples": len(y_true),
        "bal_acc": float(bal_acc),
        "accuracy": float((y_true == y_pred).mean()),
        "n_classes_present": len(labels_present),
    }, y_pred


# ═══════════════════════════════════════════════════════════════════
# 4. ERROR ANALYSIS
# ═══════════════════════════════════════════════════════════════════

def analyze_errors(coords_true, coords_pred, labels_true, labels_pred, errors,
                   id_to_name, out_dir, split_name):
    """Save bad samples, error histograms, per-region stats."""
    os.makedirs(out_dir, exist_ok=True)

    # ── Worst samples (top 100 by euclidean error) ──
    worst_idx = np.argsort(errors)[-100:][::-1]
    bad_samples = []
    for idx in worst_idx:
        bad_samples.append({
            "index": int(idx),
            "true_coord": coords_true[idx].tolist(),
            "pred_coord": coords_pred[idx].tolist(),
            "error_um": float(errors[idx]),
            "true_class": int(labels_true[idx]),
            "true_class_name": id_to_name.get(int(labels_true[idx]), "?"),
            "pred_class": int(labels_pred[idx]),
            "pred_class_name": id_to_name.get(int(labels_pred[idx]), "?"),
            "class_correct": bool(labels_true[idx] == labels_pred[idx]),
        })
    with open(os.path.join(out_dir, f"worst_samples_{split_name}.json"), "w") as f:
        json.dump(bad_samples, f, indent=2)

    # ── Per-region error stats ──
    region_stats = {}
    for cls_id in sorted(set(labels_true)):
        mask = labels_true == cls_id
        if mask.sum() == 0:
            continue
        cls_errors = errors[mask]
        cls_name = id_to_name.get(int(cls_id), f"class_{cls_id}")
        region_stats[cls_name] = {
            "n_samples": int(mask.sum()),
            "mean_error_um": float(cls_errors.mean()),
            "median_error_um": float(np.median(cls_errors)),
            "p95_error_um": float(np.percentile(cls_errors, 95)),
            "max_error_um": float(cls_errors.max()),
            "class_acc": float((labels_true[mask] == labels_pred[mask]).mean()),
        }
    with open(os.path.join(out_dir, f"per_region_stats_{split_name}.json"), "w") as f:
        json.dump(region_stats, f, indent=2)

    # ── Error histogram ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Euclidean error distribution
    axes[0].hist(errors, bins=100, edgecolor="black", alpha=0.7)
    axes[0].axvline(np.median(errors), color="red", linestyle="--",
                    label=f"median={np.median(errors):.0f}µm")
    axes[0].axvline(np.percentile(errors, 95), color="orange", linestyle="--",
                    label=f"p95={np.percentile(errors, 95):.0f}µm")
    axes[0].set_xlabel("Euclidean Error (µm)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"XYZ Error Distribution — {split_name}")
    axes[0].legend()

    # 2. Per-axis scatter (true vs pred)
    for i, ax_name in enumerate(AXIS_NAMES):
        axes[1].scatter(coords_true[:, i], coords_pred[:, i], s=1, alpha=0.1,
                       label=ax_name)
    axes[1].plot([coords_true.min(), coords_true.max()],
                [coords_true.min(), coords_true.max()], "k--", alpha=0.5)
    axes[1].set_xlabel("True (µm)")
    axes[1].set_ylabel("Predicted (µm)")
    axes[1].set_title("True vs Predicted Coordinates")
    axes[1].legend()

    # 3. Per-region mean error bar chart (top 20)
    sorted_regions = sorted(region_stats.items(), key=lambda x: -x[1]["mean_error_um"])[:20]
    names = [r[0] for r in sorted_regions]
    errs = [r[1]["mean_error_um"] for r in sorted_regions]
    axes[2].barh(range(len(names)), errs, color="steelblue")
    axes[2].set_yticks(range(len(names)))
    axes[2].set_yticklabels(names, fontsize=7)
    axes[2].set_xlabel("Mean Error (µm)")
    axes[2].set_title("Top 20 Regions by Mean Error")
    axes[2].invert_yaxis()

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"error_analysis_{split_name}.png"), dpi=150)
    plt.close(fig)

    # ── Confusion matrix (top 30 most common classes) ──
    class_counts = np.bincount(labels_true, minlength=max(labels_true)+1)
    top30 = np.argsort(class_counts)[-30:][::-1]
    mask = np.isin(labels_true, top30)
    if mask.sum() > 100:
        cm = confusion_matrix(labels_true[mask], labels_pred[mask], labels=top30)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        top30_names = [id_to_name.get(int(c), str(c))[:10] for c in top30]

        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(cm_norm, xticklabels=top30_names, yticklabels=top30_names,
                    cmap="Blues", ax=ax, vmin=0, vmax=1)
        ax.set_title(f"Confusion Matrix (top 30 classes) — {split_name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"confusion_matrix_{split_name}.png"), dpi=150)
        plt.close(fig)

    log(f"    Error analysis saved to {out_dir}")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Full downstream eval: XYZ + classification")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--label", default="model", help="Label for this run in output")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--mlp-epochs", type=int, default=200)
    parser.add_argument("--probe-epochs", type=int, default=50)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    log(f"Device: {DEVICE}")
    log(f"Label: {args.label}")
    log(f"Checkpoint: {args.checkpoint}")

    # ── Load config & backbone ──
    with open(args.config) as f:
        config = yaml.safe_load(f)

    backbone = get_backbone(args.backbone, config)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    backbone.load_state_dict(ckpt["backbone_state_dict"])
    backbone.to(DEVICE).eval()
    log(f"Backbone loaded: {args.backbone}, hidden_dim={config.get('hidden_size', '?')}")

    # ── Load class name map ──
    import pickle
    meta = pickle.load(open(os.path.join(LP_EVAL_DIR, "metadata.pkl"), "rb"))
    # We need remapped_id → name. Build from CompactDataset's atlas label maps.
    ds_tmp = CompactDataset(os.path.join(LP_EVAL_DIR, "train"),
                            include_labels=True, gpu_resample=True, atlas_depth=PROBE_DEPTH)
    id_to_name = ds_tmp._effective_id_to_name if ds_tmp._effective_id_to_name else {}
    num_classes = len(ds_tmp._effective_label_map) if ds_tmp._effective_label_map else 116
    log(f"Classes: {num_classes}, id_to_name entries: {len(id_to_name)}")

    # Build atlas lookup map: {atlas_structure_id: dataset_label_id}
    # metadata's fine_id_map has wrong remapped IDs (sorted by structure_id, not by
    # alphabetical acronym which is what CompactDataset uses).  Build the correct
    # map from fine_id_to_acr (structure_id→acronym) + effective_label_map (acronym→label).
    fine_id_to_acr = meta.get("fine_id_to_acr", {})
    effective_label_map = ds_tmp._effective_label_map or {}
    fine_id_map = {}
    for struct_id, acr in fine_id_to_acr.items():
        if acr in effective_label_map:
            fine_id_map[struct_id] = effective_label_map[acr]
    log(f"Atlas lookup map: {len(fine_id_map)} structure IDs → dataset labels")

    # ── Extract embeddings ──
    log("\n═══ Extracting embeddings ═══")
    t0 = time.time()
    splits = extract_all_splits(backbone, args.batch_size, args.num_workers)
    log(f"Extraction done in {time.time()-t0:.1f}s")

    # Save embeddings
    emb_dir = os.path.join(args.results_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)
    for name, data in splits.items():
        np.savez(os.path.join(emb_dir, f"{name}_emb.npz"), **data)
    log(f"Embeddings saved to {emb_dir}")

    X_train = splits["train"]["embeddings"]
    y_train = splits["train"]["labels"]
    C_train = splits["train"]["coords"]
    X_val = splits["val"]["embeddings"]
    y_val = splits["val"]["labels"]
    C_val = splits["val"]["coords"]

    all_results = {"label": args.label, "checkpoint": args.checkpoint,
                   "backbone": args.backbone, "num_classes": num_classes}

    # ═══════════════════════════════════════════════════════════════
    # XYZ REGRESSION
    # ═══════════════════════════════════════════════════════════════
    log("\n═══ XYZ Regression ═══")

    for method_name, train_fn in [("ridge", None), ("mlp", None)]:
        log(f"\n  [{method_name.upper()}]")

        if method_name == "ridge":
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_train, C_train)
            predict_fn = ridge.predict
        else:
            predict_fn = train_mlp_xyz(X_train, C_train, X_val, C_val,
                                       epochs=args.mlp_epochs)

        # Eval train & val
        m_train, _, _ = eval_xyz(predict_fn, X_train, C_train, "train")
        m_val, _, _ = eval_xyz(predict_fn, X_val, C_val, "val")
        log(f"    train: R²={m_train['r2_mean']:.4f} ρ={m_train['rho_mean']:.4f} "
            f"err={m_train['mean_error_um']:.0f}µm")
        log(f"    val:   R²={m_val['r2_mean']:.4f} ρ={m_val['rho_mean']:.4f} "
            f"err={m_val['mean_error_um']:.0f}µm")

        # Eval test folds
        test_metrics = []
        test_errors_all = []
        test_preds_all = []
        test_coords_all = []
        test_labels_all = []
        for fold in range(1, 6):
            key = f"test_fold{fold}"
            if key not in splits:
                continue
            m, errs, preds = eval_xyz(predict_fn, splits[key]["embeddings"],
                                      splits[key]["coords"], key)
            log(f"    {key}: R²={m['r2_mean']:.4f} ρ={m['rho_mean']:.4f} "
                f"err={m['mean_error_um']:.0f}µm (med={m['median_error_um']:.0f})")
            test_metrics.append(m)
            test_errors_all.append(errs)
            test_preds_all.append(preds)
            test_coords_all.append(splits[key]["coords"])
            test_labels_all.append(splits[key]["labels"])

        # Average test metrics
        if test_metrics:
            avg = {"split": "test_mean", "n_samples": sum(m["n_samples"] for m in test_metrics)}
            for k in ["r2_AP", "r2_DV", "r2_ML", "r2_mean",
                      "rho_AP", "rho_DV", "rho_ML", "rho_mean",
                      "mean_error_um", "median_error_um", "p90_error_um",
                      "p95_error_um", "max_error_um"]:
                avg[k] = float(np.mean([m[k] for m in test_metrics]))
            log(f"    TEST MEAN: R²={avg['r2_mean']:.4f} ρ={avg['rho_mean']:.4f} "
                f"err={avg['mean_error_um']:.0f}µm (p95={avg['p95_error_um']:.0f})")

            all_results[f"xyz_{method_name}"] = {
                "train": m_train, "val": m_val,
                "test_folds": test_metrics, "test_mean": avg,
            }

    # ═══════════════════════════════════════════════════════════════
    # REGION CLASSIFICATION — 3 methods:
    #   A) Linear probe on embeddings (768→116)
    #   B) MLP on embeddings (768→116)
    #   C) Classify from predicted XYZ (embed→XYZ→region)
    # ═══════════════════════════════════════════════════════════════

    # --- A) Linear probe on embeddings ---
    log("\n═══ Region Classification — A) Linear Probe (embed→class) ═══")

    clf_predict, val_acc = train_linear_probe(
        X_train, y_train, X_val, y_val, num_classes,
        epochs=args.probe_epochs)

    clf_test_metrics = []
    clf_test_preds_all = []
    clf_test_labels_all = []
    for fold in range(1, 6):
        key = f"test_fold{fold}"
        if key not in splits:
            continue
        m, preds = eval_classification(
            clf_predict, splits[key]["embeddings"], splits[key]["labels"],
            key, num_classes, id_to_name)
        log(f"    {key}: bal_acc={m['bal_acc']:.4f} ({m['n_classes_present']} classes)")
        clf_test_metrics.append(m)
        clf_test_preds_all.append(preds)
        clf_test_labels_all.append(splits[key]["labels"])

    if clf_test_metrics:
        clf_avg = {
            "split": "test_mean",
            "n_samples": sum(m["n_samples"] for m in clf_test_metrics),
            "bal_acc": float(np.mean([m["bal_acc"] for m in clf_test_metrics])),
            "accuracy": float(np.mean([m["accuracy"] for m in clf_test_metrics])),
        }
        log(f"    TEST MEAN: bal_acc={clf_avg['bal_acc']:.4f}")

        all_results["classification_linear"] = {
            "val_bal_acc": float(val_acc),
            "test_folds": clf_test_metrics,
            "test_mean": clf_avg,
        }

    # --- B) Classify from predicted XYZ via atlas lookup (embed→XYZ→atlas→class) ---
    log("\n═══ Region Classification — C) XYZ→Class (embed→MLP XYZ→atlas lookup) ═══")

    # Load atlas for direct coordinate → label lookup
    atlas = AtlasLookup(fine_id_map)

    # Use the MLP xyz predictor to get predicted coords
    xyz_predict = train_mlp_xyz(X_train, C_train, X_val, C_val, epochs=args.mlp_epochs)

    # Evaluate atlas lookup on val set with predicted coords
    # Unmapped predictions (-1) count as wrong — they won't match any true label
    C_val_pred = xyz_predict(X_val).astype(np.float32)
    val_labels_pred_xyz = atlas.lookup(C_val_pred)
    val_n_mapped = int((val_labels_pred_xyz >= 0).sum())
    val_acc_xyz = float(balanced_accuracy_score(y_val, val_labels_pred_xyz))
    log(f"    Val (pred XYZ→atlas): bal_acc={val_acc_xyz:.4f}  "
        f"({val_n_mapped}/{len(y_val)} mapped)")

    # Ground-truth coords → atlas lookup (should be ~100%)
    val_labels_gt = atlas.lookup(C_val)
    val_gt_mapped = int((val_labels_gt >= 0).sum())
    val_acc_gt = float(balanced_accuracy_score(y_val, val_labels_gt))
    log(f"    Val (true XYZ→atlas): bal_acc={val_acc_gt:.4f}  "
        f"({val_gt_mapped}/{len(y_val)} mapped, upper bound)")

    clf_xyz_test_metrics = []
    clf_gt_test_metrics = []
    for fold in range(1, 6):
        key = f"test_fold{fold}"
        if key not in splits:
            continue

        test_labels = splits[key]["labels"]
        test_coords = splits[key]["coords"]

        # Predicted XYZ → atlas lookup → class
        # Unmapped predictions (-1) count as wrong
        C_test_pred = xyz_predict(splits[key]["embeddings"]).astype(np.float32)
        pred_labels = atlas.lookup(C_test_pred)
        n_unmapped = int((pred_labels < 0).sum())
        bal_acc = float(balanced_accuracy_score(test_labels, pred_labels))
        acc = float((test_labels == pred_labels).mean())
        m_xyz = {
            "split": key, "n_samples": len(test_labels),
            "bal_acc": bal_acc, "accuracy": acc,
            "n_classes_present": len(set(pred_labels[pred_labels >= 0].tolist())),
            "n_unmapped": n_unmapped,
        }
        log(f"    {key} (pred XYZ→atlas): bal_acc={m_xyz['bal_acc']:.4f}  "
            f"(unmapped={n_unmapped})")
        clf_xyz_test_metrics.append(m_xyz)

        # Ground-truth XYZ → atlas lookup (upper bound, should be ~100%)
        gt_labels = atlas.lookup(test_coords)
        gt_bal_acc = float(balanced_accuracy_score(test_labels, gt_labels))
        gt_acc = float((test_labels == gt_labels).mean())
        m_gt = {
            "split": key, "n_samples": len(test_labels),
            "bal_acc": gt_bal_acc, "accuracy": gt_acc,
            "n_classes_present": len(set(gt_labels[gt_labels >= 0].tolist())),
            "n_unmapped": int((gt_labels < 0).sum()),
        }
        clf_gt_test_metrics.append(m_gt)

    if clf_xyz_test_metrics:
        clf_xyz_avg = {
            "split": "test_mean",
            "n_samples": sum(m["n_samples"] for m in clf_xyz_test_metrics),
            "bal_acc": float(np.mean([m["bal_acc"] for m in clf_xyz_test_metrics])),
            "accuracy": float(np.mean([m["accuracy"] for m in clf_xyz_test_metrics])),
        }
        clf_gt_avg = {
            "split": "test_mean",
            "n_samples": sum(m["n_samples"] for m in clf_gt_test_metrics),
            "bal_acc": float(np.mean([m["bal_acc"] for m in clf_gt_test_metrics])),
            "accuracy": float(np.mean([m["accuracy"] for m in clf_gt_test_metrics])),
        }
        log(f"    TEST MEAN (pred XYZ→atlas):  bal_acc={clf_xyz_avg['bal_acc']:.4f}")
        log(f"    TEST MEAN (true XYZ→atlas):  bal_acc={clf_gt_avg['bal_acc']:.4f}  (upper bound)")

        all_results["classification_from_xyz"] = {
            "val_bal_acc_pred_xyz": float(val_acc_xyz),
            "val_bal_acc_true_xyz": float(val_acc_gt),
            "test_folds": clf_xyz_test_metrics,
            "test_mean": clf_xyz_avg,
            "test_mean_gt_upper_bound": clf_gt_avg,
        }

    # ═══════════════════════════════════════════════════════════════
    # ERROR ANALYSIS (on concatenated test folds, using MLP xyz)
    # ═══════════════════════════════════════════════════════════════
    log("\n═══ Error Analysis ═══")

    if test_errors_all and clf_test_preds_all:
        all_errors = np.concatenate(test_errors_all)
        all_xyz_preds = np.concatenate(test_preds_all)
        all_true_coords = np.concatenate(test_coords_all)
        all_true_labels = np.concatenate(test_labels_all) if test_labels_all else np.concatenate(clf_test_labels_all)
        all_clf_preds = np.concatenate(clf_test_preds_all)

        analysis_dir = os.path.join(args.results_dir, "error_analysis")
        analyze_errors(
            all_true_coords, all_xyz_preds,
            all_true_labels, all_clf_preds,
            all_errors, id_to_name,
            analysis_dir, "test_all"
        )

    # ═══════════════════════════════════════════════════════════════
    # SAVE RESULTS
    # ═══════════════════════════════════════════════════════════════
    results_path = os.path.join(args.results_dir, "downstream_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log(f"\n═══ Results saved to {results_path} ═══")

    # Print summary table
    print(f"\n{'='*80}")
    print(f"  SUMMARY: {args.label}")
    print(f"{'='*80}")
    if "xyz_ridge" in all_results:
        r = all_results["xyz_ridge"]["test_mean"]
        print(f"  XYZ Ridge:  R²={r['r2_mean']:.4f}  ρ={r['rho_mean']:.4f}  "
              f"err={r['mean_error_um']:.0f}µm  p95={r['p95_error_um']:.0f}µm")
    if "xyz_mlp" in all_results:
        r = all_results["xyz_mlp"]["test_mean"]
        print(f"  XYZ MLP:    R²={r['r2_mean']:.4f}  ρ={r['rho_mean']:.4f}  "
              f"err={r['mean_error_um']:.0f}µm  p95={r['p95_error_um']:.0f}µm")
    if "classification_linear" in all_results:
        c = all_results["classification_linear"]
        print(f"  Clf Linear: bal_acc={c['test_mean']['bal_acc']:.4f}  "
              f"val_acc={c['val_bal_acc']:.4f}  (embed→class)")
    if "classification_from_xyz" in all_results:
        c = all_results["classification_from_xyz"]
        print(f"  Clf XYZ→C:  bal_acc={c['test_mean']['bal_acc']:.4f}  "
              f"val_acc={c['val_bal_acc_pred_xyz']:.4f}  (embed→XYZ→atlas→class)")
        gt = c["test_mean_gt_upper_bound"]
        print(f"  Clf GT→C:   bal_acc={gt['bal_acc']:.4f}  "
              f"val_acc={c['val_bal_acc_true_xyz']:.4f}  (true XYZ→atlas→class, upper bound)")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
