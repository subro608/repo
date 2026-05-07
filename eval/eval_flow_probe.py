#!/usr/bin/env python3
"""Bayesian classification via normalizing flow on cached SSL embeddings.

Replaces the linear probe with a class-conditional Neural Spline Flow that
models P(embedding | region) explicitly.  Classification uses Bayes' rule:
    pred = argmax_c [ log P(x | c) + log P(c) ]

Reads pre-extracted embeddings from a completed eval_linear_probe.py run,
so no backbone or raw data is needed.

Usage:
    python eval_flow_probe.py --eval_dir /path/to/eval_output [--pca_dim 64]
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
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---- nflows import (must be pre-installed in container) ----
import nflows

from nflows.flows import Flow
from nflows.distributions import StandardNormal
from nflows.transforms import CompositeTransform
from nflows.transforms.coupling import PiecewiseRationalQuadraticCouplingTransform
from nflows.transforms.normalization import BatchNorm
from nflows.nn.nets import ResidualNet


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================== Data Loading ===================== #

def load_embeddings(eval_dir):
    """Load all cached embeddings from eval_dir/embeddings/."""
    emb_dir = os.path.join(eval_dir, "embeddings")
    if not os.path.isdir(emb_dir):
        raise FileNotFoundError(f"No embeddings/ dir in {eval_dir}")

    data = {}
    for name in ["train", "val"]:
        path = os.path.join(emb_dir, f"{name}_emb.npz")
        d = np.load(path, allow_pickle=True)
        data[name] = (d["embeddings"], d["labels"])
        log(f"  Loaded {name}: {d['embeddings'].shape}")

    # Discover test folds
    for f in sorted(Path(emb_dir).glob("test_*_emb.npz")):
        fold_name = f.stem.replace("_emb", "").removeprefix("test_")
        d = np.load(str(f), allow_pickle=True)
        data[f"test_{fold_name}"] = (d["embeddings"], d["labels"])
        log(f"  Loaded test_{fold_name}: {d['embeddings'].shape}")

    return data


def fit_pca_and_standardize(data, pca_dim):
    """PCA-reduce and standardize all splits. Fit on train only."""
    train_emb = data["train"][0]

    log(f"Fitting PCA: {train_emb.shape[1]} -> {pca_dim}")
    pca = PCA(n_components=pca_dim)
    pca.fit(train_emb)
    var_explained = sum(pca.explained_variance_ratio_)
    log(f"  PCA variance retained: {var_explained*100:.1f}%")

    # Transform all splits
    transformed = {}
    for name, (emb, labels) in data.items():
        emb_pca = pca.transform(emb)
        transformed[name] = (emb_pca, labels)

    # Standardize (fit on train)
    train_pca = transformed["train"][0]
    mean = train_pca.mean(axis=0)
    std = train_pca.std(axis=0)
    std[std < 1e-8] = 1.0  # avoid division by zero

    for name in transformed:
        emb_pca, labels = transformed[name]
        transformed[name] = ((emb_pca - mean) / std, labels)

    return transformed, pca, mean, std


# ===================== Flow Model ===================== #

def build_flow(data_dim, num_classes, n_layers=8, hidden_units=128,
               num_bins=8, tail_bound=5.0, dropout=0.1):
    """Build a class-conditional Neural Spline Flow."""
    transforms = []
    for i in range(n_layers):
        mask = torch.arange(data_dim) % 2
        if i % 2 == 1:
            mask = 1 - mask

        transforms.append(
            PiecewiseRationalQuadraticCouplingTransform(
                mask=mask,
                transform_net_create_fn=lambda in_f, out_f: ResidualNet(
                    in_features=in_f,
                    out_features=out_f,
                    hidden_features=hidden_units,
                    context_features=num_classes,
                    num_blocks=2,
                    dropout_probability=dropout,
                    use_batch_norm=True,
                ),
                num_bins=num_bins,
                tails='linear',
                tail_bound=tail_bound,
            )
        )
        transforms.append(BatchNorm(features=data_dim))

    base_dist = StandardNormal([data_dim])
    transform = CompositeTransform(transforms)
    return Flow(transform=transform, distribution=base_dist)


# ===================== Training ===================== #

def train_flow(flow, train_data, val_data, num_classes, device,
               epochs=200, batch_size=512, lr=5e-4, weight_decay=1e-5,
               patience=30):
    """Train the conditional flow with negative log-likelihood."""
    train_emb, train_labels = train_data
    val_emb, val_labels = val_data

    train_x = torch.tensor(train_emb, dtype=torch.float32)
    train_y = torch.tensor(train_labels, dtype=torch.long)
    val_x = torch.tensor(val_emb, dtype=torch.float32).to(device)
    val_y_onehot = nn.functional.one_hot(
        torch.tensor(val_labels, dtype=torch.long), num_classes
    ).float().to(device)

    train_ds = TensorDataset(train_x, train_y)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              drop_last=False)

    flow = flow.to(device)
    optimizer = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_nll = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        flow.train()
        epoch_nll = 0.0
        n_batches = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            context = nn.functional.one_hot(y_batch, num_classes).float().to(device)

            log_prob = flow.log_prob(x_batch, context=context)
            loss = -log_prob.mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_nll += loss.item()
            n_batches += 1

        scheduler.step()
        train_nll = epoch_nll / n_batches

        # Validation
        flow.eval()
        with torch.no_grad():
            val_log_prob = flow.log_prob(val_x, context=val_y_onehot)
            val_nll = -val_log_prob.mean().item()

        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_state = {k: v.clone() for k, v in flow.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 20 == 0 or epoch == 0:
            log(f"  Epoch {epoch+1}/{epochs}: train_nll={train_nll:.4f} "
                f"val_nll={val_nll:.4f} best={best_val_nll:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e}")

        if no_improve >= patience:
            log(f"  Early stopping at epoch {epoch+1} (patience={patience})")
            break

    if best_state is None:
        raise RuntimeError("Training produced NaN val_nll every epoch — check data/model")
    flow.load_state_dict(best_state)
    log(f"  Best val_nll: {best_val_nll:.4f}")
    return flow, best_val_nll


# ===================== Bayesian Classification ===================== #

@torch.no_grad()
def classify_bayesian(flow, test_emb, num_classes, log_prior, device,
                      batch_size=1024):
    """Classify by computing log P(x|c) for all classes, add log_prior, argmax."""
    flow.eval()
    test_x = torch.tensor(test_emb, dtype=torch.float32)
    n_samples = test_x.shape[0]

    # Compute log-likelihood for each class
    all_log_probs = torch.zeros(n_samples, num_classes)

    for c in range(num_classes):
        context_c = torch.zeros(1, num_classes)
        context_c[0, c] = 1.0
        context_c = context_c.to(device)

        class_log_probs = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            x_batch = test_x[start:end].to(device)
            ctx_batch = context_c.expand(x_batch.shape[0], -1)
            lp = flow.log_prob(x_batch, context=ctx_batch)
            class_log_probs.append(lp.cpu())

        all_log_probs[:, c] = torch.cat(class_log_probs)

    # Add log prior
    log_prior_t = torch.tensor(log_prior, dtype=torch.float32)
    log_posterior = all_log_probs + log_prior_t.unsqueeze(0)

    preds = log_posterior.argmax(dim=1).numpy()
    return preds, all_log_probs.numpy()


# ===================== Main ===================== #

def main():
    parser = argparse.ArgumentParser(
        description="Bayesian classification via normalizing flow on cached embeddings")
    parser.add_argument("--eval_dir", required=True,
                        help="Path to completed eval_linear_probe.py output dir")
    parser.add_argument("--pca_dim", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--hidden_units", type=int, default=128)
    parser.add_argument("--num_bins", type=int, default=8)
    parser.add_argument("--tail_bound", type=float, default=5.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--prior", type=str, default="empirical",
                        choices=["empirical", "uniform"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    log(f"Eval dir: {args.eval_dir}")

    # Load cached embeddings
    log("Loading cached embeddings...")
    data = load_embeddings(args.eval_dir)

    # PCA + standardize
    data, pca, pca_mean, pca_std = fit_pca_and_standardize(data, args.pca_dim)

    train_emb, train_labels = data["train"]
    val_emb, val_labels = data["val"]
    num_classes = int(train_labels.max()) + 1
    log(f"num_classes={num_classes}, train={train_emb.shape[0]}, "
        f"val={val_emb.shape[0]}, pca_dim={args.pca_dim}")

    # Class distribution
    class_counts = np.bincount(train_labels.astype(int), minlength=num_classes)
    log(f"Class distribution: min={class_counts.min()}, max={class_counts.max()}, "
        f"median={int(np.median(class_counts))}, "
        f"zero_count={(class_counts == 0).sum()}")

    # Log prior
    if args.prior == "empirical":
        # Laplace smoothing to avoid -inf for zero-count classes
        smoothed = class_counts + 1.0
        log_prior = np.log(smoothed / smoothed.sum())
        log(f"Using empirical prior (Laplace-smoothed)")
    else:
        log_prior = np.full(num_classes, -np.log(num_classes))
        log(f"Using uniform prior")

    # Build flow
    log(f"Building NSF: {args.n_layers} layers, {args.hidden_units} hidden, "
        f"{args.num_bins} bins, tail_bound={args.tail_bound}")
    flow = build_flow(
        data_dim=args.pca_dim,
        num_classes=num_classes,
        n_layers=args.n_layers,
        hidden_units=args.hidden_units,
        num_bins=args.num_bins,
        tail_bound=args.tail_bound,
        dropout=args.dropout,
    )
    n_params = sum(p.numel() for p in flow.parameters())
    log(f"Flow parameters: {n_params:,}")

    # Train
    log("Training flow...")
    t0 = time.time()
    flow, best_val_nll = train_flow(
        flow, (train_emb, train_labels), (val_emb, val_labels),
        num_classes, device,
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay,
        patience=args.patience,
    )
    train_time = time.time() - t0
    log(f"Training done in {train_time:.0f}s")

    # Classify all test folds
    test_keys = sorted(k for k in data if k.startswith("test_"))
    per_set_accs = {}
    per_set_bal_accs = {}
    emb_dir = os.path.join(args.eval_dir, "embeddings")

    log(f"Classifying {len(test_keys)} test sets ({num_classes} classes each)...")
    for key in test_keys:
        t_emb, t_labels = data[key]
        preds, log_likelihoods = classify_bayesian(
            flow, t_emb, num_classes, log_prior, device)

        acc = accuracy_score(t_labels, preds)
        bal_acc = balanced_accuracy_score(t_labels, preds)
        per_set_accs[key] = acc
        per_set_bal_accs[key] = bal_acc

        # Save predictions
        np.savez(os.path.join(emb_dir, f"{key}_flow_preds.npz"),
                 preds=preds, labels=t_labels, log_likelihoods=log_likelihoods)

        log(f"  Flow [{key}]: acc={acc*100:.2f}%  bal_acc={bal_acc*100:.2f}%")

    # Mean ± std over test_fold* only
    fold_accs = [v for k, v in per_set_accs.items() if k.startswith("test_fold")]
    fold_bal_accs = [v for k, v in per_set_bal_accs.items() if k.startswith("test_fold")]

    if fold_accs:
        mean_acc = float(np.mean(fold_accs))
        std_acc = float(np.std(fold_accs))
        mean_bal = float(np.mean(fold_bal_accs))
        std_bal = float(np.std(fold_bal_accs))
    else:
        all_accs = list(per_set_accs.values())
        all_bals = list(per_set_bal_accs.values())
        mean_acc, std_acc = float(np.mean(all_accs)), float(np.std(all_accs))
        mean_bal, std_bal = float(np.mean(all_bals)), float(np.std(all_bals))

    log(f"Flow MEAN (folds): acc={mean_acc*100:.2f}%±{std_acc*100:.2f}%  "
        f"bal_acc={mean_bal*100:.2f}%±{std_bal*100:.2f}%")

    # Save flow model + PCA params
    flow_ckpt_path = os.path.join(args.eval_dir, "flow_model.pt")
    torch.save({
        "flow_state_dict": flow.state_dict(),
        "pca_components": pca.components_,
        "pca_mean": pca.mean_,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
        "standardize_mean": pca_mean,
        "standardize_std": pca_std,
        "num_classes": num_classes,
        "pca_dim": args.pca_dim,
        "n_layers": args.n_layers,
        "hidden_units": args.hidden_units,
        "num_bins": args.num_bins,
        "tail_bound": args.tail_bound,
        "log_prior": log_prior,
        "best_val_nll": best_val_nll,
    }, flow_ckpt_path)
    log(f"Saved flow model to {flow_ckpt_path}")

    # Save summary JSON
    summary = {
        "method": "flow_probe",
        "pca_dim": args.pca_dim,
        "n_layers": args.n_layers,
        "hidden_units": args.hidden_units,
        "num_bins": args.num_bins,
        "prior": args.prior,
        "num_classes": num_classes,
        "flow_params": n_params,
        "train_time_s": train_time,
        "best_val_nll": best_val_nll,
        "results": {
            "flow": {
                "mean_test_acc": mean_acc,
                "std_test_acc": std_acc,
                "mean_test_bal_acc": mean_bal,
                "std_test_bal_acc": std_bal,
                "per_set_acc": per_set_accs,
                "per_set_bal_acc": per_set_bal_accs,
            }
        }
    }
    summary_path = os.path.join(args.eval_dir, "eval_flow_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
