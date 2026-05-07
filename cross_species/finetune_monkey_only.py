#!/usr/bin/env python3
"""Monkey-only 4-class fine-tune (Allen dropped).

Mirrors finetune_allen_monkey_joint.py but trains a 4-way head on monkey
Subject A only (pair0+pair1, PMd dropped) and tests on Subject B (pair2).
Used to disentangle: does the cross-subject failure come from joint training
with Allen drowning out the monkey signal, or from genuine subject-specific
overfit on the 7 Subject-A monkey probes themselves?

Label space (4 classes, alphabetical):
  0 = area_45
  1 = area_46
  2 = area_8        (merges area_8_dlPFC + area_8_medial + area_8_posterior)
  3 = area_9|46
  -1 = OOD (Subject B anterior_to_FEF; never in train)

Usage (inside ${CONTAINER}):
    python3 finetune_monkey_only.py \\
        --backbone-ckpt /path/to/ssl.pt \\
        --config pretraining/configs/wav2vec2_probe_dist_v2_embedonly_full.yaml \\
        --output-dir ${RESULTS_DIR}/Neurips_2026/monkey_only_240k_pdmv2/
"""
import argparse
import hashlib
import json
import os
import pickle
import random
import sys
import time
from collections import Counter
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy.signal import resample as scipy_resample
from sklearn.metrics import balanced_accuracy_score
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

BENCH_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA_ROOT = os.path.dirname(BENCH_ROOT)
sys.path.insert(0, BENCH_ROOT)
sys.path.insert(0, ALPHA_ROOT)

from backbones.wav2vec2_backbone import Wav2Vec2Backbone  # noqa: E402

SUBJECT_A_PROBES = [
    ("pair0", "imec0", "area_8_dlPFC",               "area_8"),
    ("pair0", "imec1", "PMd_dorsal_premotor_cortex", None),       # drop
    ("pair0", "imec2", "area_9|46_dlPFC",            "area_9|46"),
    ("pair0", "imec3", "area_45_vlPFC",              "area_45"),
    ("pair1", "imec0", "area_46_dlPFC",              "area_46"),
    ("pair1", "imec1", "area_8_medial_dlPFC",        "area_8"),
    ("pair1", "imec2", "area_8_posterior_dlPFC",     "area_8"),
    ("pair1", "imec3", "area_45_vlPFC",              "area_45"),
]
SUBJECT_B_PROBES = [
    ("pair2", "imec0", "area_9|46_dlPFC",            "area_9|46"),   # in-dist
    ("pair2", "imec1", "anterior_to_FEF_dlPFC",      None),          # OOD
    ("pair2", "imec2", "anterior_to_FEF_dlPFC",      None),          # OOD
    ("pair2", "imec3", "area_45_vlPFC",              "area_45"),     # in-dist
]

MONKEY_CLASSES = sorted({c for _, _, _, c in SUBJECT_A_PROBES if c is not None})
MONKEY_LABEL_ID = {c: i for i, c in enumerate(MONKEY_CLASSES)}
N_CLASSES = len(MONKEY_CLASSES)   # 4
OOD_LABEL = -1


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ── Monkey loader / dataset (identical resampling as joint script) ──

def load_monkey_signals(monkey_dir, pair, imec, n_per_part, seed,
                       parts=("part0", "part1")):
    sigs = []
    for part in parts:
        fpath = os.path.join(monkey_dir, f"samples_{imec}_{pair}_{part}.pkl")
        if not os.path.exists(fpath):
            log(f"  [warn] missing {os.path.basename(fpath)} — skipping")
            continue
        log(f"  loading {os.path.basename(fpath)} ...")
        t0 = time.time()
        with open(fpath, "rb") as f:
            data = pickle.load(f)
        h = hashlib.md5(f"{pair}_{imec}_{part}_{seed}".encode()).hexdigest()
        rng = random.Random(seed + int(h[:8], 16))
        n_take = min(n_per_part, len(data))
        idx = rng.sample(range(len(data)), n_take)
        sigs.extend(
            np.asarray(data[i][0], dtype=np.float32).copy() for i in idx
        )
        log(f"    kept {n_take} / {len(data)} in {time.time()-t0:.1f}s")
        del data
    return sigs


class MonkeyChunkDataset(Dataset):
    def __init__(self, signals, pair, imec, raw_area, canonical_class,
                 src_sr=2500, target_sr=16000):
        self.signals = signals
        self.pair = pair
        self.imec = imec
        self.raw_area = raw_area
        self.canonical_class = canonical_class
        self.src_sr = src_sr
        self.target_sr = target_sr
        if canonical_class is None:
            self.label_id = OOD_LABEL
        else:
            self.label_id = MONKEY_LABEL_ID[canonical_class]

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        sig = self.signals[idx]
        if self.src_sr != self.target_sr:
            num_target = int(round(len(sig) * self.target_sr / self.src_sr))
            sig = scipy_resample(sig, num_target).astype(np.float32, copy=False)
        if not sig.flags["C_CONTIGUOUS"]:
            sig = np.ascontiguousarray(sig)
        return (torch.from_numpy(sig),
                torch.tensor(int(self.label_id), dtype=torch.long),
                torch.zeros(3, dtype=torch.float32))


# ── Backbone loader (same logic as joint) ──

def build_backbone(ckpt_path, config_path, device):
    log(f"Loading backbone ckpt: {ckpt_path}")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["rand_init"] = True
    cfg["queue_size"] = 0
    backbone = Wav2Vec2Backbone(cfg).to(device)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "backbone_state_dict" in ckpt:
        state = ckpt["backbone_state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        raw = ckpt["model_state_dict"]
        if any(k.startswith("backbone.") for k in raw.keys()):
            state = {k[len("backbone."):]: v
                     for k, v in raw.items() if k.startswith("backbone.")}
        else:
            state = raw
    else:
        state = ckpt

    missing, unexpected = backbone.load_state_dict(state, strict=False)
    critical_prefixes = (
        "model.wav2vec2.encoder",
        "model.wav2vec2.feature_extractor",
        "model.wav2vec2.feature_projection",
        "model.wav2vec2.masked_spec_embed",
    )
    critical_missing = [k for k in missing if k.startswith(critical_prefixes)]
    if critical_missing:
        raise RuntimeError(
            f"Backbone weights missing ({len(critical_missing)}): "
            f"{critical_missing[:5]}"
        )
    log(f"  missing={len(missing)} unexpected={len(unexpected)}")
    return backbone


@torch.no_grad()
def evaluate(backbone, head, loader, device, tag=""):
    backbone.eval(); head.eval()
    all_logits, all_labels = [], []
    t0 = time.time()
    for batch in loader:
        x, y = batch[0], batch[1]
        x = x.to(device, non_blocking=True)
        emb = backbone.encode(x)
        logits = head(emb)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.numpy())
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    log(f"  [{tag}] eval done: N={len(logits)} ({time.time()-t0:.1f}s)")
    return logits, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone-ckpt", required=True)
    p.add_argument("--config", default=os.path.join(
        BENCH_ROOT, "configs/wav2vec2_probe_dist_v2_embedonly_full.yaml"))
    p.add_argument("--monkey-dir", default=os.path.expandvars("${MONKEY_DIR}"))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--lr-backbone", type=float, default=5e-6)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--monkey-val-frac", type=float, default=0.1)
    p.add_argument("--per-class-budget", type=int, default=23579,
                   help="Subject A train chunks per canonical class "
                        "(matches joint setup so monkey signal exposure is identical)")
    p.add_argument("--monkey-samples-per-probe-b", type=int, default=6000)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    log(f"Output dir: {args.output_dir}")
    log(f"Classes: {N_CLASSES} monkey ({MONKEY_LABEL_ID})")

    # ── Subject A train + val ──
    train_probes = [t for t in SUBJECT_A_PROBES if t[3] is not None]
    class_probe_count = Counter(c for _, _, _, c in train_probes)
    log(f"Per-class budget={args.per_class_budget} ; "
        f"probes/class={dict(class_probe_count)}")

    train_chunks, val_chunks = [], []
    for pair, imec, raw_area, canonical in train_probes:
        per_probe = args.per_class_budget // class_probe_count[canonical]
        val_per_probe = max(1, int(round(per_probe * args.monkey_val_frac)))
        total_per_probe = per_probe + val_per_probe
        n_per_part = (total_per_probe + 1) // 2
        all_sigs = load_monkey_signals(
            args.monkey_dir, pair, imec, n_per_part, seed=args.seed)
        h = hashlib.md5(f"split_{pair}_{imec}_{args.seed}".encode()).hexdigest()
        rng = random.Random(args.seed + int(h[:8], 16))
        rng.shuffle(all_sigs)
        train_sigs = all_sigs[:per_probe]
        val_sigs = all_sigs[per_probe:per_probe + val_per_probe]
        log(f"  {pair}/{imec} {raw_area}→{canonical}: "
            f"pool={len(all_sigs)} train={len(train_sigs)} val={len(val_sigs)}")
        train_chunks.append(MonkeyChunkDataset(
            train_sigs, pair, imec, raw_area, canonical))
        val_chunks.append(MonkeyChunkDataset(
            val_sigs, pair, imec, raw_area, canonical))
    train_ds = ConcatDataset(train_chunks)
    val_ds = ConcatDataset(val_chunks)
    log(f"Subject A train: {len(train_ds)} / val: {len(val_ds)} "
        f"({len(train_chunks)} probes)")

    # ── Subject B test ──
    test_chunks = []
    for pair, imec, raw_area, canonical in SUBJECT_B_PROBES:
        n_per_part = (args.monkey_samples_per_probe_b + 1) // 2
        b_sigs = load_monkey_signals(
            args.monkey_dir, pair, imec, n_per_part, seed=args.seed + 10)
        test_chunks.append(MonkeyChunkDataset(
            b_sigs, pair, imec, raw_area, canonical))
    test_ds = ConcatDataset(test_chunks)
    log(f"Subject B test: {len(test_ds)} samples across {len(test_chunks)} probes")

    # ── Class-balanced sampler over 4 monkey classes ──
    train_labels = []
    for chunk in train_chunks:
        train_labels.extend([chunk.label_id] * len(chunk))
    train_labels = np.array(train_labels, dtype=np.int64)
    counts = Counter(train_labels.tolist())
    log(f"  class counts: {dict(counts)}")
    weights = np.array([1.0 / counts[int(l)] for l in train_labels],
                       dtype=np.float64)
    weights = weights / weights.sum()
    sampler = WeightedRandomSampler(torch.from_numpy(weights).float(),
                                    num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    # ── Model ──
    backbone = build_backbone(args.backbone_ckpt, args.config, device)
    head = nn.Linear(768, N_CLASSES).to(device)
    nn.init.xavier_uniform_(head.weight); nn.init.zeros_(head.bias)
    n_bb = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    n_head = sum(p.numel() for p in head.parameters())
    log(f"Backbone trainable params: {n_bb:,}  Head params: {n_head:,}")

    opt = torch.optim.AdamW([
        {"params": backbone.parameters(), "lr": args.lr_backbone,
         "weight_decay": args.weight_decay},
        {"params": head.parameters(), "lr": args.lr_head,
         "weight_decay": args.weight_decay},
    ])
    total_steps = len(train_loader) * args.epochs
    warmup_steps = max(50, total_steps // 20)
    warmup = LinearLR(opt, start_factor=0.01, end_factor=1.0,
                      total_iters=warmup_steps)
    cosine = CosineAnnealingLR(opt, T_max=max(1, total_steps - warmup_steps),
                               eta_min=args.lr_backbone * 0.01)
    sched = SequentialLR(opt, schedulers=[warmup, cosine],
                         milestones=[warmup_steps])
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # ── Training ──
    history = {"epoch": [], "train_loss": [], "train_acc": [],
               "monkey_a_val_bal_acc": []}
    best_score = -1e9
    best_path = os.path.join(args.output_dir, "best_model.pt")

    for epoch in range(args.epochs):
        backbone.train(); head.train()
        t0 = time.time()
        ep_loss, ep_correct, ep_total = 0.0, 0, 0
        for step, batch in enumerate(train_loader):
            x, y = batch[0], batch[1]
            mask = y >= 0
            if not mask.all():
                x = x[mask]; y = y[mask]
            if len(x) == 0:
                continue
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            emb = backbone.encode(x)
            logits = head(emb)
            loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(head.parameters()),
                args.grad_clip,
            )
            opt.step(); sched.step()
            with torch.no_grad():
                ep_loss += float(loss) * len(x)
                ep_correct += int((logits.argmax(1) == y).sum().item())
                ep_total += len(x)
            if step % 100 == 0:
                lrs = [pg["lr"] for pg in opt.param_groups]
                log(f"  ep{epoch} step {step}/{len(train_loader)} "
                    f"loss={loss.item():.4f} acc={ep_correct/max(ep_total,1):.3f} "
                    f"lr=[{lrs[0]:.2e}, {lrs[1]:.2e}]")

        train_loss = ep_loss / max(ep_total, 1)
        train_acc = ep_correct / max(ep_total, 1)

        val_logits, val_labels = evaluate(
            backbone, head, val_loader, device, tag="monkey_A_val")
        val_preds = val_logits.argmax(axis=1)
        val_bal = balanced_accuracy_score(val_labels, val_preds)

        elapsed = time.time() - t0
        log(f"Ep{epoch}: loss={train_loss:.4f} acc={train_acc:.3f} "
            f"monkey_A_val={val_bal:.4f} ({elapsed:.1f}s)")

        history["epoch"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["monkey_a_val_bal_acc"].append(float(val_bal))

        if val_bal > best_score:
            best_score = val_bal
            torch.save({
                "epoch": epoch,
                "backbone_state_dict": backbone.state_dict(),
                "head_state_dict": head.state_dict(),
                "score": float(val_bal),
                "monkey_a_val_bal_acc": float(val_bal),
                "monkey_label_id_map": MONKEY_LABEL_ID,
            }, best_path)
            log(f"  ✓ saved best_model.pt  val_bal={val_bal:.4f}")

        with open(os.path.join(args.output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    # ── Final Subject B eval (load best) ──
    log("Loading best model for final test ...")
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    backbone.load_state_dict(ckpt["backbone_state_dict"])
    head.load_state_dict(ckpt["head_state_dict"])

    b_logits, b_labels = evaluate(
        backbone, head, test_loader, device, tag="monkey_B_final")
    b_preds = b_logits.argmax(axis=1)

    in_mask = b_labels >= 0
    if in_mask.any():
        b_bal = balanced_accuracy_score(b_labels[in_mask], b_preds[in_mask])
    else:
        b_bal = float("nan")
    log(f"Subject B in-dist bal_acc: {b_bal:.4f}")

    # Per-probe breakdown
    probe_offsets, probe_info, offset = [], [], 0
    for chunk in test_chunks:
        probe_offsets.append((offset, offset + len(chunk)))
        probe_info.append((chunk.pair, chunk.imec, chunk.raw_area,
                           chunk.canonical_class))
        offset += len(chunk)

    def cls_name(cid):
        return MONKEY_CLASSES[int(cid)]

    b_breakdown = []
    for (lo, hi), (pair, imec, raw_area, canonical) in zip(probe_offsets, probe_info):
        pl = b_logits[lo:hi]
        is_in_dist = canonical is not None
        free_preds = pl.argmax(axis=1)
        topk = Counter(free_preds.tolist()).most_common(N_CLASSES)
        breakdown = [{"class_id": int(cid), "count": int(cnt),
                      "name": cls_name(cid)} for cid, cnt in topk]
        if is_in_dist:
            true_id = MONKEY_LABEL_ID[canonical]
            self_acc = float((free_preds == true_id).mean())
        else:
            self_acc = None
        b_breakdown.append({
            "probe": f"{pair}_{imec}",
            "raw_area": raw_area,
            "canonical_class": canonical,
            "in_dist": is_in_dist,
            "n_samples": int(len(pl)),
            "all_class_counts": breakdown,
            "self_class_acc": self_acc,
        })
        log(f"  {pair}/{imec} {raw_area} ({'in-dist' if is_in_dist else 'OOD'}): "
            f"n={len(pl)}  preds={[(b['name'], b['count']) for b in breakdown]} "
            f"self_acc={self_acc}")

    # Cross-class confusion (in-dist only)
    confusion = None
    if in_mask.any():
        cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
        for t, p_ in zip(b_labels[in_mask], b_preds[in_mask]):
            cm[int(t), int(p_)] += 1
        confusion = cm.tolist()

    results = {
        "monkey_b_bal_acc_in_dist": (
            float(b_bal) if not np.isnan(b_bal) else None),
        "best_epoch": int(ckpt["epoch"]),
        "best_score": float(ckpt["score"]),
        "subject_b_per_probe": b_breakdown,
        "subject_b_confusion_in_dist": confusion,
        "monkey_classes": MONKEY_CLASSES,
        "monkey_label_id_map": MONKEY_LABEL_ID,
        "n_classes": N_CLASSES,
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"Saved results.json → {args.output_dir}")

    np.savez_compressed(
        os.path.join(args.output_dir, "predictions.npz"),
        monkey_b_logits=b_logits,
        monkey_b_labels=b_labels,
        monkey_classes=np.array(MONKEY_CLASSES),
    )
    log("DONE")


if __name__ == "__main__":
    main()
