#!/usr/bin/env python3
"""Joint fine-tune: Allen LP-eval 116-class + monkey Subject-A 4-class
on a shared linear head; cross-subject test on Subject B.

Label space (120 classes total):
  0..115  = Allen CCF fine regions (compact_atlas_lp_eval, atlas_depth=9)
  116..119 = monkey canonical classes (alphabetically sorted):
                area_45, area_46, area_8, area_9|46

Monkey training probes (Subject A = pair0 + pair1, PMd dropped):
  pair0/imec0 area_8_dlPFC            → area_8
  pair0/imec1 PMd                     → DROPPED (pair0-only, no class)
  pair0/imec2 area_9|46_dlPFC         → area_9|46
  pair0/imec3 area_45_vlPFC           → area_45
  pair1/imec0 area_46_dlPFC           → area_46
  pair1/imec1 area_8_medial_dlPFC     → area_8
  pair1/imec2 area_8_posterior_dlPFC  → area_8
  pair1/imec3 area_45_vlPFC           → area_45
  (area_8: 3 probes, area_45: 2, area_9|46: 1, area_46: 1)

Subject B test probes (pair2 = different animal):
  pair2/imec0 area_9|46_dlPFC         → area_9|46   (in-dist)
  pair2/imec1 anterior_to_FEF_dlPFC   → OOD (label=-1)
  pair2/imec2 anterior_to_FEF_dlPFC   → OOD (label=-1)
  pair2/imec3 area_45_vlPFC           → area_45     (in-dist)

Monkey sample budget = total Allen LP-eval train samples, divided equally
across the 4 canonical monkey classes.

Usage (inside w2v2_cuda_cu128_np2.sif):
    python3 finetune_allen_monkey_joint.py \\
        --backbone-ckpt /path/to/ssl_or_ft_gauss.pt \\
        --config Lfp2vec_benchmarks/configs/wav2vec2_probe_dist_v2_embedonly_full.yaml \\
        --output-dir ${RESULTS_DIR}/Neurips_2026/joint_allen_monkey/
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
from blind_localization.data.lazyloader_dataset import CompactDataset  # noqa: E402

LP_EVAL_DIR = os.path.join(
    ALPHA_ROOT, "blind_localization/data/atlas_data/compact_atlas_lp_eval"
)
PROBE_DEPTH = 9
N_ALLEN_CLASSES = 116

# (pair, imec, raw_area, canonical_class_or_None)
#   canonical=None → probe is dropped from train (PMd) or treated as OOD at test.
SUBJECT_A_PROBES = [
    ("pair0", "imec0", "area_8_dlPFC",               "area_8"),
    ("pair0", "imec1", "PMd_dorsal_premotor_cortex", None),       # drop (pair0 only)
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
MONKEY_LABEL_ID = {c: N_ALLEN_CLASSES + i for i, c in enumerate(MONKEY_CLASSES)}
N_TOTAL_CLASSES = N_ALLEN_CLASSES + len(MONKEY_CLASSES)   # 120
OOD_LABEL = -1


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ══════════════════════════════════════════════════════════════════════
# Monkey dataset
# ══════════════════════════════════════════════════════════════════════

def load_monkey_signals(monkey_dir, pair, imec, n_per_part, seed,
                       parts=("part0", "part1")):
    """Load each available part*.pkl for (pair, imec), take up to `n_per_part`
    chunks from each via MD5-seeded RNG, and return the pooled signal list.
    `.copy()` breaks refs into the source pkl so del data actually releases RAM."""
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
    """Dataset wrapping a pre-loaded list of monkey signal ndarrays.
    Resamples 2500→16k on fly; returns CompactDataset-compatible tuple."""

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
        x_t = torch.from_numpy(sig)
        # Match CompactDataset format: (signal, label, coords)
        return (x_t,
                torch.tensor(int(self.label_id), dtype=torch.long),
                torch.zeros(3, dtype=torch.float32))


# ══════════════════════════════════════════════════════════════════════
# Backbone loader (supports SSL wrapper and ft_gauss ckpts)
# ══════════════════════════════════════════════════════════════════════

def build_backbone(ckpt_path, config_path, device):
    log(f"Loading backbone ckpt: {ckpt_path}")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["rand_init"] = True   # weights come from ckpt; skip HF download
    cfg["queue_size"] = 0     # avoid MoCo queue materialisation
    backbone = Wav2Vec2Backbone(cfg).to(device)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "backbone_state_dict" in ckpt:
        state = ckpt["backbone_state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        # ft_gauss resume ckpts wrap backbone keys as "backbone.*" — strip the prefix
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


# ══════════════════════════════════════════════════════════════════════
# Allen label pre-scan (for class-balanced sampler)
# ══════════════════════════════════════════════════════════════════════

def scan_allen_labels(allen_ds):
    """Iterate pickle files directly and return per-sample label_id array,
    bypassing __getitem__'s resample cost."""
    log("  scanning Allen labels from pickles ...")
    labels = []
    for file_idx in range(len(allen_ds.file_list)):
        samples = allen_ds._load_file(file_idx)
        for s in samples:
            raw = s[2]
            if isinstance(raw, dict):
                lbl = allen_ds._get_atlas_label_id(raw, allen_ds.atlas_depth)
            else:
                lbl = int(raw)
            labels.append(int(lbl))
    return np.array(labels, dtype=np.int64)


# ══════════════════════════════════════════════════════════════════════
# Eval helpers
# ══════════════════════════════════════════════════════════════════════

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


def restricted_argmax(logits, label_range):
    lo, hi = label_range
    return logits[:, lo:hi].argmax(axis=1) + lo


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone-ckpt", required=True)
    p.add_argument("--config", default=os.path.join(
        BENCH_ROOT, "configs/wav2vec2_probe_dist_v2_embedonly_full.yaml"))
    p.add_argument("--monkey-dir", default="${MONKEY_DIR}")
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
    p.add_argument("--monkey-val-frac", type=float, default=0.1,
                   help="Fraction of Subject A monkey chunks held out for val "
                        "(used for best-epoch selection; Subject B stays untouched)")
    p.add_argument("--monkey-samples-per-probe-b", type=int, default=6000,
                   help="Subject B eval samples per probe (final test only)")
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    log(f"Output dir: {args.output_dir}")
    log(f"Classes: 116 Allen + {len(MONKEY_CLASSES)} monkey = {N_TOTAL_CLASSES}")
    log(f"Monkey label IDs: {MONKEY_LABEL_ID}")

    # ── Allen train/val/test ──
    log("Building Allen train ...")
    allen_train = CompactDataset(
        os.path.join(LP_EVAL_DIR, "train"),
        include_labels=True,
        target_sampling_rate=16000,
        gpu_resample=False,
        atlas_depth=PROBE_DEPTH,
    )
    log(f"Allen train: {len(allen_train)} samples")

    log("Building Allen val ...")
    allen_val = CompactDataset(
        os.path.join(LP_EVAL_DIR, "val"),
        include_labels=True,
        target_sampling_rate=16000,
        gpu_resample=False,
        atlas_depth=PROBE_DEPTH,
    )
    log(f"Allen val: {len(allen_val)} samples")

    log("Building Allen test ...")
    allen_test = CompactDataset(
        os.path.join(LP_EVAL_DIR, "test"),
        include_labels=True,
        target_sampling_rate=16000,
        gpu_resample=False,
        atlas_depth=PROBE_DEPTH,
    )
    log(f"Allen test: {len(allen_test)} samples")

    # id → Allen acronym mapping (used for alignment reporting)
    allen_id_to_acr = allen_train._effective_id_to_name

    # ── Monkey train + val (Subject A, PMd excluded) ──
    n_allen_train = len(allen_train)
    monkey_total_budget = n_allen_train
    train_probes = [t for t in SUBJECT_A_PROBES if t[3] is not None]
    class_probe_count = Counter(c for _, _, _, c in train_probes)
    per_class_budget = monkey_total_budget // len(MONKEY_CLASSES)
    log(f"Monkey total budget={monkey_total_budget} ; "
        f"per-class={per_class_budget} ; probes/class={dict(class_probe_count)}")

    monkey_train_chunks, monkey_val_chunks = [], []
    for pair, imec, raw_area, canonical in train_probes:
        per_probe = per_class_budget // class_probe_count[canonical]
        val_per_probe = max(1, int(round(per_probe * args.monkey_val_frac)))
        total_per_probe = per_probe + val_per_probe
        # load both part0 + part1, take half of total from each
        n_per_part = (total_per_probe + 1) // 2
        all_sigs = load_monkey_signals(
            args.monkey_dir, pair, imec, n_per_part, seed=args.seed)
        # MD5-seeded shuffle → deterministic train/val split
        h = hashlib.md5(f"split_{pair}_{imec}_{args.seed}".encode()).hexdigest()
        rng = random.Random(args.seed + int(h[:8], 16))
        rng.shuffle(all_sigs)
        train_sigs = all_sigs[:per_probe]
        val_sigs = all_sigs[per_probe:per_probe + val_per_probe]
        log(f"  {pair}/{imec} {raw_area}→{canonical}: "
            f"pool={len(all_sigs)} train={len(train_sigs)} val={len(val_sigs)}")
        monkey_train_chunks.append(MonkeyChunkDataset(
            train_sigs, pair, imec, raw_area, canonical))
        monkey_val_chunks.append(MonkeyChunkDataset(
            val_sigs, pair, imec, raw_area, canonical))
    monkey_train = ConcatDataset(monkey_train_chunks)
    monkey_val = ConcatDataset(monkey_val_chunks)
    log(f"Monkey train: {len(monkey_train)} / val: {len(monkey_val)} "
        f"(Subject A, {len(monkey_train_chunks)} probes)")

    # ── Monkey test (Subject B, keeps OOD probes with label=-1) ──
    monkey_test_chunks = []
    for pair, imec, raw_area, canonical in SUBJECT_B_PROBES:
        n_per_part = (args.monkey_samples_per_probe_b + 1) // 2
        b_sigs = load_monkey_signals(
            args.monkey_dir, pair, imec, n_per_part, seed=args.seed + 10)
        monkey_test_chunks.append(MonkeyChunkDataset(
            b_sigs, pair, imec, raw_area, canonical))
    monkey_test = ConcatDataset(monkey_test_chunks)
    log(f"Monkey test (Subject B): {len(monkey_test)} samples across 4 probes")

    # ── Joint train dataset ──
    train_ds = ConcatDataset([allen_train, monkey_train])
    log(f"Joint train: {len(train_ds)} samples")

    # Per-sample weights for WeightedRandomSampler (balanced 120-way)
    log("Scanning Allen train labels for sampler weights ...")
    allen_labels = scan_allen_labels(allen_train)
    assert len(allen_labels) == len(allen_train), \
        f"Allen scan returned {len(allen_labels)} labels, expected {len(allen_train)}"
    log(f"  Allen labels: {len(allen_labels)} "
        f"(min={allen_labels.min()}, max={allen_labels.max()})")

    monkey_labels = []
    for chunk in monkey_train_chunks:
        monkey_labels.extend([chunk.label_id] * len(chunk))
    monkey_labels = np.array(monkey_labels, dtype=np.int64)

    all_labels = np.concatenate([allen_labels, monkey_labels])
    assert len(all_labels) == len(train_ds), \
        f"Label count {len(all_labels)} ≠ joint train len {len(train_ds)}"
    counts = Counter(all_labels.tolist())
    log(f"  classes seen={len(counts)}  min_count={min(counts.values())}  "
        f"max_count={max(counts.values())}")

    weights = np.array([1.0 / counts[int(l)] for l in all_labels], dtype=np.float64)
    weights = weights / weights.sum()
    sampler = WeightedRandomSampler(torch.from_numpy(weights).float(),
                                    num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    allen_val_loader = DataLoader(
        allen_val, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    monkey_val_loader = DataLoader(
        monkey_val, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    monkey_test_loader = DataLoader(
        monkey_test, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    allen_test_loader = DataLoader(
        allen_test, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    # ── Model ──
    backbone = build_backbone(args.backbone_ckpt, args.config, device)
    head = nn.Linear(768, N_TOTAL_CLASSES).to(device)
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
    history = {
        "epoch": [], "train_loss": [], "train_acc": [],
        "allen_val_bal_acc": [], "monkey_a_val_bal_acc": [],
    }
    best_score = -1e9
    best_path = os.path.join(args.output_dir, "best_model.pt")
    in_dist_monkey_ids = set(MONKEY_LABEL_ID.values())

    for epoch in range(args.epochs):
        backbone.train(); head.train()
        t0 = time.time()
        ep_loss, ep_correct, ep_total = 0.0, 0, 0

        for step, batch in enumerate(train_loader):
            x, y = batch[0], batch[1]
            # OOD samples (label=-1) should not exist in train_ds (only Subject B has them),
            # but guard anyway in case PMd or similar sneaks in.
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

        # Eval: Allen val (restricted to 116 Allen classes)
        allen_val_logits, allen_val_labels = evaluate(
            backbone, head, allen_val_loader, device, tag="allen_val")
        allen_val_preds = restricted_argmax(allen_val_logits, (0, N_ALLEN_CLASSES))
        allen_val_bal = balanced_accuracy_score(allen_val_labels, allen_val_preds)

        # Eval: Monkey Subject A val (held-out chunks, restricted to 4 monkey slots)
        monkey_a_logits, monkey_a_labels = evaluate(
            backbone, head, monkey_val_loader, device, tag="monkey_A_val")
        preds_in = restricted_argmax(
            monkey_a_logits, (N_ALLEN_CLASSES, N_TOTAL_CLASSES))
        monkey_a_bal = balanced_accuracy_score(monkey_a_labels, preds_in)

        elapsed = time.time() - t0
        log(f"Ep{epoch}: loss={train_loss:.4f} acc={train_acc:.3f} "
            f"allen_val={allen_val_bal:.4f} monkey_A_val={monkey_a_bal:.4f} "
            f"({elapsed:.1f}s)")

        history["epoch"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["allen_val_bal_acc"].append(float(allen_val_bal))
        history["monkey_a_val_bal_acc"].append(float(monkey_a_bal))

        score = (allen_val_bal + monkey_a_bal) / 2.0
        if score > best_score:
            best_score = score
            torch.save({
                "epoch": epoch,
                "backbone_state_dict": backbone.state_dict(),
                "head_state_dict": head.state_dict(),
                "score": float(score),
                "allen_val_bal_acc": float(allen_val_bal),
                "monkey_a_val_bal_acc": float(monkey_a_bal),
                "monkey_label_id_map": MONKEY_LABEL_ID,
                "allen_id_to_acr": allen_id_to_acr,
            }, best_path)
            log(f"  ✓ saved best_model.pt  score={score:.4f}")

        with open(os.path.join(args.output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    # ══════════════════════════════════════════════════════════════════
    # Final eval: load best, run Allen test + Subject B analysis
    # ══════════════════════════════════════════════════════════════════
    log("Loading best model for final test ...")
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    backbone.load_state_dict(ckpt["backbone_state_dict"])
    head.load_state_dict(ckpt["head_state_dict"])

    # Allen test
    allen_test_logits, allen_test_labels = evaluate(
        backbone, head, allen_test_loader, device, tag="allen_test")
    allen_test_preds = restricted_argmax(
        allen_test_logits, (0, N_ALLEN_CLASSES))
    allen_test_bal = balanced_accuracy_score(allen_test_labels, allen_test_preds)
    log(f"Allen test bal_acc: {allen_test_bal:.4f}")

    # Subject B re-eval
    monkey_b_logits, monkey_b_labels = evaluate(
        backbone, head, monkey_test_loader, device, tag="monkey_B_final")

    # Per-probe Subject B breakdown
    probe_offsets, probe_info, offset = [], [], 0
    for chunk in monkey_test_chunks:
        probe_offsets.append((offset, offset + len(chunk)))
        probe_info.append((chunk.pair, chunk.imec, chunk.raw_area,
                           chunk.canonical_class))
        offset += len(chunk)

    def cls_name(cid):
        cid = int(cid)
        if cid < N_ALLEN_CLASSES:
            return f"allen:{allen_id_to_acr.get(cid, f'cls_{cid}')}"
        return f"monkey:{MONKEY_CLASSES[cid - N_ALLEN_CLASSES]}"

    b_breakdown = []
    for (lo, hi), (pair, imec, raw_area, canonical) in zip(probe_offsets, probe_info):
        pl = monkey_b_logits[lo:hi]
        is_in_dist = canonical is not None

        # Unrestricted argmax over all 120 classes
        free_preds = pl.argmax(axis=1)
        pred_as_allen = int((free_preds < N_ALLEN_CLASSES).sum())
        pred_as_monkey = int((free_preds >= N_ALLEN_CLASSES).sum())
        top5_counts = Counter(free_preds.tolist()).most_common(5)
        top5 = [{"class_id": int(cid), "count": int(cnt),
                 "name": cls_name(cid)} for cid, cnt in top5_counts]

        # Restricted-to-monkey argmax (only meaningful if in-dist)
        m_preds = restricted_argmax(pl, (N_ALLEN_CLASSES, N_TOTAL_CLASSES))
        if is_in_dist:
            true_id = MONKEY_LABEL_ID[canonical]
            restr_acc = float((m_preds == true_id).mean())
        else:
            restr_acc = None

        b_breakdown.append({
            "probe": f"{pair}_{imec}",
            "raw_area": raw_area,
            "canonical_class": canonical,
            "in_dist": is_in_dist,
            "n_samples": int(len(pl)),
            "n_pred_as_allen": pred_as_allen,
            "n_pred_as_monkey": pred_as_monkey,
            "top5_unrestricted": top5,
            "restricted_monkey_acc_self_class": restr_acc,
        })
        log(f"  {pair}/{imec} {raw_area} ({'in-dist' if is_in_dist else 'OOD'}): "
            f"n={len(pl)}  free→allen={pred_as_allen} monkey={pred_as_monkey}  "
            f"top3={[t['name'] for t in top5[:3]]}  "
            f"restr_self_acc={restr_acc}")

    # Pooled Subject B in-dist bal_acc
    in_mask = np.array([lbl in in_dist_monkey_ids for lbl in monkey_b_labels])
    if in_mask.any():
        m_preds_all = restricted_argmax(
            monkey_b_logits[in_mask], (N_ALLEN_CLASSES, N_TOTAL_CLASSES))
        monkey_b_bal_final = balanced_accuracy_score(
            monkey_b_labels[in_mask], m_preds_all)
    else:
        monkey_b_bal_final = float("nan")
    log(f"Subject B in-dist monkey bal_acc: {monkey_b_bal_final:.4f}")

    # ── Cross-species alignment (weight-space cosine) ──
    with torch.no_grad():
        W = head.weight.detach().cpu().numpy()  # [120, 768]
    W_allen = W[:N_ALLEN_CLASSES]
    W_monkey = W[N_ALLEN_CLASSES:]
    W_allen_n = W_allen / (np.linalg.norm(W_allen, axis=1, keepdims=True) + 1e-8)
    W_monkey_n = W_monkey / (np.linalg.norm(W_monkey, axis=1, keepdims=True) + 1e-8)
    align_W = W_monkey_n @ W_allen_n.T  # [4, 116]

    top_k = 5
    alignment_rows = []
    for i, mc in enumerate(MONKEY_CLASSES):
        order = np.argsort(-align_W[i])
        alignment_rows.append({
            "monkey_class": mc,
            "monkey_id": MONKEY_LABEL_ID[mc],
            "top_allen": [
                {"allen_id": int(j),
                 "allen_acr": allen_id_to_acr.get(int(j), f"cls_{j}"),
                 "cosine": float(align_W[i, j])}
                for j in order[:top_k]
            ],
        })

    results = {
        "allen_test_bal_acc": float(allen_test_bal),
        "monkey_b_bal_acc_in_dist": (
            float(monkey_b_bal_final)
            if not np.isnan(monkey_b_bal_final) else None),
        "best_epoch": int(ckpt["epoch"]),
        "best_score": float(ckpt["score"]),
        "subject_b_per_probe": b_breakdown,
        "alignment_weight_space": alignment_rows,
        "monkey_classes": MONKEY_CLASSES,
        "monkey_label_id_map": MONKEY_LABEL_ID,
        "n_total_classes": N_TOTAL_CLASSES,
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"Saved results.json → {args.output_dir}")

    np.savez_compressed(
        os.path.join(args.output_dir, "predictions.npz"),
        allen_test_logits=allen_test_logits,
        allen_test_labels=allen_test_labels,
        monkey_b_logits=monkey_b_logits,
        monkey_b_labels=monkey_b_labels,
        alignment_W=align_W,
        monkey_classes=np.array(MONKEY_CLASSES),
        allen_acrs=np.array(
            [allen_id_to_acr.get(i, f"cls_{i}") for i in range(N_ALLEN_CLASSES)]),
    )
    log("DONE")


if __name__ == "__main__":
    main()
