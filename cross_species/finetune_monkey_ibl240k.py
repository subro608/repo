#!/usr/bin/env python3
"""Monkey 4-class fine-tune from IBL 240k crossneg backbone.

Same Subject A → Subject B design as finetune_monkey_only.py, but:
  - Initializes from IBL-trained w2v2 ckpt (crossneg_240k_5020333).
  - Evaluates Subject B every epoch (not only at the end).
  - Saves pre-head 768-d embeddings for Subject A val + Subject B test
    every epoch as .npz (fp16).

Label space (4 classes, alphabetical):
  0 = area_45
  1 = area_46
  2 = area_8        (merges area_8_dlPFC + area_8_medial + area_8_posterior)
  3 = area_9|46
  -1 = OOD (Subject B anterior_to_FEF; never in train)

Usage (inside w2v2_cuda_cu128_np2.sif):
    python3 finetune_monkey_ibl240k.py \\
        --backbone-ckpt ${IBL_DIR}/ray_results/benchmarks/\\
w2v2_v2_crossneg_240k_5020333/checkpoints/ssl_wav2vec2_best.pt \\
        --config pretraining/configs/wav2vec2_probe_dist_v2_embedonly_full.yaml \\
        --output-dir ${RESULTS_DIR}/Neurips_2026/monkey_only_ibl240k_crossneg/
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


# ── Monkey loader / dataset ──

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


def build_probe_idx(chunks):
    """Return [N] int32 array mapping each sample in ConcatDataset(chunks) to its probe index."""
    idx = []
    for i, chunk in enumerate(chunks):
        idx.extend([i] * len(chunk))
    return np.asarray(idx, dtype=np.int32)


def chunks_to_probe_info(chunks):
    return [
        {
            "probe_idx": i,
            "pair": c.pair,
            "imec": c.imec,
            "raw_area": c.raw_area,
            "canonical_class": c.canonical_class,
            "label_id": int(c.label_id),
            "n_samples": len(c),
        }
        for i, c in enumerate(chunks)
    ]


# ── Backbone loader ──

def build_backbone(ckpt_path, config_path, device, rand_init=False):
    if rand_init:
        log("Loading backbone RAND-INIT (no ckpt)")
    else:
        log(f"Loading backbone ckpt: {ckpt_path}")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["rand_init"] = True
    cfg["queue_size"] = 0
    backbone = Wav2Vec2Backbone(cfg).to(device)
    if rand_init:
        return backbone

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
def evaluate(backbone, head, loader, device, tag="", return_emb=False, crit=None):
    backbone.eval(); head.eval()
    all_logits, all_labels, all_emb = [], [], []
    loss_sum, loss_n = 0.0, 0
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0], batch[1]
            x = x.to(device, non_blocking=True)
            emb = backbone.encode(x)
            logits = head(emb)
            if crit is not None:
                y_dev = y.to(device, non_blocking=True)
                mask = y_dev >= 0
                if mask.any():
                    l = crit(logits[mask], y_dev[mask])
                    loss_sum += float(l) * int(mask.sum().item())
                    loss_n += int(mask.sum().item())
            all_logits.append(logits.cpu().numpy())
            all_labels.append(y.numpy())
            if return_emb:
                all_emb.append(emb.detach().cpu().to(torch.float16).numpy())
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    mean_loss = (loss_sum / loss_n) if loss_n > 0 else float("nan")
    log(f"  [{tag}] eval done: N={len(logits)} ({time.time()-t0:.1f}s)")
    if return_emb:
        emb = np.concatenate(all_emb, axis=0)
        return logits, labels, emb, mean_loss
    return logits, labels, mean_loss


def save_epoch_embeddings(path, emb, labels, probe_idx, split, epoch):
    np.savez_compressed(
        path,
        emb=emb,              # [N, 768] fp16
        labels=labels,        # [N] int64
        probe_idx=probe_idx,  # [N] int32
        split=np.array(split),
        epoch=np.int32(epoch),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone-ckpt", default="",
                   help="Backbone ckpt; ignored when --rand-init.")
    p.add_argument("--rand-init", action="store_true",
                   help="Skip ckpt; build backbone from --config alone "
                        "(random init, for from-scratch comparison).")
    p.add_argument("--config", default=os.path.join(
        BENCH_ROOT, "configs/wav2vec2_probe_dist_v2_embedonly_full.yaml"))
    p.add_argument("--monkey-dir", default="${MONKEY_DIR}")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--lr-backbone", type=float, default=5e-6)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--freeze-backbone", action="store_true",
                   help="Freeze all backbone params; train head only.")
    p.add_argument("--unfreeze-top-k-layers", type=int, default=-1,
                   help="If >=0, freeze EVERYTHING in backbone except the "
                        "top-k transformer encoder layers + head (CNN, "
                        "feature_projection, pos_conv, encoder.layer_norm "
                        "all stay frozen even when k = num_layers). "
                        "Backbone runs in eval() mode (dropout disabled in "
                        "frozen path). -1 disables this branch entirely "
                        "(full backbone unfrozen, train() mode). Ignored "
                        "if --freeze-backbone is set.")
    p.add_argument("--cnn-frozen", action="store_true",
                   help="Freeze ONLY the CNN feature extractor and "
                        "feature_projection; train all 12 transformer "
                        "encoder layers + pos_conv + encoder.layer_norm "
                        "+ head. Standard ft_gauss convention. Backbone "
                        "stays in train() mode. Mutually exclusive with "
                        "--freeze-backbone and --unfreeze-top-k-layers.")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--monkey-val-frac", type=float, default=0.1)
    p.add_argument("--per-class-budget", type=int, default=23579)
    p.add_argument("--monkey-samples-per-probe-b", type=int, default=6000)
    p.add_argument("--save-every-n-epochs", type=int, default=1,
                   help="Save per-epoch embeddings every N epochs (1=all).")
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    emb_dir = os.path.join(args.output_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)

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

    # Persist probe metadata & per-sample probe_idx mappings once.
    val_probe_idx = build_probe_idx(val_chunks)
    test_probe_idx = build_probe_idx(test_chunks)
    probe_info = {
        "monkey_a_val": chunks_to_probe_info(val_chunks),
        "monkey_b_test": chunks_to_probe_info(test_chunks),
        "monkey_classes": MONKEY_CLASSES,
        "monkey_label_id_map": MONKEY_LABEL_ID,
    }
    with open(os.path.join(args.output_dir, "probe_info.json"), "w") as f:
        json.dump(probe_info, f, indent=2)
    np.save(os.path.join(emb_dir, "val_probe_idx.npy"), val_probe_idx)
    np.save(os.path.join(emb_dir, "test_probe_idx.npy"), test_probe_idx)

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
    if not args.rand_init and not args.backbone_ckpt:
        raise SystemExit("--backbone-ckpt is required unless --rand-init.")
    backbone = build_backbone(args.backbone_ckpt, args.config, device,
                              rand_init=args.rand_init)
    head = nn.Linear(768, N_CLASSES).to(device)
    nn.init.xavier_uniform_(head.weight); nn.init.zeros_(head.bias)

    n_modes = sum(int(x) for x in [
        args.freeze_backbone,
        args.unfreeze_top_k_layers >= 0,
        args.cnn_frozen,
    ])
    if n_modes > 1:
        raise SystemExit(
            "Pass at most one of: --freeze-backbone, "
            "--unfreeze-top-k-layers, --cnn-frozen."
        )

    if args.freeze_backbone:
        for p_ in backbone.parameters():
            p_.requires_grad = False
        backbone.eval()
        log("Backbone FROZEN (requires_grad=False, eval mode)")
    elif args.cnn_frozen:
        n_cnn = 0
        for name, p_ in backbone.named_parameters():
            if "feature_extractor" in name or "feature_projection" in name:
                p_.requires_grad = False
                n_cnn += 1
            else:
                p_.requires_grad = True
        log(f"Backbone CNN-FROZEN: feature_extractor + feature_projection "
            f"frozen ({n_cnn} param tensors); all transformer layers + "
            f"pos_conv + encoder.layer_norm trainable")
    elif args.unfreeze_top_k_layers >= 0:
        import re as _re
        k = args.unfreeze_top_k_layers
        # Discover total transformer layers from param names
        layer_ids = set()
        for name, _ in backbone.named_parameters():
            m = _re.search(r"encoder\.layers\.(\d+)\.", name)
            if m:
                layer_ids.add(int(m.group(1)))
        n_layers = (max(layer_ids) + 1) if layer_ids else 0
        unfreeze_from = max(0, n_layers - k)  # inclusive lower bound
        n_trainable_layers = 0
        for name, p_ in backbone.named_parameters():
            keep_grad = False
            m = _re.search(r"encoder\.layers\.(\d+)\.", name)
            if m and int(m.group(1)) >= unfreeze_from:
                keep_grad = True
            p_.requires_grad = keep_grad
        n_trainable_layers = max(0, n_layers - unfreeze_from)
        log(f"Backbone PARTIAL: total_layers={n_layers}, "
            f"unfreeze_top_k={k} → trainable layers "
            f"[{unfreeze_from}..{n_layers - 1}] "
            f"({n_trainable_layers} layers); CNN/feature_projection/"
            f"pos_conv/layer_norm all FROZEN")

    n_bb = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    n_head = sum(p.numel() for p in head.parameters())
    log(f"Backbone trainable params: {n_bb:,}  Head params: {n_head:,}")

    param_groups = [
        {"params": head.parameters(), "lr": args.lr_head,
         "weight_decay": args.weight_decay},
    ]
    if not args.freeze_backbone:
        bb_trainable = [p_ for p_ in backbone.parameters() if p_.requires_grad]
        if len(bb_trainable) > 0:
            param_groups.insert(0, {
                "params": bb_trainable, "lr": args.lr_backbone,
                "weight_decay": args.weight_decay,
            })
    opt = torch.optim.AdamW(param_groups)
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
        "val_loss": [], "test_loss": [],
        "monkey_a_val_bal_acc": [],
        "monkey_b_bal_acc_in_dist": [],
    }
    best_train_loss = float("inf")
    best_val_loss = float("inf")
    best_test_loss = float("inf")
    ckpt_paths = {
        "train_loss": os.path.join(args.output_dir, "best_train_loss.pt"),
        "val_loss": os.path.join(args.output_dir, "best_val_loss.pt"),
        "test_loss": os.path.join(args.output_dir, "best_test_loss.pt"),
    }
    # Canonical "best" for in-script final eval = lowest val_loss.
    best_path = ckpt_paths["val_loss"]

    partial_unfreeze = (
        not args.freeze_backbone and not args.cnn_frozen
        and args.unfreeze_top_k_layers >= 0
    )
    for epoch in range(args.epochs):
        if args.freeze_backbone or partial_unfreeze:
            backbone.eval()
        else:
            # full FT or cnn_frozen: backbone in train() mode (dropout on)
            backbone.train()
        head.train()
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
            clip_params = [p_ for p_ in
                           (list(backbone.parameters())
                            + list(head.parameters()))
                           if p_.requires_grad]
            torch.nn.utils.clip_grad_norm_(clip_params, args.grad_clip)
            opt.step(); sched.step()
            with torch.no_grad():
                ep_loss += float(loss) * len(x)
                ep_correct += int((logits.argmax(1) == y).sum().item())
                ep_total += len(x)
            if step % 100 == 0:
                lrs = [pg["lr"] for pg in opt.param_groups]
                lr_str = "[" + ", ".join(f"{lr:.2e}" for lr in lrs) + "]"
                log(f"  ep{epoch} step {step}/{len(train_loader)} "
                    f"loss={loss.item():.4f} acc={ep_correct/max(ep_total,1):.3f} "
                    f"lr={lr_str}")

        train_loss = ep_loss / max(ep_total, 1)
        train_acc = ep_correct / max(ep_total, 1)

        save_emb = ((epoch + 1) % args.save_every_n_epochs == 0) or \
                   (epoch == args.epochs - 1)

        val_logits, val_labels, val_emb, val_loss = evaluate(
            backbone, head, val_loader, device,
            tag=f"monkey_A_val_ep{epoch}", return_emb=True, crit=crit)
        val_preds = val_logits.argmax(axis=1)
        val_bal = balanced_accuracy_score(val_labels, val_preds)

        b_logits, b_labels, b_emb, test_loss = evaluate(
            backbone, head, test_loader, device,
            tag=f"monkey_B_ep{epoch}", return_emb=True, crit=crit)
        b_preds = b_logits.argmax(axis=1)
        in_mask = b_labels >= 0
        if in_mask.any():
            b_bal = balanced_accuracy_score(b_labels[in_mask], b_preds[in_mask])
        else:
            b_bal = float("nan")

        if save_emb:
            save_epoch_embeddings(
                os.path.join(emb_dir, f"monkey_a_val_ep{epoch:03d}.npz"),
                val_emb, val_labels, val_probe_idx, "monkey_a_val", epoch,
            )
            save_epoch_embeddings(
                os.path.join(emb_dir, f"monkey_b_test_ep{epoch:03d}.npz"),
                b_emb, b_labels, test_probe_idx, "monkey_b_test", epoch,
            )

        elapsed = time.time() - t0
        log(f"Ep{epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"test_loss={test_loss:.4f} train_acc={train_acc:.3f} "
            f"monkey_A_val={val_bal:.4f} monkey_B={b_bal:.4f} "
            f"({elapsed:.1f}s)")

        history["epoch"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(
            float(val_loss) if not np.isnan(val_loss) else None)
        history["test_loss"].append(
            float(test_loss) if not np.isnan(test_loss) else None)
        history["monkey_a_val_bal_acc"].append(float(val_bal))
        history["monkey_b_bal_acc_in_dist"].append(
            float(b_bal) if not np.isnan(b_bal) else None)

        def _save_ckpt(path, tag, metric_name, metric_value):
            torch.save({
                "epoch": epoch,
                "backbone_state_dict": backbone.state_dict(),
                "head_state_dict": head.state_dict(),
                "score": float(metric_value),
                "selected_on": tag,
                "train_loss": float(train_loss),
                "val_loss": (float(val_loss)
                             if not np.isnan(val_loss) else None),
                "test_loss": (float(test_loss)
                              if not np.isnan(test_loss) else None),
                "monkey_a_val_bal_acc": float(val_bal),
                "monkey_b_bal_acc_in_dist": (
                    float(b_bal) if not np.isnan(b_bal) else None),
                "monkey_label_id_map": MONKEY_LABEL_ID,
            }, path)
            log(f"  ✓ saved {os.path.basename(path)}  "
                f"{metric_name}={metric_value:.4f}  "
                f"val_bal={val_bal:.4f} B_bal={b_bal:.4f}")

        if train_loss < best_train_loss:
            best_train_loss = train_loss
            _save_ckpt(ckpt_paths["train_loss"], "train_loss",
                       "train_loss", train_loss)
        if not np.isnan(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_ckpt(ckpt_paths["val_loss"], "val_loss",
                       "val_loss", val_loss)
        if not np.isnan(test_loss) and test_loss < best_test_loss:
            best_test_loss = test_loss
            _save_ckpt(ckpt_paths["test_loss"], "test_loss",
                       "test_loss", test_loss)

        with open(os.path.join(args.output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    # ── Final Subject B eval with best_val_loss checkpoint ──
    log("Loading best_val_loss.pt for final test ...")
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    backbone.load_state_dict(ckpt["backbone_state_dict"])
    head.load_state_dict(ckpt["head_state_dict"])

    b_logits, b_labels, final_test_loss = evaluate(
        backbone, head, test_loader, device, tag="monkey_B_final", crit=crit)
    b_preds = b_logits.argmax(axis=1)
    log(f"Final test_loss (best_val_loss ckpt): {final_test_loss:.4f}")

    in_mask = b_labels >= 0
    if in_mask.any():
        b_bal = balanced_accuracy_score(b_labels[in_mask], b_preds[in_mask])
    else:
        b_bal = float("nan")
    log(f"Subject B in-dist bal_acc (best ckpt): {b_bal:.4f}")

    # Per-probe breakdown
    probe_offsets, probe_info_list, offset = [], [], 0
    for chunk in test_chunks:
        probe_offsets.append((offset, offset + len(chunk)))
        probe_info_list.append((chunk.pair, chunk.imec, chunk.raw_area,
                                chunk.canonical_class))
        offset += len(chunk)

    def cls_name(cid):
        return MONKEY_CLASSES[int(cid)]

    b_breakdown = []
    for (lo, hi), (pair, imec, raw_area, canonical) in zip(
            probe_offsets, probe_info_list):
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

    confusion = None
    if in_mask.any():
        cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
        for t, p_ in zip(b_labels[in_mask], b_preds[in_mask]):
            cm[int(t), int(p_)] += 1
        confusion = cm.tolist()

    results = {
        "monkey_b_bal_acc_in_dist": (
            float(b_bal) if not np.isnan(b_bal) else None),
        "final_test_loss": (
            float(final_test_loss) if not np.isnan(final_test_loss) else None),
        "best_epoch": int(ckpt["epoch"]),
        "best_score": float(ckpt["score"]),
        "selected_on": ckpt.get("selected_on", "val_loss"),
        "subject_b_per_probe": b_breakdown,
        "subject_b_confusion_in_dist": confusion,
        "monkey_classes": MONKEY_CLASSES,
        "monkey_label_id_map": MONKEY_LABEL_ID,
        "n_classes": N_CLASSES,
        "backbone_ckpt": args.backbone_ckpt,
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
