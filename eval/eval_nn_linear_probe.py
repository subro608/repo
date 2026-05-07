#!/usr/bin/env python3
"""IBL-style linear-probe eval on NeuroNexus 5-class region task.

Mirrors ibl's IBL methodology (frozen backbone + single nn.Linear probe)
applied to the 7 NN sessions (Cortex/CA1/CA2/CA3/DG). Splits = leave-one-
session-out: each session is held out as test; of the remaining 6, a
random-seeded 5-train / 1-val split early-stops the probe.

Backbone: 75K IBL pdm ckpt (default).
Decoder:  nn.Linear(768, 5) trained with cross-entropy on mean-pooled
          last_hidden_state. No fine-tuning of the backbone.

Optimization: embeddings are extracted ONCE per session (frozen backbone)
and cached to <out>/embeddings_cache.npz, then re-used across all 7 folds.

Outputs:
    <out>/nn_probe_results.json   per-fold + summary metrics
    <out>/predictions/<test>.npz  logits/labels/preds per held-out session
    <out>/embeddings_cache.npz    per-sample 768-d embeddings (one pass)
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
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
BENCH_ROOT = SCRIPT_DIR.parent
REPO_ROOT_DIR = BENCH_ROOT.parent
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(REPO_ROOT_DIR))

from backbones.wav2vec2_backbone import Wav2Vec2Backbone  # noqa: E402

NN_SESSIONS = [
    "AD_HF01_1", "AD_HF02_2", "AD_HF02_4",
    "AD_HF03_1", "AD_HF03_2", "NN_syn_01", "NN_syn_02",
]
CLASS_NAMES = ["Cortex", "CA1", "CA2", "CA3", "DG"]  # repo convention: 0=Cortex, 1=CA1, ..., 4=DG
NUM_CLASSES = 5

DEFAULT_CKPT = (
    os.path.expandvars("${IBL_DIR}/ray_results/benchmarks/"
    "w2v2_v2_crossneg_75k_chandist_s500_5653103/"
    "checkpoints/ssl_wav2vec2_best_valloss.pt")
)
DEFAULT_LFP_DIR = os.path.expandvars("${EXTERNAL_DATA_DIR}/region_decoding/data/Neuronexus/lfp")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Data ────────────────────────────────────────────────────────────────
def load_session(lfp_dir, session):
    fp = os.path.join(lfp_dir, f"{session}_lfp.pickle")
    with open(fp, "rb") as fh:
        data = pickle.load(fh)
    n = len(data)
    sigs = np.empty((n, 3750), dtype=np.float32)
    labs = np.empty(n, dtype=np.int64)
    for i, s in enumerate(data):
        x = np.asarray(s[0], dtype=np.float32)
        if x.shape[0] != 3750:
            x = x[:3750] if x.shape[0] > 3750 else np.pad(x, (0, 3750 - x.shape[0]))
        sigs[i] = x
        labs[i] = int(s[1])
    # Drop all-zero chunks (matches upstream preprocessing convention)
    keep = ~np.all(sigs == 0, axis=1)
    sigs, labs = sigs[keep], labs[keep]
    if labs.min() < 0 or labs.max() >= NUM_CLASSES:
        raise RuntimeError(f"{session}: labels out of range "
                           f"[{labs.min()}, {labs.max()}], expected 0..{NUM_CLASSES-1}")
    log(f"  {session}: N={len(sigs)}  classes={np.bincount(labs, minlength=NUM_CLASSES).tolist()}")
    return sigs, labs


# ── Backbone ────────────────────────────────────────────────────────────
def load_backbone(ckpt_path, device):
    log(f"backbone: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "backbone_state_dict" not in ck or "config" not in ck:
        raise RuntimeError("ckpt missing backbone_state_dict / config")
    cfg = dict(ck["config"])
    cfg["rand_init"] = True   # weights from ckpt; skip HF download
    cfg["queue_size"] = 0
    backbone = Wav2Vec2Backbone(cfg)
    missing, unexpected = backbone.load_state_dict(
        ck["backbone_state_dict"], strict=False)
    critical = (
        "model.wav2vec2.encoder",
        "model.wav2vec2.feature_extractor",
        "model.wav2vec2.feature_projection",
        "model.wav2vec2.masked_spec_embed",
    )
    crit_missing = [k for k in missing if k.startswith(critical)]
    if crit_missing:
        raise RuntimeError(
            f"Backbone missing critical keys ({len(crit_missing)}): "
            f"{crit_missing[:5]}")
    log(f"  loaded: missing={len(missing)} unexpected={len(unexpected)} "
        f"epoch={ck.get('epoch')}")
    backbone.to(device).eval()
    return backbone


@torch.no_grad()
def embed(backbone, signals, src_sr, device, batch_size=64):
    n = len(signals)
    out = np.empty((n, 768), dtype=np.float32)
    t0 = time.time()
    total = (n + batch_size - 1) // batch_size
    for i in range(0, n, batch_size):
        wav = torch.from_numpy(signals[i:i + batch_size]).to(device, non_blocking=True)
        if src_sr != 16000:
            wav = torchaudio.functional.resample(wav, src_sr, 16000)
        emb = backbone.encode(wav)
        if emb.ndim == 3:                # (B, T, D) → mean over time
            emb = emb.mean(dim=1)
        out[i:i + len(wav)] = emb.cpu().numpy()
        bi = i // batch_size + 1
        if bi % 50 == 0 or bi == total:
            dt = time.time() - t0
            log(f"    embed {bi}/{total}  {dt:.1f}s  ({(i+len(wav))/dt:.0f}/s)")
    return out


def get_or_build_embeddings(cache_path, lfp_dir, sessions, ckpt_path, src_sr, device):
    fingerprint = f"{os.path.abspath(ckpt_path)}|sr={src_sr}|sessions={','.join(sessions)}"
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        cached_fp = str(z["fingerprint"]) if "fingerprint" in z.files else ""
        if cached_fp == fingerprint:
            log(f"loading cached embeddings: {cache_path}")
            return {s: (z[f"emb_{s}"], z[f"lab_{s}"]) for s in sessions}
        raise RuntimeError(
            f"Cache fingerprint mismatch at {cache_path}.\n"
            f"  cached:   {cached_fp}\n  expected: {fingerprint}\n"
            f"Delete the cache or pick a different --out-dir.")

    backbone = load_backbone(ckpt_path, device)
    cache = {}
    for s in sessions:
        sigs, labs = load_session(lfp_dir, s)
        emb = embed(backbone, sigs, src_sr, device)
        cache[s] = (emb, labs)
    save_kwargs = {"fingerprint": np.array(fingerprint)}
    for s, (e, l) in cache.items():
        save_kwargs[f"emb_{s}"] = e
        save_kwargs[f"lab_{s}"] = l
    np.savez_compressed(cache_path, **save_kwargs)
    log(f"cached embeddings → {cache_path}")
    del backbone
    torch.cuda.empty_cache()
    return cache


# ── Linear probe ────────────────────────────────────────────────────────
def train_probe(emb_tr, lab_tr, emb_va, lab_va, emb_te, lab_te,
                device, epochs=200, lr=1e-3, weight_decay=1e-4,
                batch_size=512, patience=20, seed=42):
    torch.manual_seed(seed)
    probe = nn.Linear(768, NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)

    Xtr = torch.from_numpy(emb_tr).to(device)
    ytr = torch.from_numpy(lab_tr).to(device)
    Xva = torch.from_numpy(emb_va).to(device)
    yva = torch.from_numpy(lab_va).to(device)
    Xte = torch.from_numpy(emb_te).to(device)
    yte_np = lab_te

    best_va_loss = float("inf")
    best_state = None
    bad = 0
    n_tr = len(Xtr)
    for ep in range(epochs):
        probe.train()
        perm = torch.randperm(n_tr, device=device)
        ep_loss = 0.0
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            logits = probe(Xtr[idx])
            loss = F.cross_entropy(logits, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(idx)
        ep_loss /= n_tr

        probe.eval()
        with torch.no_grad():
            va_logits = probe(Xva)
            va_loss = F.cross_entropy(va_logits, yva).item()
            va_acc = (va_logits.argmax(1) == yva).float().mean().item()

        if va_loss < best_va_loss - 1e-5:
            best_va_loss = va_loss
            best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            log(f"    early stop @ ep{ep+1}  best_va_loss={best_va_loss:.4f}")
            break
        if (ep + 1) % 25 == 0:
            log(f"    ep{ep+1:3d}  tr_loss={ep_loss:.4f}  va_loss={va_loss:.4f}  va_acc={va_acc:.3f}")

    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        te_logits = probe(Xte).cpu().numpy()
    preds = te_logits.argmax(1)
    acc = float((preds == yte_np).mean())
    bal = float(balanced_accuracy_score(yte_np, preds))
    cm = confusion_matrix(yte_np, preds, labels=list(range(NUM_CLASSES))).tolist()
    return {
        "test_acc": acc,
        "test_bal_acc": bal,
        "confusion_matrix": cm,
        "best_va_loss": float(best_va_loss),
        "logits": te_logits,
        "preds": preds,
    }


# ── Main ────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--lfp-dir", default=DEFAULT_LFP_DIR)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sample-rate", type=int, default=1250)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)
    log(f"out dir: {out_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device: {device}")

    cache_path = out_dir / "embeddings_cache.npz"
    cache = get_or_build_embeddings(
        cache_path, args.lfp_dir, NN_SESSIONS, args.ckpt, args.sample_rate, device)

    fold_results = []
    for test_sess in NN_SESSIONS:
        log(f"\n=== fold: test={test_sess} ===")
        rest = [s for s in NN_SESSIONS if s != test_sess]
        rng = random.Random(args.seed)
        rng.shuffle(rest)
        train_sess = rest[:5]
        val_sess = rest[5:]
        log(f"  train sessions: {train_sess}")
        log(f"  val   sessions: {val_sess}")

        emb_tr = np.concatenate([cache[s][0] for s in train_sess], axis=0)
        lab_tr = np.concatenate([cache[s][1] for s in train_sess], axis=0)
        emb_va = np.concatenate([cache[s][0] for s in val_sess], axis=0)
        lab_va = np.concatenate([cache[s][1] for s in val_sess], axis=0)
        emb_te, lab_te = cache[test_sess]

        log(f"  sizes: train={len(emb_tr)} val={len(emb_va)} test={len(emb_te)}")
        log(f"  train class dist: {np.bincount(lab_tr, minlength=NUM_CLASSES).tolist()}")
        log(f"  test  class dist: {np.bincount(lab_te, minlength=NUM_CLASSES).tolist()}")

        res = train_probe(
            emb_tr, lab_tr, emb_va, lab_va, emb_te, lab_te, device,
            epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
            patience=args.patience, seed=args.seed)

        log(f"  → test_acc={res['test_acc']:.4f}  test_bal_acc={res['test_bal_acc']:.4f}")

        np.savez_compressed(
            pred_dir / f"{test_sess}.npz",
            logits=res["logits"], preds=res["preds"], labels=lab_te,
            train_sessions=np.array(train_sess), val_sessions=np.array(val_sess),
        )
        fold_results.append({
            "test_session": test_sess,
            "train_sessions": train_sess,
            "val_sessions": val_sess,
            "n_train": int(len(emb_tr)),
            "n_val": int(len(emb_va)),
            "n_test": int(len(emb_te)),
            "test_acc": res["test_acc"],
            "test_bal_acc": res["test_bal_acc"],
            "best_va_loss": res["best_va_loss"],
            "confusion_matrix": res["confusion_matrix"],
        })

    summary = {
        "ckpt": args.ckpt,
        "class_names": CLASS_NAMES,
        "n_folds": len(fold_results),
        "mean_test_acc":     float(np.mean([f["test_acc"] for f in fold_results])),
        "std_test_acc":      float(np.std([f["test_acc"] for f in fold_results])),
        "mean_test_bal_acc": float(np.mean([f["test_bal_acc"] for f in fold_results])),
        "std_test_bal_acc":  float(np.std([f["test_bal_acc"] for f in fold_results])),
        "folds": fold_results,
        "args": vars(args),
    }
    with open(out_dir / "nn_probe_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    log(f"\nSUMMARY:  mean_acc={summary['mean_test_acc']:.4f} ± {summary['std_test_acc']:.4f}  "
        f"mean_bal_acc={summary['mean_test_bal_acc']:.4f} ± {summary['std_test_bal_acc']:.4f}")
    log(f"results → {out_dir / 'nn_probe_results.json'}")


if __name__ == "__main__":
    main()
