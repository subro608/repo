#!/usr/bin/env python3
"""Embed Allen LP-eval test + IBL probe_val using TWO checkpoints:

  1. SSL ckpt backbone (best_valloss or best_probe) → embeddings (768-d)
  2. ft_gauss ckpt (backbone+head)                  → pred_xyz (µm CCF)

Both forward passes run over the SAME sampled rows so embeddings and
predictions align row-for-row. Saves one npz with both, plus 2 plotly HTMLs:

  pca3d_emb_allen_ibl.html  — PCA(3) on SSL embeddings, Allen vs IBL traces
  xyz3d_pred_allen_ibl.html — pred_xyz scatter in CCF µm space, Allen vs IBL traces
"""
import argparse
import glob
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio

BENCH_ROOT = Path(__file__).resolve().parent.parent
ALPHA_ROOT = BENCH_ROOT.parent
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(ALPHA_ROOT))

from backbones.wav2vec2_backbone import Wav2Vec2Backbone  # noqa: E402
from scripts.finetune_xyz_gaussian import GaussianXYZHead  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_backbone(ckpt_path, device, tag=""):
    log(f"Loading {tag} ckpt: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = dict(ckpt.get("config", {}))
    config["rand_init"] = True
    config["queue_size"] = 0
    backbone = Wav2Vec2Backbone(config)
    sd = ckpt.get("backbone_state_dict") or ckpt.get("model_state_dict") or ckpt
    missing, unexpected = backbone.load_state_dict(sd, strict=False)
    enc_missing = [k for k in missing if k.startswith("model.wav2vec2.encoder")]
    if enc_missing:
        raise RuntimeError(f"{tag} encoder weights missing ({len(enc_missing)})")
    log(f"  {tag}: missing={len(missing)} unexpected={len(unexpected)} "
        f"epoch={ckpt.get('epoch') or ckpt.get('best_epoch')}")
    backbone.to(device).eval()
    return backbone, ckpt


def load_ft_gauss(ckpt_path, device):
    backbone, ckpt = load_backbone(ckpt_path, device, tag="ft_gauss")
    if "head_state_dict" not in ckpt:
        raise RuntimeError("ft_gauss ckpt missing 'head_state_dict'")
    head = GaussianXYZHead(input_dim=768)
    h_missing, h_unexpected = head.load_state_dict(ckpt["head_state_dict"], strict=True)
    log(f"  head: loaded (missing={len(h_missing)} unexpected={len(h_unexpected)})")
    head.to(device).eval()
    return backbone, head, ckpt


def resolve_coord_norm(ftg_ckpt, json_path):
    """Prefer ckpt's y_mean/y_std (source of truth); validate against JSON.

    If both are present and disagree by > 1e-3 relative, hard-fail — this
    means the JSON came from a different ft_gauss run and predictions would
    be silently wrong.
    """
    ck_mean = ftg_ckpt.get("y_mean")
    ck_std = ftg_ckpt.get("y_std")
    with open(json_path) as f:
        cn = json.load(f)
    js_mean = np.array(cn["y_mean"], dtype=np.float32)
    js_std = np.array(cn["y_std"], dtype=np.float32)

    if ck_mean is None or ck_std is None:
        log(f"  coord_norm: ckpt missing y_mean/y_std → using JSON {json_path}")
        return js_mean, js_std

    ck_mean = np.array(ck_mean, dtype=np.float32)
    ck_std = np.array(ck_std, dtype=np.float32)

    rel_mean = np.max(np.abs(ck_mean - js_mean) / (np.abs(ck_mean) + 1e-9))
    rel_std = np.max(np.abs(ck_std - js_std) / (np.abs(ck_std) + 1e-9))
    if rel_mean > 1e-3 or rel_std > 1e-3:
        raise RuntimeError(
            f"coord_norm mismatch between ckpt and JSON:\n"
            f"  ckpt y_mean={ck_mean}  json y_mean={js_mean}  rel={rel_mean:.4g}\n"
            f"  ckpt y_std={ck_std}    json y_std={js_std}    rel={rel_std:.4g}\n"
            f"  ckpt={'(from ftg ckpt)'}  json={json_path}"
        )
    log(f"  coord_norm: ckpt matches JSON (rel_mean={rel_mean:.2e}, "
        f"rel_std={rel_std:.2e}); using ckpt values")
    return ck_mean, ck_std


def load_split_samples(split_dir, max_samples=None, seed=42, tag="split"):
    files = sorted(glob.glob(os.path.join(split_dir, "samples_*.pkl")))
    if not files:
        raise FileNotFoundError(f"No samples_*.pkl under {split_dir}")
    log(f"{tag} {split_dir}: {len(files)} files")
    out = []
    for fp in files:
        with open(fp, "rb") as f:
            data = pickle.load(f)
        for s in data:
            sig, meta, hier, xyz = s[0], s[1], s[2], (s[3] if len(s) > 3 else (0, 0, 0))
            if len(xyz) != 3:
                raise ValueError(f"{tag}: sample xyz has length {len(xyz)} (expected 3)")
            fid = hier.get("fine_id")
            out.append((np.asarray(sig, dtype=np.float32), str(meta),
                        str(hier.get("fine_acr", "?")),
                        int(fid) if fid is not None else -1,
                        tuple(float(v) for v in xyz)))
    log(f"  total kept: {len(out)}")
    if max_samples and len(out) > max_samples:
        rng = random.Random(seed)
        out = rng.sample(out, max_samples)
        log(f"  subsampled → {len(out)}")
    return out


@torch.no_grad()
def forward_signals(backbone, head, signals, src_sr, device,
                    y_mean_np=None, y_std_np=None, batch_size=64):
    """Run one combined forward pass: returns (embeddings, pred_xyz).

    `y_mean_np`/`y_std_np` only required when `head` is not None.
    """
    if head is not None and (y_mean_np is None or y_std_np is None):
        raise ValueError("forward_signals: head set but y_mean/y_std missing")
    if not signals:
        return (np.empty((0, 768), dtype=np.float32),
                np.empty((0, 3), dtype=np.float32))
    embs, mus = [], []
    total = (len(signals) + batch_size - 1) // batch_size
    for i in range(0, len(signals), batch_size):
        batch = np.stack(signals[i:i + batch_size])
        wav = torch.tensor(batch, dtype=torch.float32, device=device)
        if src_sr != 16000:
            wav = torchaudio.functional.resample(wav, src_sr, 16000)
        emb = backbone.encode(wav)
        embs.append(emb.cpu().numpy().astype(np.float32))
        if head is not None:
            mu, _ = head(emb)
            mus.append(mu.cpu().numpy().astype(np.float32))
        if (i // batch_size) % 25 == 0:
            log(f"    batch {i // batch_size + 1}/{total}")
    embs = np.concatenate(embs, 0)
    if head is not None:
        mu_norm = np.concatenate(mus, 0)
        pred_xyz = mu_norm * y_std_np[None, :] + y_mean_np[None, :]
        return embs, pred_xyz.astype(np.float32)
    return embs, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssl_ckpt", required=True,
                    help="SSL ckpt for embedding pass (best_valloss or best_probe)")
    ap.add_argument("--ftg_ckpt", required=True,
                    help="ft_gauss ckpt (backbone+head) for pred_xyz")
    ap.add_argument("--coord_norm", required=True,
                    help="coord_normalization.json from same ft_gauss run; "
                         "validated against ckpt y_mean/y_std and overridden if "
                         "ckpt has them.")
    ap.add_argument("--allen_split_dir", required=True)
    ap.add_argument("--ibl_split_dir", required=True)
    ap.add_argument("--allen_max_samples", type=int, default=15000)
    ap.add_argument("--ibl_max_samples", type=int, default=15000)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--sample_rate", type=int, default=1250)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    log(f"Coord norm JSON: {args.coord_norm} (resolved against ft_gauss ckpt at load time)")

    # Sample once, deterministic, used for BOTH forward passes
    allen = load_split_samples(args.allen_split_dir,
                               max_samples=args.allen_max_samples,
                               seed=args.seed, tag="Allen")
    ibl = load_split_samples(args.ibl_split_dir,
                             max_samples=args.ibl_max_samples,
                             seed=args.seed, tag="IBL")
    allen_signals = [s[0] for s in allen]
    ibl_signals = [s[0] for s in ibl]

    # ---- Pass 1: SSL backbone → embeddings ----
    ssl_backbone, _ = load_backbone(args.ssl_ckpt, device, tag="SSL")
    log(f"SSL: embedding Allen ({len(allen_signals)})")
    allen_emb, _ = forward_signals(ssl_backbone, None, allen_signals,
                                   args.sample_rate, device,
                                   batch_size=args.batch_size)
    log(f"SSL: embedding IBL ({len(ibl_signals)})")
    ibl_emb, _ = forward_signals(ssl_backbone, None, ibl_signals,
                                 args.sample_rate, device,
                                 batch_size=args.batch_size)
    del ssl_backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- Pass 2: ft_gauss backbone+head → pred_xyz ----
    ftg_backbone, ftg_head, ftg_ckpt = load_ft_gauss(args.ftg_ckpt, device)
    y_mean_np, y_std_np = resolve_coord_norm(ftg_ckpt, args.coord_norm)
    log(f"Coord norm (final): y_mean={y_mean_np}  y_std={y_std_np}")
    log(f"ft_gauss: predicting Allen ({len(allen_signals)})")
    _, allen_pred_xyz = forward_signals(ftg_backbone, ftg_head, allen_signals,
                                        args.sample_rate, device,
                                        y_mean_np, y_std_np, args.batch_size)
    log(f"ft_gauss: predicting IBL ({len(ibl_signals)})")
    _, ibl_pred_xyz = forward_signals(ftg_backbone, ftg_head, ibl_signals,
                                      args.sample_rate, device,
                                      y_mean_np, y_std_np, args.batch_size)
    del ftg_backbone, ftg_head

    # Sanity: per-axis err on Allen (true xyz exists)
    a_xyz = np.array([s[4] for s in allen], dtype=np.float32)
    eu = np.linalg.norm(allen_pred_xyz - a_xyz, axis=1)
    log(f"Allen pred_xyz vs label: mean_eu={eu.mean():.0f}µm  median={np.median(eu):.0f}µm")

    npz = os.path.join(args.output_dir, "embeddings_with_pred.npz")
    np.savez_compressed(
        npz,
        allen_embeddings=allen_emb,
        allen_pred_xyz=allen_pred_xyz,
        allen_xyz=a_xyz,
        allen_fine_acr=np.array([s[2] for s in allen], dtype=str),
        allen_fine_id=np.array([s[3] for s in allen], dtype=np.int64),
        allen_meta=np.array([s[1] for s in allen], dtype=str),
        ibl_embeddings=ibl_emb,
        ibl_pred_xyz=ibl_pred_xyz,
        ibl_xyz=np.array([s[4] for s in ibl], dtype=np.float32),
        ibl_fine_acr=np.array([s[2] for s in ibl], dtype=str),
        ibl_fine_id=np.array([s[3] for s in ibl], dtype=np.int64),
        ibl_meta=np.array([s[1] for s in ibl], dtype=str),
        ssl_ckpt_path=np.array(args.ssl_ckpt),
        ftg_ckpt_path=np.array(args.ftg_ckpt),
        coord_norm_path=np.array(args.coord_norm),
        y_mean=y_mean_np,
        y_std=y_std_np,
    )
    log(f"Saved {npz}  allen={allen_emb.shape}  ibl={ibl_emb.shape}")
    log("DONE")


if __name__ == "__main__":
    main()
