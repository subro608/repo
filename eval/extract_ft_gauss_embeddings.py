#!/usr/bin/env python3
"""Extract fine-tuned backbone embeddings after ft_gauss training.

Loads `best_gaussian_xyz_model.pt`, reconstructs the backbone + Gaussian head,
runs backbone.encode(waveforms) on lp_eval train/val/test folds, saves
embeddings .npz files alongside the SSL embeddings.
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio
import yaml
from torch.utils.data import DataLoader

ALPHA_ROOT = "${REPO_ROOT}"
sys.path.insert(0, ALPHA_ROOT)
sys.path.insert(0, os.path.join(ALPHA_ROOT, "Lfp2vec_benchmarks"))

# Import backbones BEFORE lazyloader_dataset (numpy shim ordering issue)
from backbones import get_backbone  # noqa: E402
from blind_localization.data.lazyloader_dataset import CompactDataset  # noqa: E402

LP_EVAL_DIR = f"{ALPHA_ROOT}/blind_localization/data/atlas_data/compact_atlas_lp_eval"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def preprocess_batch(waveforms, needs_resample):
    if needs_resample:
        waveforms = torchaudio.functional.resample(
            waveforms, orig_freq=1250, new_freq=16000
        )
    return waveforms


def make_dl(split_dir, batch_size, num_workers):
    ds = CompactDataset(split_dir, include_labels=True, gpu_resample=True, atlas_depth=9)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )


@torch.no_grad()
def extract(model_backbone, dl, needs_resample):
    model_backbone.eval()
    embs, lbls, crds = [], [], []
    for batch in dl:
        w, y, c = batch[0], batch[1], batch[2]
        w = w.float().to(DEVICE, non_blocking=True)
        w = preprocess_batch(w, needs_resample)
        emb = model_backbone.encode(w)
        embs.append(emb.cpu().numpy().astype(np.float32))
        lbls.append(y.numpy())
        crds.append(c.numpy().astype(np.float32))
    return (np.concatenate(embs, 0),
            np.concatenate(lbls, 0),
            np.concatenate(crds, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",
                    default="${RESULTS_DIR}/Neurips_2026/w2v2_240k_probe_dist_v2_matched/finetune_gaussian/best_gaussian_xyz_model.pt")
    ap.add_argument("--config",
                    default=f"{ALPHA_ROOT}/Lfp2vec_benchmarks/configs/wav2vec2_probe_dist_v2_embedonly_full.yaml")
    ap.add_argument("--backbone", default="wav2vec2")
    ap.add_argument("--out_dir",
                    default="${RESULTS_DIR}/Neurips_2026/w2v2_240k_probe_dist_v2_matched/finetune_gaussian/embeddings")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[*] Device: {DEVICE}")
    print(f"[*] Loading config: {args.config}")
    with open(args.config) as f:
        config = yaml.safe_load(f)

    print(f"[*] Building backbone: {args.backbone}")
    backbone = get_backbone(args.backbone, config)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    bsd = ckpt["backbone_state_dict"]
    missing, unexpected = backbone.load_state_dict(bsd, strict=False)
    print(f"    loaded {len(bsd)} keys (missing={len(missing)}, unexpected={len(unexpected)})")
    if len(missing) > 0 or len(unexpected) > 0:
        raise RuntimeError(
            f"Backbone state_dict mismatch: missing={missing[:5]}... unexpected={unexpected[:5]}..."
        )
    print(f"    best_epoch={ckpt.get('best_epoch')}")
    backbone = backbone.to(DEVICE)
    needs_resample = backbone.needs_resampling

    splits = [("train_ft_gauss",      os.path.join(LP_EVAL_DIR, "train")),
              ("val_ft_gauss",        os.path.join(LP_EVAL_DIR, "val"))]
    for i in range(1, 6):
        splits.append((f"test_fold{i}_ft_gauss", os.path.join(LP_EVAL_DIR, f"test_fold{i}")))

    for name, sdir in splits:
        out = Path(args.out_dir) / f"{name}_emb.npz"
        if out.exists():
            print(f"[*] Skip (exists): {out.name}")
            continue
        print(f"[*] {name}: {sdir}")
        dl = make_dl(sdir, args.batch_size, args.num_workers)
        emb, lbl, crd = extract(backbone, dl, needs_resample)
        print(f"    emb={emb.shape}  lbl={lbl.shape}  crd={crd.shape}")
        np.savez(out, embeddings=emb, labels=lbl, coords=crd)
        print(f"    saved {out}")


if __name__ == "__main__":
    main()
