"""Embed Allen LP-eval + IBL probe_val through a single w2v2 checkpoint.

Both datasets are mouse LFP @ 1250 Hz, sample format:
    (signal[3750], meta_str, hierarchy_dict, coords[xyz])
where hierarchy_dict contains `fine_acr`, `fine_id`, `max_depth`.

Outputs ``embeddings.npz`` with:
    allen_embeddings (N_a, 768), allen_fine_acr, allen_fine_id, allen_xyz, allen_meta
    ibl_embeddings  (N_i, 768), ibl_fine_acr, ibl_fine_id, ibl_xyz, ibl_meta
(source tag is reconstructed at plot time from array lengths.)
"""
import argparse
import glob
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


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_backbone(ckpt_path, device):
    log(f"Loading ckpt: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = dict(ckpt.get("config", {}))
    config["rand_init"] = True
    config["queue_size"] = 0
    backbone = Wav2Vec2Backbone(config)
    sd = ckpt.get("backbone_state_dict") or ckpt.get("model_state_dict") or ckpt
    missing, unexpected = backbone.load_state_dict(sd, strict=False)
    enc_missing = [k for k in missing if k.startswith("model.wav2vec2.encoder")]
    if enc_missing:
        raise RuntimeError(f"Encoder weights missing ({len(enc_missing)})")
    log(f"  missing={len(missing)} unexpected={len(unexpected)} "
        f"epoch={ckpt.get('epoch')} probe_acc={ckpt.get('probe_acc')}")
    backbone.to(device).eval()
    return backbone


def load_shared_fine_ids(path):
    if not path or not os.path.exists(path):
        return None
    fids = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                fids.add(int(line.split("\t")[0]))
            except (ValueError, IndexError):
                continue
    log(f"  {len(fids)} fine_ids from {os.path.basename(path)}")
    return fids


def load_split_samples(split_dir, allowed_fine_ids=None, max_samples=None,
                       seed=42, tag="split"):
    """Load compact-split samples: (signal, meta_str, hier, coords)."""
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
            fid = hier.get("fine_id")
            if allowed_fine_ids is not None and fid not in allowed_fine_ids:
                continue
            out.append((np.asarray(sig, dtype=np.float32), str(meta),
                        str(hier.get("fine_acr", "?")), int(fid) if fid is not None else -1,
                        tuple(float(v) for v in xyz)))
    log(f"  total kept: {len(out)}")
    if max_samples and len(out) > max_samples:
        rng = random.Random(seed)
        out = rng.sample(out, max_samples)
        log(f"  subsampled → {len(out)}")
    return out


@torch.no_grad()
def embed_signals(backbone, signals, src_sr, device, batch_size=64):
    if not signals:
        return np.empty((0, 768), dtype=np.float32)
    out = []
    total = (len(signals) + batch_size - 1) // batch_size
    for i in range(0, len(signals), batch_size):
        batch = np.stack(signals[i:i + batch_size])
        wav = torch.tensor(batch, dtype=torch.float32, device=device)
        if src_sr != 16000:
            wav = torchaudio.functional.resample(wav, src_sr, 16000)
        emb = backbone.encode(wav)
        out.append(emb.cpu().numpy())
        if (i // batch_size) % 25 == 0:
            log(f"    batch {i // batch_size + 1}/{total}")
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--allen-split-dir", required=True,
                    help="Allen LP-eval compact split dir (e.g. .../compact_atlas_lp_eval/test)")
    ap.add_argument("--ibl-split-dir", required=True,
                    help="IBL compact split dir (e.g. .../eval_v2_100k/probe_val)")
    ap.add_argument("--shared-fine-ids", default=None,
                    help="Restrict IBL to these fine_ids (309 whitelist)")
    ap.add_argument("--allen-max-samples", type=int, default=15000)
    ap.add_argument("--ibl-max-samples", type=int, default=15000)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--sample-rate", type=int, default=1250)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    backbone = load_backbone(args.checkpoint, device)
    allowed = load_shared_fine_ids(args.shared_fine_ids)

    allen = load_split_samples(args.allen_split_dir, allowed_fine_ids=None,
                               max_samples=args.allen_max_samples,
                               seed=args.seed, tag="Allen")
    ibl = load_split_samples(args.ibl_split_dir, allowed_fine_ids=allowed,
                             max_samples=args.ibl_max_samples,
                             seed=args.seed, tag="IBL")

    log(f"Embedding Allen ({len(allen)}) ...")
    allen_emb = embed_signals(backbone, [s[0] for s in allen], args.sample_rate,
                              device, args.batch_size)
    log(f"Embedding IBL ({len(ibl)}) ...")
    ibl_emb = embed_signals(backbone, [s[0] for s in ibl], args.sample_rate,
                            device, args.batch_size)

    npz = os.path.join(args.output_dir, "embeddings.npz")
    np.savez_compressed(
        npz,
        allen_embeddings=allen_emb,
        allen_fine_acr=np.array([s[2] for s in allen], dtype=str),
        allen_fine_id=np.array([s[3] for s in allen], dtype=np.int64),
        allen_xyz=np.array([s[4] for s in allen], dtype=np.float32),
        allen_meta=np.array([s[1] for s in allen], dtype=str),
        ibl_embeddings=ibl_emb,
        ibl_fine_acr=np.array([s[2] for s in ibl], dtype=str),
        ibl_fine_id=np.array([s[3] for s in ibl], dtype=np.int64),
        ibl_xyz=np.array([s[4] for s in ibl], dtype=np.float32),
        ibl_meta=np.array([s[1] for s in ibl], dtype=str),
    )
    log(f"Saved {npz}  "
        f"allen={allen_emb.shape}  ibl={ibl_emb.shape}")
    log("DONE")


if __name__ == "__main__":
    main()
