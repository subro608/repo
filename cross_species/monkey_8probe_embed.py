"""Embed all 8 monkey probes (2 sessions × 4 imec) through a given w2v2 ckpt.

pair0 = session 251031: imec0=area_8_dlPFC, imec1=PMd, imec2=area_9|46, imec3=area_45
pair1 = session 251125: imec0=area_46,      imec1=area_8m, imec2=area_8p, imec3=area_45

Outputs: embeddings.npz, centroid_cosine.npz, pair_cosine.csv, pca3d.html
"""
import argparse
import hashlib
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
import torchaudio
from sklearn.decomposition import PCA

BENCH_ROOT = Path(__file__).resolve().parent.parent
ALPHA_ROOT = BENCH_ROOT.parent
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(ALPHA_ROOT))

from backbones.wav2vec2_backbone import Wav2Vec2Backbone  # noqa: E402


PROBE_AREA = {
    ("pair0", "imec0"): ("251031", "area_8_dlPFC"),
    ("pair0", "imec1"): ("251031", "PMd_premotor"),
    ("pair0", "imec2"): ("251031", "area_9|46_dlPFC"),
    ("pair0", "imec3"): ("251031", "area_45_vlPFC"),
    ("pair1", "imec0"): ("251125", "area_46_dlPFC"),
    ("pair1", "imec1"): ("251125", "area_8m_dlPFC"),
    ("pair1", "imec2"): ("251125", "area_8p_dlPFC"),
    ("pair1", "imec3"): ("251125", "area_45_vlPFC"),
}

# Color by anatomical area (same color across sessions where area matches)
AREA_COLOR = {
    "area_8_dlPFC":     "#1f77b4",
    "PMd_premotor":     "#ff7f0e",
    "area_9|46_dlPFC":  "#2ca02c",
    "area_45_vlPFC":    "#d62728",
    "area_46_dlPFC":    "#9467bd",
    "area_8m_dlPFC":    "#8c564b",
    "area_8p_dlPFC":    "#e377c2",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_backbone(ckpt_path, device):
    log(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = dict(ckpt.get("config", {}))
    config["rand_init"] = True
    config["queue_size"] = 0
    backbone = Wav2Vec2Backbone(config)
    state_dict = ckpt.get("backbone_state_dict") or ckpt.get("model_state_dict") or ckpt
    missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
    encoder_missing = [k for k in missing if k.startswith("model.wav2vec2.encoder")]
    if encoder_missing:
        raise RuntimeError(f"Encoder weights missing: {len(encoder_missing)} keys")
    log(f"  missing={len(missing)}, unexpected={len(unexpected)}")
    backbone.to(device).eval()
    log(f"  epoch={ckpt.get('epoch')} probe_acc={ckpt.get('probe_acc')}")
    return backbone


def load_monkey_probe(monkey_dir, pair, imec, n_samples, seed):
    fpath = os.path.join(monkey_dir, f"samples_{imec}_{pair}_part0.pkl")
    if not os.path.exists(fpath):
        log(f"  MISSING {fpath}")
        return []
    log(f"Loading {os.path.basename(fpath)} ...")
    t0 = time.time()
    with open(fpath, "rb") as f:
        data = pickle.load(f)
    log(f"  loaded {len(data)} samples in {time.time()-t0:.1f}s; sub→{n_samples}")
    h = hashlib.md5(f"{pair}_{imec}".encode()).hexdigest()
    probe_seed = seed + int(h[:8], 16)
    rng = random.Random(probe_seed)
    idx = rng.sample(range(len(data)), min(n_samples, len(data)))
    out = []
    for i in idx:
        signal = data[i][0].astype(np.float32)
        out.append(signal)
    del data
    return out


@torch.no_grad()
def embed_signals(backbone, signals, src_sr, device, batch_size=64):
    if not signals:
        return np.empty((0, 768), dtype=np.float32)
    out = []
    for i in range(0, len(signals), batch_size):
        batch = np.stack(signals[i:i + batch_size])
        wav = torch.tensor(batch, dtype=torch.float32, device=device)
        if src_sr != 16000:
            wav = torchaudio.functional.resample(wav, src_sr, 16000)
        emb = backbone.encode(wav)
        out.append(emb.cpu().numpy())
        if (i // batch_size) % 10 == 0:
            log(f"    batch {i // batch_size + 1}/{(len(signals) + batch_size - 1) // batch_size}")
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--monkey-dir", default=os.path.expandvars("${MONKEY_DIR}"))
    ap.add_argument("--samples-per-probe", type=int, default=2000)
    ap.add_argument("--monkey-sr", type=int, default=2500)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    backbone = load_backbone(args.checkpoint, device)

    all_emb, all_pair, all_imec, all_session, all_area = [], [], [], [], []
    for (pair, imec), (session, area) in PROBE_AREA.items():
        sigs = load_monkey_probe(args.monkey_dir, pair, imec,
                                 args.samples_per_probe, args.seed)
        if not sigs:
            continue
        log(f"Embedding {pair} {imec} ({area}) — {len(sigs)} samples")
        emb = embed_signals(backbone, sigs, args.monkey_sr, device, args.batch_size)
        all_emb.append(emb)
        all_pair.extend([pair] * len(emb))
        all_imec.extend([imec] * len(emb))
        all_session.extend([session] * len(emb))
        all_area.extend([area] * len(emb))
        del sigs

    emb = np.concatenate(all_emb, axis=0)
    pair_a = np.array(all_pair)
    imec_a = np.array(all_imec)
    sess_a = np.array(all_session)
    area_a = np.array(all_area)
    probe_key = np.array([f"{p}_{i}" for p, i in zip(pair_a, imec_a)])
    log(f"Total: {emb.shape}")

    # Save
    npz_out = os.path.join(args.output_dir, "embeddings.npz")
    np.savez_compressed(npz_out, embeddings=emb, pair=pair_a, imec=imec_a,
                        session=sess_a, area=area_a, probe_key=probe_key)
    log(f"Saved {npz_out}")

    # Per-probe centroids & cosine
    unique_probes = list(PROBE_AREA.keys())  # preserves order
    cent = {}
    for (pair, imec), (session, area) in PROBE_AREA.items():
        mask = (pair_a == pair) & (imec_a == imec)
        if not mask.any():
            continue
        c = emb[mask].mean(0)
        cent[(pair, imec, session, area)] = c / (np.linalg.norm(c) + 1e-9)

    keys = list(cent.keys())
    labels = [f"{s}/{i}/{a}" for (p, i, s, a) in keys]
    C = np.stack([cent[k] for k in keys])
    cos = C @ C.T
    log("\nInter-probe centroid cosine (raw 768-d):")
    print("       " + "  ".join(f"{l[:18]:>18}" for l in labels))
    for r, l in enumerate(labels):
        row = "  ".join(f"{cos[r,c]:+.4f}".rjust(18) for c in range(len(labels)))
        print(f"{l[:18]:>18}  {row}")

    cos_out = os.path.join(args.output_dir, "centroid_cosine.npz")
    np.savez(cos_out, cosine=cos, labels=np.array(labels),
             pair=np.array([k[0] for k in keys]),
             imec=np.array([k[1] for k in keys]),
             session=np.array([k[2] for k in keys]),
             area=np.array([k[3] for k in keys]))
    log(f"Saved {cos_out}")

    # 3D PCA HTML
    pca = PCA(n_components=3, random_state=0)
    Z = pca.fit_transform(emb.astype(np.float32))
    ev = pca.explained_variance_ratio_
    log(f"PCA var: {ev}  total={ev.sum():.3f}")

    traces = []
    for (pair, imec), (session, area) in PROBE_AREA.items():
        mask = (pair_a == pair) & (imec_a == imec)
        if not mask.any():
            continue
        # dashed-border diamond for pair1, circle for pair0
        sym = "circle" if pair == "pair0" else "diamond"
        traces.append(go.Scatter3d(
            x=Z[mask, 0], y=Z[mask, 1], z=Z[mask, 2],
            mode="markers",
            marker=dict(size=3, color=AREA_COLOR.get(area, "#777"),
                        opacity=0.7, symbol=sym,
                        line=dict(width=0.4, color="white")),
            name=f"{session} · {imec} · {area} (n={mask.sum()})",
            hovertemplate=f"{session} {imec}<br>{area}<extra></extra>",
        ))
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=(f"Monkey PFC 8-probe 3D PCA — PC var "
               f"{ev[0]:.1%}/{ev[1]:.1%}/{ev[2]:.1%}"),
        scene=dict(
            xaxis_title=f"PC1 ({ev[0]:.1%})",
            yaxis_title=f"PC2 ({ev[1]:.1%})",
            zaxis_title=f"PC3 ({ev[2]:.1%})",
            bgcolor="#f5f5f5",
        ),
        legend=dict(font=dict(size=11)),
        width=1300, height=850,
    )
    html_out = os.path.join(args.output_dir, "pca3d_8probe.html")
    fig.write_html(html_out, include_plotlyjs="cdn")
    log(f"Saved {html_out}")
    log("DONE")


if __name__ == "__main__":
    main()
