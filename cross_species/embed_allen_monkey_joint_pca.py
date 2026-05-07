#!/usr/bin/env python3
"""Embed Allen LP-eval test + all 12 monkey probes through the joint_allen_monkey
best_model.pt backbone and render a joint 3D PCA HTML.

The joint ckpt is the classifier from finetune_allen_monkey_joint.py: its
state_dict wraps backbone (prefix `backbone.`) + head. Here we ignore the
120-class head and use only the fine-tuned backbone features.
"""
import argparse
import glob
import hashlib
import json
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
import yaml
from sklearn.decomposition import PCA

BENCH_ROOT = Path(__file__).resolve().parent.parent
ALPHA_ROOT = BENCH_ROOT.parent
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(ALPHA_ROOT))

from backbones.wav2vec2_backbone import Wav2Vec2Backbone  # noqa: E402


MONKEY_PROBES = [
    ("pair0", "imec0", "251031", "area_8_dlPFC"),
    ("pair0", "imec1", "251031", "PMd_premotor"),
    ("pair0", "imec2", "251031", "area_9|46_dlPFC"),
    ("pair0", "imec3", "251031", "area_45_vlPFC"),
    ("pair1", "imec0", "251125", "area_46_dlPFC"),
    ("pair1", "imec1", "251125", "area_8m_dlPFC"),
    ("pair1", "imec2", "251125", "area_8p_dlPFC"),
    ("pair1", "imec3", "251125", "area_45_vlPFC"),
    ("pair2", "imec0", "250206", "area_9|46_dlPFC"),
    ("pair2", "imec1", "250206", "anterior_to_FEF_dlPFC"),
    ("pair2", "imec2", "250206", "anterior_to_FEF_dlPFC"),
    ("pair2", "imec3", "250206", "area_45_vlPFC"),
]

AREA_COLOR = {
    "area_8_dlPFC":              "#1f77b4",
    "PMd_premotor":              "#ff7f0e",
    "area_9|46_dlPFC":           "#2ca02c",
    "area_45_vlPFC":             "#d62728",
    "area_46_dlPFC":             "#9467bd",
    "area_8m_dlPFC":             "#8c564b",
    "area_8p_dlPFC":             "#e377c2",
    "anterior_to_FEF_dlPFC":     "#17becf",
}

COARSE_COLORS = {
    "Isocortex": "#1f77b4", "OLF": "#ff7f0e", "HPF": "#2ca02c",
    "CTXsp": "#d62728",    "STR": "#9467bd",  "PAL": "#8c564b",
    "TH": "#e377c2",       "HY": "#7f7f7f",   "MB": "#bcbd22",
    "P": "#17becf",        "MY": "#aec7e8",   "CB": "#ffbb78",
    "fiber tracts": "#98df8a", "VS": "#ff9896", "grey": "#c5b0d5",
    "root": "#cccccc",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_joint_backbone(ckpt_path, config_path, device):
    """Load backbone from joint_allen_monkey best_model.pt (classifier ckpt).

    The checkpoint's model_state_dict wraps the backbone under 'backbone.'
    and the linear head under 'classifier.' — we keep only the backbone.

    If ckpt_path is None or 'hf_pretrained', skip ckpt loading and use
    HuggingFace pretrained w2v2-base weights (rand_init=False).
    """
    use_hf_pretrained = (ckpt_path is None or ckpt_path == "hf_pretrained")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["rand_init"] = False if use_hf_pretrained else True
    cfg["queue_size"] = 0
    if use_hf_pretrained:
        log("Using HuggingFace pretrained w2v2-base weights (no ckpt)")
        backbone = Wav2Vec2Backbone(cfg).to(device)
        backbone.eval()
        return backbone

    log(f"Loading joint ckpt: {ckpt_path}")
    backbone = Wav2Vec2Backbone(cfg).to(device)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        raw = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "backbone_state_dict" in ckpt:
        raw = ckpt["backbone_state_dict"]
    else:
        raw = ckpt

    # Strip 'backbone.' prefix if present (joint ckpt convention)
    if any(k.startswith("backbone.") for k in raw.keys()):
        state = {k[len("backbone."):]: v
                 for k, v in raw.items() if k.startswith("backbone.")}
        log(f"  stripped 'backbone.' prefix → {len(state)} keys")
    else:
        state = {k: v for k, v in raw.items()
                 if not k.startswith("classifier.")}
        log(f"  no prefix, dropped classifier.* → {len(state)} keys")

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
            f"Backbone weights missing ({len(critical_missing)} keys): "
            f"{critical_missing[:5]}"
        )
    log(f"  backbone: missing={len(missing)} unexpected={len(unexpected)}")
    if unexpected:
        log(f"  (unexpected keys likely classifier): {unexpected[:3]}")
    backbone.eval()
    log(f"  best_epoch={ckpt.get('best_epoch')} "
        f"best_score={ckpt.get('best_score')}")
    return backbone


@torch.no_grad()
def embed_signals(backbone, signals, src_sr, device, batch_size=64, tag=""):
    if not signals:
        return np.empty((0, 768), dtype=np.float32)
    embs = []
    total = (len(signals) + batch_size - 1) // batch_size
    for i in range(0, len(signals), batch_size):
        batch = np.stack(signals[i:i + batch_size])
        wav = torch.tensor(batch, dtype=torch.float32, device=device)
        if src_sr != 16000:
            wav = torchaudio.functional.resample(wav, src_sr, 16000)
        emb = backbone.encode(wav)
        embs.append(emb.cpu().numpy().astype(np.float32))
        if (i // batch_size) % 10 == 0:
            log(f"    [{tag}] batch {i // batch_size + 1}/{total}")
    return np.concatenate(embs, axis=0)


def load_allen_samples(split_dir, max_samples, seed):
    """Return list of (signal@1250Hz, fine_acr)."""
    files = sorted(glob.glob(os.path.join(split_dir, "samples_*.pkl")))
    if not files:
        raise FileNotFoundError(f"No samples_*.pkl under {split_dir}")
    log(f"Allen {split_dir}: {len(files)} files")
    out = []
    for fp in files:
        with open(fp, "rb") as f:
            data = pickle.load(f)
        for s in data:
            sig = np.asarray(s[0], dtype=np.float32)
            hier = s[2]
            acr = hier.get("fine_acr", "?") if isinstance(hier, dict) else "?"
            out.append((sig, str(acr)))
    log(f"  loaded {len(out)} total")
    if max_samples and len(out) > max_samples:
        rng = random.Random(seed)
        out = rng.sample(out, max_samples)
        log(f"  subsampled → {len(out)}")
    return out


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
    rng = random.Random(seed + int(h[:8], 16))
    idx = rng.sample(range(len(data)), min(n_samples, len(data)))
    out = [np.asarray(data[i][0], dtype=np.float32) for i in idx]
    del data
    return out


def load_structure_tree(tree_path):
    """Map fine acronym → most specific coarse ancestor in COARSE_COLORS.

    Walk leaf → root so specific regions (Isocortex, HPF, etc.) beat
    generic ancestors ('grey', 'root').
    """
    with open(tree_path) as f:
        tree = json.load(f)
    by_id = {s["id"]: s for s in tree}
    generic = {"root", "grey"}
    acr_to_coarse = {}
    for s in tree:
        path = s.get("structure_id_path", "")
        ids = [int(p) for p in path.strip("/").split("/") if p]
        coarse = "root"
        for sid in reversed(ids):
            a = by_id.get(sid, {}).get("acronym", "")
            if a in COARSE_COLORS and a not in generic:
                coarse = a
                break
        else:
            for sid in reversed(ids):
                a = by_id.get(sid, {}).get("acronym", "")
                if a in COARSE_COLORS:
                    coarse = a
                    break
        acr_to_coarse[s["acronym"]] = coarse
    return acr_to_coarse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint-ckpt",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "joint_allen_monkey_240k_pdmv2/best_model.pt"))
    ap.add_argument("--config",
                    default=str(BENCH_ROOT / "configs" /
                                "wav2vec2_probe_dist_v2_embedonly_full.yaml"))
    ap.add_argument("--allen-dir",
                    default=str(ALPHA_ROOT /
                                os.path.expandvars("${DATA_DIR}/atlas_data/"
                                "atlas_data/eval/test")))
    ap.add_argument("--monkey-dir", default=os.path.expandvars("${MONKEY_DIR}"))
    ap.add_argument("--allen-max-samples", type=int, default=5000)
    ap.add_argument("--monkey-samples-per-probe", type=int, default=500)
    ap.add_argument("--allen-sr", type=int, default=1250)
    ap.add_argument("--monkey-sr", type=int, default=2500)
    ap.add_argument("--structure-tree",
                    default=str(ALPHA_ROOT / "data/allen_ccf/structure_tree.json"))
    ap.add_argument("--output-dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "pca3d_allen_monkey_joint"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-name", default="joint_allen_monkey_240k_pdmv2")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    backbone = load_joint_backbone(args.joint_ckpt, args.config, device)

    # ── Allen ──
    allen_samples = load_allen_samples(
        args.allen_dir, args.allen_max_samples, args.seed)
    allen_sigs = [s[0] for s in allen_samples]
    allen_acr = np.array([s[1] for s in allen_samples], dtype=str)
    log(f"Embedding Allen ({len(allen_sigs)}) @ {args.allen_sr} Hz → 16kHz")
    allen_emb = embed_signals(backbone, allen_sigs, args.allen_sr,
                              device, args.batch_size, tag="allen")
    del allen_sigs
    acr_to_coarse = load_structure_tree(args.structure_tree)
    allen_coarse = np.array([acr_to_coarse.get(a, "root") for a in allen_acr],
                            dtype=str)

    # ── Monkey ──
    monkey_emb_list = []
    monkey_meta = []
    for pair, imec, sess, area in MONKEY_PROBES:
        sigs = load_monkey_probe(args.monkey_dir, pair, imec,
                                 args.monkey_samples_per_probe, args.seed)
        if not sigs:
            continue
        log(f"Embedding {pair}·{imec} ({sess}·{area}) — {len(sigs)} samples "
            f"@ {args.monkey_sr} Hz → 16kHz")
        e = embed_signals(backbone, sigs, args.monkey_sr,
                          device, args.batch_size, tag=f"{pair}_{imec}")
        monkey_emb_list.append(e)
        for _ in range(len(sigs)):
            monkey_meta.append((sess, imec, area, pair))
        del sigs

    if monkey_emb_list:
        monkey_emb = np.concatenate(monkey_emb_list, axis=0)
        monkey_session = np.array([m[0] for m in monkey_meta], dtype=str)
        monkey_probe = np.array([m[1] for m in monkey_meta], dtype=str)
        monkey_area = np.array([m[2] for m in monkey_meta], dtype=str)
        monkey_pair = np.array([m[3] for m in monkey_meta], dtype=str)
    else:
        monkey_emb = np.empty((0, 768), dtype=np.float32)
        monkey_session = monkey_probe = monkey_area = monkey_pair = np.array(
            [], dtype=str)

    # ── Save embeddings ──
    npz_path = os.path.join(args.output_dir, "embeddings.npz")
    np.savez_compressed(
        npz_path,
        allen_embeddings=allen_emb,
        allen_fine_acr=allen_acr,
        allen_coarse=allen_coarse,
        monkey_embeddings=monkey_emb,
        monkey_session=monkey_session,
        monkey_probe=monkey_probe,
        monkey_area=monkey_area,
        monkey_pair=monkey_pair,
    )
    log(f"Saved {npz_path}")

    # ── Joint PCA3D ──
    joint = np.concatenate([allen_emb, monkey_emb], axis=0)
    pca = PCA(n_components=3, random_state=0)
    Z = pca.fit_transform(joint.astype(np.float32))
    ev = pca.explained_variance_ratio_
    log(f"PCA var: {ev}  total={ev.sum():.3f}")
    Z_allen = Z[:len(allen_emb)]
    Z_monkey = Z[len(allen_emb):]

    traces = []
    # Allen by coarse region (sorted by count, first 15 visible, rest legendonly)
    by_coarse = {}
    for i, c in enumerate(allen_coarse):
        by_coarse.setdefault(c, []).append(i)
    sorted_coarse = sorted(by_coarse.items(), key=lambda kv: -len(kv[1]))
    for rank, (coarse, idx) in enumerate(sorted_coarse):
        idx = np.asarray(idx, dtype=int)
        traces.append(go.Scatter3d(
            x=Z_allen[idx, 0], y=Z_allen[idx, 1], z=Z_allen[idx, 2],
            mode="markers",
            marker=dict(size=2.2,
                        color=COARSE_COLORS.get(coarse, "#999"),
                        opacity=0.70, symbol="circle"),
            name=f"Allen · {coarse} (n={len(idx)})",
            hovertemplate=f"Allen<br>{coarse}<extra></extra>",
            visible=(True if rank < 15 else "legendonly"),
            legendgroup=f"allen_{coarse}",
        ))

    # Monkey by (pair, probe, area) — all visible
    keys = list(zip(monkey_session, monkey_probe, monkey_area, monkey_pair))
    seen = []
    for k in keys:
        if k not in seen:
            seen.append(k)
    for (sess, probe, area, pair) in seen:
        mask = np.array([(s == sess and p == probe and a == area and pr == pair)
                         for s, p, a, pr in keys])
        if not mask.any():
            continue
        sym = {"pair0": "circle", "pair1": "diamond", "pair2": "square"}[pair]
        traces.append(go.Scatter3d(
            x=Z_monkey[mask, 0], y=Z_monkey[mask, 1], z=Z_monkey[mask, 2],
            mode="markers",
            marker=dict(size=4.0,
                        color=AREA_COLOR.get(area, "#333"),
                        opacity=0.90, symbol=sym,
                        line=dict(width=0.8, color="black")),
            name=f"Monkey {pair}·{probe}·{sess}·{area} (n={int(mask.sum())})",
            hovertemplate=f"Monkey {pair} {probe}<br>{sess} {area}<extra></extra>",
            legendgroup=f"monkey_{sess}",
        ))

    fig = go.Figure(data=traces)
    title = (f"Allen LP-eval + Monkey 12-probe joint 3D PCA — {args.model_name}<br>"
             f"<sub>PC var {ev[0]:.1%}/{ev[1]:.1%}/{ev[2]:.1%} "
             f"(total {ev.sum():.1%}) · "
             f"Allen n={len(allen_emb)}, Monkey n={len(monkey_emb)} · "
             f"pair0=circle, pair1=diamond, pair2=square (Subject B test)</sub>")
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        scene=dict(
            xaxis_title=f"PC1 ({ev[0]:.1%})",
            yaxis_title=f"PC2 ({ev[1]:.1%})",
            zaxis_title=f"PC3 ({ev[2]:.1%})",
            bgcolor="#f7f7f7",
        ),
        legend=dict(font=dict(size=10),
                    bgcolor="rgba(255,255,255,0.95)",
                    itemsizing="constant"),
        width=1500, height=950,
        margin=dict(l=0, r=0, t=70, b=0),
    )
    import plotly.io as pio
    html_path = os.path.join(args.output_dir, "pca3d_allen_monkey.html")
    pio.write_html(fig, html_path, include_plotlyjs="cdn")
    log(f"Saved {html_path} ({os.path.getsize(html_path)/1e6:.1f} MB)")
    log("DONE")


if __name__ == "__main__":
    main()
