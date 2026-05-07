"""Zero-shot Subject B (monkey pair2) eval: Allen 75k SSL + IBL 75k SSL embeddings
+ Allen 75k ft_gauss FULLFT XYZ prediction on Allen CCF brain mesh.

pair2 = session 250206 (different animal from pair0/pair1):
  imec0 = area_9|46_dlPFC          (depth 5.30 mm)
  imec1 = anterior_to_FEF_dlPFC    (depth 3.20 mm)
  imec2 = anterior_to_FEF_dlPFC    (depth 4.77 mm)
  imec3 = area_45_vlPFC            (depth 8.60 mm)

Outputs (under --output-dir):
  embeddings.npz                 Allen + IBL 768-d embeddings, probe/area arrays
  pca3d_allen.html               PCA3D of Allen-backbone embeddings
  pca3d_ibl.html                 PCA3D of IBL-backbone embeddings
  centroid_cosine.csv            Per-probe centroid cosine (Allen + IBL stacked)
  xyz_predictions.npz            ft_gauss μ + denormalized XYZ in mouse CCF µm
  brain_xyz_predictions.html     pair2 markers on Allen CCF marching-cubes mesh

⚠ Cross-species caveat: ft_gauss head was trained on Allen mouse CCF coords.
   Monkey predictions are projected into mouse CCF µm — NOT anatomical monkey
   stereotactic coordinates. Use only for relative comparison (per-probe spatial
   spread, area-1 vs area-2 separation), not as anatomical ground truth.
"""
import argparse
import csv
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
from scripts.finetune_xyz_gaussian import GaussianXYZHead  # noqa: E402


# Subject B: pair2 only (anatomical labels from MONKEY_DATA.md)
SUBJECT_B_PROBES = [
    ("pair2", "imec0", "250206", "area_9|46_dlPFC"),
    ("pair2", "imec1", "250206", "anterior_to_FEF_dlPFC_d3.2"),
    ("pair2", "imec2", "250206", "anterior_to_FEF_dlPFC_d4.77"),
    ("pair2", "imec3", "250206", "area_45_vlPFC"),
]

AREA_COLOR = {
    "area_9|46_dlPFC":              "#2ca02c",
    "anterior_to_FEF_dlPFC_d3.2":   "#1f77b4",
    "anterior_to_FEF_dlPFC_d4.77":  "#9467bd",
    "area_45_vlPFC":                "#d62728",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Loaders ───────────────────────────────────────────────────────────

def load_ssl_backbone(ckpt_path, device):
    log(f"Loading SSL ckpt: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = dict(ckpt.get("config", {}))
    config["rand_init"] = True
    config["queue_size"] = 0
    backbone = Wav2Vec2Backbone(config)
    sd = ckpt.get("backbone_state_dict") or ckpt.get("model_state_dict") or ckpt
    missing, unexpected = backbone.load_state_dict(sd, strict=False)
    enc_missing = [k for k in missing if k.startswith("model.wav2vec2.encoder")]
    if enc_missing:
        raise RuntimeError(f"Encoder weights missing: {len(enc_missing)} keys")
    log(f"  missing={len(missing)} unexpected={len(unexpected)} "
        f"epoch={ckpt.get('epoch')} probe_acc={ckpt.get('probe_acc')}")
    backbone.to(device).eval()
    return backbone


def load_ft_gauss(ckpt_path, config_path, device):
    log(f"Loading ft_gauss ckpt: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k in ("backbone_state_dict", "head_state_dict", "y_mean", "y_std"):
        if k not in ckpt:
            raise RuntimeError(f"ft_gauss ckpt missing '{k}'")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["rand_init"] = True
    cfg["queue_size"] = 0
    backbone = Wav2Vec2Backbone(cfg)
    missing, unexpected = backbone.load_state_dict(
        ckpt["backbone_state_dict"], strict=False)
    # masked_spec_embed is dropped from FULLFT ckpts (no SSL masking objective in
    # ft_gauss training); it's not used by the encode() path. Only flag the actual
    # encoder body as critical.
    crit_prefixes = (
        "model.wav2vec2.encoder",
        "model.wav2vec2.feature_extractor",
        "model.wav2vec2.feature_projection",
    )
    crit_missing = [k for k in missing if k.startswith(crit_prefixes)]
    if crit_missing:
        raise RuntimeError(f"ft_gauss backbone missing {len(crit_missing)} keys: "
                           f"{crit_missing[:5]}")
    log(f"  backbone: missing={len(missing)} unexpected={len(unexpected)}")
    backbone.to(device).eval()

    hidden_dim = int(ckpt.get("hidden_dim", cfg.get("hidden_size", 768)))
    head = GaussianXYZHead(input_dim=hidden_dim).to(device)
    head.load_state_dict(ckpt["head_state_dict"], strict=True)
    head.eval()
    y_mean = np.asarray(ckpt["y_mean"], dtype=np.float32)
    y_std = np.asarray(ckpt["y_std"], dtype=np.float32)
    log(f"  head: GaussianXYZHead(in={hidden_dim})  y_mean={y_mean.tolist()}  "
        f"y_std={y_std.tolist()}  best_epoch={ckpt.get('best_epoch')}")
    return backbone, head, y_mean, y_std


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
    out = [np.asarray(data[i][0], dtype=np.float32) for i in idx]
    del data
    return out


# ── Inference ─────────────────────────────────────────────────────────

@torch.no_grad()
def embed_signals(backbone, signals, src_sr, device, batch_size=64,
                  head=None, y_mean=None, y_std=None):
    """Forward signals through backbone (and optional gauss head).

    If head is None: returns embeddings only (N, 768).
    If head provided: returns dict(emb, mu, log_var, pred_xyz_um).
    """
    if not signals:
        z = np.empty((0, 768), dtype=np.float32)
        if head is None:
            return z
        return {"emb": z, "mu": np.empty((0, 3), dtype=np.float32),
                "log_var": np.empty((0, 3), dtype=np.float32),
                "pred_xyz_um": np.empty((0, 3), dtype=np.float32)}

    embs, mus, lvs = [], [], []
    n_batches = (len(signals) + batch_size - 1) // batch_size
    for i in range(0, len(signals), batch_size):
        batch = np.stack(signals[i:i + batch_size])
        wav = torch.tensor(batch, dtype=torch.float32, device=device)
        if src_sr != 16000:
            wav = torchaudio.functional.resample(wav, src_sr, 16000)
        emb = backbone.encode(wav)
        embs.append(emb.cpu().numpy().astype(np.float32))
        if head is not None:
            mu, log_var = head(emb)
            mus.append(mu.cpu().numpy().astype(np.float32))
            lvs.append(log_var.cpu().numpy().astype(np.float32))
        if (i // batch_size) % 10 == 0:
            log(f"    batch {i // batch_size + 1}/{n_batches}")

    emb = np.concatenate(embs, axis=0)
    if head is None:
        return emb
    mu = np.concatenate(mus, axis=0)
    log_var = np.concatenate(lvs, axis=0)
    pred = mu * y_std[None, :] + y_mean[None, :]
    return {"emb": emb, "mu": mu, "log_var": log_var,
            "pred_xyz_um": pred.astype(np.float32)}


# ── Outputs ───────────────────────────────────────────────────────────

def per_probe_cosine(emb, pair_a, imec_a):
    cents, labels = [], []
    for pair, imec, sess, area in SUBJECT_B_PROBES:
        mask = (pair_a == pair) & (imec_a == imec)
        if not mask.any():
            continue
        c = emb[mask].mean(0)
        cents.append(c / (np.linalg.norm(c) + 1e-9))
        labels.append(f"{imec}/{area}")
    if not cents:
        return np.empty((0, 0)), []
    C = np.stack(cents)
    return C @ C.T, labels


def build_pca3d_html(emb, pair_a, imec_a, area_a, title, output_path):
    pca = PCA(n_components=3, random_state=0)
    Z = pca.fit_transform(emb.astype(np.float32))
    ev = pca.explained_variance_ratio_
    log(f"  PCA var: {ev}  total={ev.sum():.3f}")

    traces = []
    for pair, imec, sess, area in SUBJECT_B_PROBES:
        mask = (pair_a == pair) & (imec_a == imec)
        if not mask.any():
            continue
        traces.append(go.Scatter3d(
            x=Z[mask, 0], y=Z[mask, 1], z=Z[mask, 2],
            mode="markers",
            marker=dict(size=3, color=AREA_COLOR.get(area, "#777"),
                        opacity=0.75, symbol="square",
                        line=dict(width=0.4, color="white")),
            name=f"{imec} · {area} (n={int(mask.sum())})",
            hovertemplate=f"{imec}<br>{area}<extra></extra>",
        ))
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=(f"{title} — Subject B (pair2)<br>"
               f"<sub>PC1/2/3 = {ev[0]:.1%} / {ev[1]:.1%} / {ev[2]:.1%} "
               f"(Σ={ev.sum():.1%})</sub>"),
        scene=dict(
            xaxis_title=f"PC1 ({ev[0]:.1%})",
            yaxis_title=f"PC2 ({ev[1]:.1%})",
            zaxis_title=f"PC3 ({ev[2]:.1%})",
            bgcolor="#f5f5f5",
        ),
        legend=dict(font=dict(size=11)),
        width=1300, height=850,
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    log(f"  saved {output_path}")
    return ev


def build_brain_mesh(ann_path, step=3):
    import nrrd
    from skimage import measure
    log(f"Loading Allen CCF annotation: {ann_path}")
    ann, _ = nrrd.read(str(ann_path))
    log(f"  shape={ann.shape} (AP×DV×ML, 25µm voxels)")
    brain = (ann > 0).astype(np.float32)
    ds = brain[::step, ::step, ::step]
    verts, faces, _, _ = measure.marching_cubes(ds, level=0.5)
    verts_um = verts * step * 25.0
    log(f"  mesh: {len(verts_um):,} verts, {len(faces):,} faces (step={step})")
    return verts_um.astype(np.float32), faces.astype(np.int32)


def build_brain_html(verts, faces, monkey_pred, pair_a, imec_a, area_a,
                     output_path, model_name):
    # Axis convention from plot_brain_3d_all_probes.py:
    #   x = ML, y = AP, z = -DV (dorsal up)
    def to_xyz(arr):
        return arr[:, 2], arr[:, 0], -arr[:, 1]

    vx, vy, vz = to_xyz(verts)
    traces = [go.Mesh3d(
        x=vx, y=vy, z=vz,
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="#D0D0D0", opacity=0.10, flatshading=True,
        lighting=dict(ambient=0.6, diffuse=0.5, specular=0.1),
        hoverinfo="skip", name="Allen CCF brain", showlegend=True,
    )]

    for pair, imec, sess, area in SUBJECT_B_PROBES:
        mask = (pair_a == pair) & (imec_a == imec)
        if not mask.any():
            continue
        mx, my, mz = to_xyz(monkey_pred[mask])
        idx = np.where(mask)[0]
        hover = [f"Subject B · {imec}<br>area: {area}<br>"
                 f"pred=({monkey_pred[i, 0]:.0f},"
                 f"{monkey_pred[i, 1]:.0f},"
                 f"{monkey_pred[i, 2]:.0f})µm"
                 for i in idx]
        traces.append(go.Scatter3d(
            x=mx, y=my, z=mz, mode="markers",
            marker=dict(size=3.5, color=AREA_COLOR.get(area, "#333"),
                        opacity=0.85, symbol="diamond-open",
                        line=dict(width=1, color="black")),
            name=f"{imec} · {area} (n={int(mask.sum())})",
            text=hover, hoverinfo="text",
        ))

    fig = go.Figure(data=traces)
    title = (f"Subject B (pair2) XYZ on Allen CCF — {model_name}<br>"
             f"<sub>⚠ cross-species: monkey LFP projected into mouse CCF µm — "
             f"NOT anatomical monkey coordinates</sub>")
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        scene=dict(
            aspectmode="data", bgcolor="white",
            xaxis=dict(title="ML (µm)", color="#555", gridcolor="#ddd"),
            yaxis=dict(title="AP (µm)", color="#555", gridcolor="#ddd"),
            zaxis=dict(title="-DV (µm, dorsal up)",
                       color="#555", gridcolor="#ddd"),
            camera=dict(eye=dict(x=1.7, y=-0.7, z=0.7),
                        up=dict(x=0, y=0, z=1)),
        ),
        paper_bgcolor="white", font=dict(color="black"),
        legend=dict(bgcolor="rgba(255,255,255,0.95)",
                    font=dict(size=10, color="black"),
                    itemsizing="constant"),
        margin=dict(l=0, r=0, t=70, b=0),
        width=1500, height=950,
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    log(f"Saved {output_path} ({os.path.getsize(output_path)/1e6:.1f} MB)")


# ── Main ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--allen-ssl-ckpt",
        default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                "w2v2_75k_probe_dist_v2_matched/checkpoints/ssl_wav2vec2_best.pt"))
    ap.add_argument(
        "--ibl-ssl-ckpt",
        default=os.path.expandvars("${IBL_DIR}/ray_results/benchmarks/"
                "w2v2_v2_crossneg_75k_5020280/checkpoints/ssl_wav2vec2_best.pt"))
    ap.add_argument(
        "--allen-ftgauss-ckpt",
        default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                "w2v2_75k_probe_dist_v2_matched/finetune_gaussian_fullft/"
                "best_gaussian_xyz_model.pt"))
    ap.add_argument(
        "--ftgauss-config",
        default=os.path.expandvars("${REPO_ROOT}/"
                "pretraining/configs/"
                "wav2vec2_probe_dist_v2_embedonly_full.yaml"))
    ap.add_argument("--monkey-dir", default=os.path.expandvars("${MONKEY_DIR}"))
    ap.add_argument("--samples-per-probe", type=int, default=6000)
    ap.add_argument("--monkey-sr", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--annotation",
        default=os.path.expandvars("${REPO_ROOT}/"
                "data/allen_ccf/annotation_25.nrrd"))
    ap.add_argument("--mesh-step", type=int, default=3)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    # ── 1. Load Subject B signals once (reused for all 3 forward passes) ──
    log("=" * 60)
    log("Loading Subject B (pair2) monkey signals")
    log("=" * 60)
    probe_signals = {}
    probe_meta = []
    for pair, imec, sess, area in SUBJECT_B_PROBES:
        sigs = load_monkey_probe(
            args.monkey_dir, pair, imec, args.samples_per_probe, args.seed)
        probe_signals[(pair, imec)] = sigs
        for _ in range(len(sigs)):
            probe_meta.append((pair, imec, sess, area))
    n_total = sum(len(v) for v in probe_signals.values())
    log(f"Total Subject B samples: {n_total}")

    pair_a = np.array([m[0] for m in probe_meta], dtype=str)
    imec_a = np.array([m[1] for m in probe_meta], dtype=str)
    sess_a = np.array([m[2] for m in probe_meta], dtype=str)
    area_a = np.array([m[3] for m in probe_meta], dtype=str)

    # ── 2. Embed via Allen 75k SSL ──
    log("=" * 60)
    log("[1/3] Allen 75k SSL backbone")
    log("=" * 60)
    bb_allen = load_ssl_backbone(args.allen_ssl_ckpt, device)
    emb_allen = []
    for pair, imec, sess, area in SUBJECT_B_PROBES:
        sigs = probe_signals[(pair, imec)]
        if not sigs:
            continue
        log(f"Embedding {pair}·{imec} ({area}) — {len(sigs)} samples")
        emb_allen.append(embed_signals(
            bb_allen, sigs, args.monkey_sr, device, args.batch_size))
    emb_allen = np.concatenate(emb_allen, axis=0)
    log(f"  Allen emb shape: {emb_allen.shape}")
    ev_allen = build_pca3d_html(
        emb_allen, pair_a, imec_a, area_a,
        "Allen 75k SSL (probe_dist_v2_matched)",
        os.path.join(args.output_dir, "pca3d_allen.html"))
    cos_allen, labels = per_probe_cosine(emb_allen, pair_a, imec_a)
    del bb_allen
    torch.cuda.empty_cache()

    # ── 3. Embed via IBL 75k SSL ──
    log("=" * 60)
    log("[2/3] IBL 75k SSL backbone")
    log("=" * 60)
    bb_ibl = load_ssl_backbone(args.ibl_ssl_ckpt, device)
    emb_ibl = []
    for pair, imec, sess, area in SUBJECT_B_PROBES:
        sigs = probe_signals[(pair, imec)]
        if not sigs:
            continue
        log(f"Embedding {pair}·{imec} ({area}) — {len(sigs)} samples")
        emb_ibl.append(embed_signals(
            bb_ibl, sigs, args.monkey_sr, device, args.batch_size))
    emb_ibl = np.concatenate(emb_ibl, axis=0)
    log(f"  IBL emb shape: {emb_ibl.shape}")
    ev_ibl = build_pca3d_html(
        emb_ibl, pair_a, imec_a, area_a,
        "IBL 75k SSL (crossneg)",
        os.path.join(args.output_dir, "pca3d_ibl.html"))
    cos_ibl, _ = per_probe_cosine(emb_ibl, pair_a, imec_a)
    del bb_ibl
    torch.cuda.empty_cache()

    # ── 4. Predict XYZ via Allen 75k ft_gauss FULLFT ──
    log("=" * 60)
    log("[3/3] Allen 75k ft_gauss FULLFT — XYZ prediction on Subject B")
    log("=" * 60)
    bb_ft, head_ft, y_mean, y_std = load_ft_gauss(
        args.allen_ftgauss_ckpt, args.ftgauss_config, device)

    pred_list = []
    mu_list, lv_list, emb_ft_list = [], [], []
    for pair, imec, sess, area in SUBJECT_B_PROBES:
        sigs = probe_signals[(pair, imec)]
        if not sigs:
            continue
        log(f"XYZ {pair}·{imec} ({area}) — {len(sigs)} samples")
        out = embed_signals(bb_ft, sigs, args.monkey_sr, device,
                            args.batch_size,
                            head=head_ft, y_mean=y_mean, y_std=y_std)
        emb_ft_list.append(out["emb"])
        mu_list.append(out["mu"])
        lv_list.append(out["log_var"])
        pred_list.append(out["pred_xyz_um"])
    monkey_pred = np.concatenate(pred_list, axis=0)
    monkey_mu = np.concatenate(mu_list, axis=0)
    monkey_lv = np.concatenate(lv_list, axis=0)
    emb_ft = np.concatenate(emb_ft_list, axis=0)
    log(f"  XYZ pred shape: {monkey_pred.shape}  "
        f"AP=[{monkey_pred[:, 0].min():.0f},{monkey_pred[:, 0].max():.0f}] "
        f"DV=[{monkey_pred[:, 1].min():.0f},{monkey_pred[:, 1].max():.0f}] "
        f"ML=[{monkey_pred[:, 2].min():.0f},{monkey_pred[:, 2].max():.0f}] (µm)")
    del bb_ft, head_ft
    torch.cuda.empty_cache()

    # ── 5. Save NPZs and CSV ──
    emb_npz = os.path.join(args.output_dir, "embeddings.npz")
    np.savez_compressed(
        emb_npz,
        emb_allen=emb_allen, emb_ibl=emb_ibl, emb_ftgauss=emb_ft,
        pair=pair_a, imec=imec_a, session=sess_a, area=area_a,
        pca_var_allen=ev_allen, pca_var_ibl=ev_ibl,
    )
    log(f"Saved {emb_npz}")

    xyz_npz = os.path.join(args.output_dir, "xyz_predictions.npz")
    np.savez_compressed(
        xyz_npz,
        pred_xyz_um=monkey_pred, mu=monkey_mu, log_var=monkey_lv,
        pair=pair_a, imec=imec_a, session=sess_a, area=area_a,
        y_mean=y_mean, y_std=y_std,
    )
    log(f"Saved {xyz_npz}")

    csv_path = os.path.join(args.output_dir, "centroid_cosine.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        for tag, cos in (("allen", cos_allen), ("ibl", cos_ibl)):
            if not labels:
                continue
            w.writerow([f"# backbone={tag}"])
            w.writerow(["probe"] + labels)
            for r, lab in enumerate(labels):
                w.writerow([lab] + [f"{cos[r, c]:+.4f}"
                                    for c in range(len(labels))])
            w.writerow([])
    log(f"Saved {csv_path}")

    # Stdout summary
    for tag, cos in (("ALLEN", cos_allen), ("IBL", cos_ibl)):
        if not labels:
            continue
        log(f"\n=== {tag} centroid cosine (Subject B 4 probes) ===")
        print("            " + "  ".join(f"{l[:22]:>22}" for l in labels))
        for r, lab in enumerate(labels):
            row = "  ".join(f"{cos[r, c]:+.4f}".rjust(22)
                            for c in range(len(labels)))
            print(f"{lab[:22]:>22}  {row}")

    # ── 6. Brain mesh + XYZ HTML ──
    verts, faces = build_brain_mesh(args.annotation, step=args.mesh_step)
    html_path = os.path.join(args.output_dir, "brain_xyz_predictions.html")
    build_brain_html(
        verts, faces, monkey_pred, pair_a, imec_a, area_a,
        html_path,
        "Allen 75k probe_dist_v2_matched / ft_gauss FULLFT")

    # ── 7. Lightweight summary JSON ──
    summary = {
        "subject": "B (pair2 / 250206)",
        "n_probes": int(len(SUBJECT_B_PROBES)),
        "samples_per_probe": int(args.samples_per_probe),
        "n_total": int(n_total),
        "ckpts": {
            "allen_ssl": args.allen_ssl_ckpt,
            "ibl_ssl": args.ibl_ssl_ckpt,
            "allen_ftgauss_fullft": args.allen_ftgauss_ckpt,
        },
        "pca_var": {
            "allen": [float(v) for v in ev_allen],
            "ibl":  [float(v) for v in ev_ibl],
        },
        "centroid_cosine_labels": labels,
        "centroid_cosine_allen": cos_allen.tolist(),
        "centroid_cosine_ibl":  cos_ibl.tolist(),
        "xyz_pred_range_um": {
            "AP": [float(monkey_pred[:, 0].min()), float(monkey_pred[:, 0].max())],
            "DV": [float(monkey_pred[:, 1].min()), float(monkey_pred[:, 1].max())],
            "ML": [float(monkey_pred[:, 2].min()), float(monkey_pred[:, 2].max())],
        },
    }
    summ_path = os.path.join(args.output_dir, "summary.json")
    with open(summ_path, "w") as f:
        json.dump(summary, f, indent=2)
    log(f"Saved {summ_path}")
    log("DONE")


if __name__ == "__main__":
    main()
