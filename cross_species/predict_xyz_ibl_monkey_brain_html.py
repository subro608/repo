#!/usr/bin/env python3
"""Predict XYZ for IBL probe_val + all monkey probes via w2v2 240k pdm_v2 ft_gauss
and render an Allen CCF brain-mesh HTML.

Inputs:
  - ft_gauss ckpt at  w2v2_240k_probe_dist_v2_matched/finetune_gaussian/
                       best_gaussian_xyz_model.pt
    (has backbone_state_dict + head_state_dict + y_mean/y_std)
  - IBL probe_val pkls (numpy 2.x → np2 container required):
    ${IBL_DIR}/data/ibl/subject_split_v2/
        eval_v2_100k/probe_val/samples_*.pkl
  - Monkey pkls (all 12 probes, 3 sessions × 4 imec):
    ${MONKEY_DIR}/samples_imec{0-3}_pair{0-2}_part0.pkl
  - Allen CCF annotation_25.nrrd (brain mask)

Outputs:
  - predictions.npz : ibl_pred_xyz, ibl_gt_xyz, ibl_fine_acr, monkey_pred_xyz,
                       monkey_session, monkey_probe, monkey_area
  - brain_xyz_predictions.html : interactive 3D plotly figure with
        * translucent Allen CCF mesh
        * IBL ground-truth markers (circle)
        * IBL predictions (diamond) + error lines
        * Monkey predictions (diamond, colored by session/area)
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
import torch
import torchaudio

BENCH_ROOT = Path(__file__).resolve().parent.parent
ALPHA_ROOT = BENCH_ROOT.parent
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(ALPHA_ROOT))

from backbones.wav2vec2_backbone import Wav2Vec2Backbone  # noqa: E402
from scripts.finetune_xyz_gaussian import GaussianXYZHead  # noqa: E402


# ── Monkey probe → (session, area) map ────────────────────────────────
MONKEY_PROBES = [
    # pair0 = session 251031
    ("pair0", "imec0", "251031", "area_8_dlPFC"),
    ("pair0", "imec1", "251031", "PMd_premotor"),
    ("pair0", "imec2", "251031", "area_9|46_dlPFC"),
    ("pair0", "imec3", "251031", "area_45_vlPFC"),
    # pair1 = session 251125
    ("pair1", "imec0", "251125", "area_46_dlPFC"),
    ("pair1", "imec1", "251125", "area_8m_dlPFC"),
    ("pair1", "imec2", "251125", "area_8p_dlPFC"),
    ("pair1", "imec3", "251125", "area_45_vlPFC"),
    # pair2 = session 250206 — areas not labeled; use placeholder + depth tag
    ("pair2", "imec0", "250206", "pfc_depth5.3mm"),
    ("pair2", "imec1", "250206", "pfc_depth3.2mm"),
    ("pair2", "imec2", "250206", "pfc_depth4.77mm"),
    ("pair2", "imec3", "250206", "pfc_depth8.6mm"),
]

AREA_COLOR = {
    "area_8_dlPFC":     "#1f77b4",
    "PMd_premotor":     "#ff7f0e",
    "area_9|46_dlPFC":  "#2ca02c",
    "area_45_vlPFC":    "#d62728",
    "area_46_dlPFC":    "#9467bd",
    "area_8m_dlPFC":    "#8c564b",
    "area_8p_dlPFC":    "#e377c2",
    "pfc_depth5.3mm":   "#17becf",
    "pfc_depth3.2mm":   "#bcbd22",
    "pfc_depth4.77mm":  "#aec7e8",
    "pfc_depth8.6mm":   "#ffbb78",
}

# Allen CCF coarse region color palette (subset used for IBL legend)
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


# ── Model loading ─────────────────────────────────────────────────────

def load_ft_gauss(ckpt_path, config_path, device):
    """Load both backbone and GaussianXYZHead from a ft_gauss ckpt."""
    log(f"Loading ft_gauss ckpt: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k in ("backbone_state_dict", "head_state_dict", "y_mean", "y_std"):
        if k not in ckpt:
            raise RuntimeError(f"ft_gauss ckpt missing '{k}'")

    # Backbone
    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["rand_init"] = True   # weights come from ckpt; skip HF download
    cfg["queue_size"] = 0
    backbone = Wav2Vec2Backbone(cfg)
    missing, unexpected = backbone.load_state_dict(
        ckpt["backbone_state_dict"], strict=False
    )
    # Fail fast on any missing weights that belong to the frozen/learnable
    # wav2vec2 body (encoder, feature_extractor, feature_projection, masked_spec_embed).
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
            f"{critical_missing[:5]}..."
        )
    log(f"  backbone: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        log(f"    (non-critical missing): {missing[:5]}")
    if unexpected:
        log(f"    unexpected keys: {unexpected[:5]}")
    backbone.to(device).eval()

    # Head
    hidden_dim = int(ckpt.get("hidden_dim", cfg.get("hidden_size", 768)))
    head = GaussianXYZHead(input_dim=hidden_dim).to(device)
    head.load_state_dict(ckpt["head_state_dict"], strict=True)
    head.eval()
    log(f"  head: GaussianXYZHead(in={hidden_dim})")

    y_mean = np.asarray(ckpt["y_mean"], dtype=np.float32)
    y_std = np.asarray(ckpt["y_std"], dtype=np.float32)
    log(f"  y_mean={y_mean.tolist()}")
    log(f"  y_std ={y_std.tolist()}")
    log(f"  best_epoch={ckpt.get('best_epoch')}")
    return backbone, head, y_mean, y_std


@torch.no_grad()
def embed_and_predict(backbone, head, signals, src_sr, y_mean, y_std,
                      device, batch_size=64):
    """Run signals through backbone → gauss head → denormalized XYZ (µm).

    Returns dict with keys: emb (N, 768), mu (N, 3), log_var (N, 3),
                            pred_xyz (N, 3) in µm CCF.
    """
    if not signals:
        return {"emb": np.empty((0, 768), dtype=np.float32),
                "mu": np.empty((0, 3), dtype=np.float32),
                "log_var": np.empty((0, 3), dtype=np.float32),
                "pred_xyz": np.empty((0, 3), dtype=np.float32)}
    embs, mus, lvs = [], [], []
    total = (len(signals) + batch_size - 1) // batch_size
    for i in range(0, len(signals), batch_size):
        batch = np.stack(signals[i:i + batch_size])
        wav = torch.tensor(batch, dtype=torch.float32, device=device)
        if src_sr != 16000:
            wav = torchaudio.functional.resample(wav, src_sr, 16000)
        emb = backbone.encode(wav)
        mu, log_var = head(emb)
        embs.append(emb.cpu().numpy().astype(np.float32))
        mus.append(mu.cpu().numpy().astype(np.float32))
        lvs.append(log_var.cpu().numpy().astype(np.float32))
        if (i // batch_size) % 10 == 0:
            log(f"    batch {i // batch_size + 1}/{total}")
    emb = np.concatenate(embs, axis=0)
    mu = np.concatenate(mus, axis=0)
    log_var = np.concatenate(lvs, axis=0)
    pred_xyz = mu * y_std[None, :] + y_mean[None, :]
    return {"emb": emb, "mu": mu, "log_var": log_var,
            "pred_xyz": pred_xyz.astype(np.float32)}


# ── Data loading ──────────────────────────────────────────────────────

def load_ibl_samples(split_dir, max_samples, seed):
    """Load IBL probe_val samples: (signal @1250Hz, meta, hier, xyz_µm)."""
    files = sorted(glob.glob(os.path.join(split_dir, "samples_*.pkl")))
    if not files:
        raise FileNotFoundError(f"No samples_*.pkl under {split_dir}")
    log(f"IBL {split_dir}: {len(files)} files")
    out = []
    for fp in files:
        with open(fp, "rb") as f:
            data = pickle.load(f)
        for s in data:
            sig = np.asarray(s[0], dtype=np.float32)
            hier = s[2]
            xyz = s[3] if len(s) > 3 else (0.0, 0.0, 0.0)
            acr = hier.get("fine_acr", "?") if isinstance(hier, dict) else "?"
            out.append((sig, str(acr), tuple(float(v) for v in xyz)))
    log(f"  loaded {len(out)} samples total")
    if max_samples and len(out) > max_samples:
        rng = random.Random(seed)
        out = rng.sample(out, max_samples)
        log(f"  subsampled → {len(out)}")
    return out


def load_monkey_probe(monkey_dir, pair, imec, n_samples, seed):
    """Load N random samples from samples_{imec}_{pair}_part0.pkl."""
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


# ── Coarse region lookup via Allen structure tree ─────────────────────

def load_structure_tree(tree_path):
    """Return acronym → {coarse, color} derived from the Allen structure tree.

    Coarse = the first ancestor whose acronym is in COARSE_COLORS.
    """
    with open(tree_path) as f:
        tree = json.load(f)
    by_id = {s["id"]: s for s in tree}
    acr_to_coarse = {}
    for s in tree:
        # structure_id_path is "/997/8/..." — root to self
        path = s.get("structure_id_path", "")
        ids = [int(p) for p in path.strip("/").split("/") if p]
        coarse = "root"
        for sid in ids:  # root → self order
            a = by_id.get(sid, {}).get("acronym", "")
            if a in COARSE_COLORS:
                coarse = a
                break
        acr_to_coarse[s["acronym"]] = coarse
    return acr_to_coarse


# ── Brain mesh ────────────────────────────────────────────────────────

def build_brain_mesh(ann_path, step=3):
    """Marching cubes on the Allen CCF annotation volume. Returns (verts_µm, faces).

    verts columns are (AP, DV, ML) in µm."""
    import nrrd
    from skimage import measure
    log(f"Loading Allen CCF annotation: {ann_path}")
    ann, _ = nrrd.read(str(ann_path))
    log(f"  shape={ann.shape} (AP×DV×ML, 25µm voxels)")
    brain = (ann > 0).astype(np.float32)
    ds = brain[::step, ::step, ::step]
    verts, faces, _, _ = measure.marching_cubes(ds, level=0.5)
    verts_um = verts * step * 25.0  # 25µm voxels
    log(f"  mesh: {len(verts_um):,} verts, {len(faces):,} faces (step={step})")
    return verts_um.astype(np.float32), faces.astype(np.int32)


# ── HTML figure ───────────────────────────────────────────────────────

def build_html(verts, faces, ibl_gt, ibl_pred, ibl_acr, ibl_coarse,
               monkey_pred, monkey_session, monkey_probe, monkey_area,
               output_path, model_name, ibl_err_stats):
    import plotly.graph_objects as go

    # Axis convention (follows plot_brain_3d_all_probes.py):
    #   x = ML   y = AP   z = -DV  (invert so dorsal is up)
    def to_xyz(arr):
        return arr[:, 2], arr[:, 0], -arr[:, 1]

    vx, vy, vz = to_xyz(verts)

    traces = []

    # 1) Brain mesh
    traces.append(go.Mesh3d(
        x=vx, y=vy, z=vz,
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="#D0D0D0", opacity=0.10,
        flatshading=True,
        lighting=dict(ambient=0.6, diffuse=0.5, specular=0.1),
        hoverinfo="skip",
        name="Allen CCF brain",
        showlegend=True,
    ))

    # 2) IBL ground truth (grouped by coarse region)
    if len(ibl_gt) > 0:
        by_coarse = {}
        for i, c in enumerate(ibl_coarse):
            by_coarse.setdefault(c, []).append(i)
        for coarse, idx in sorted(by_coarse.items(),
                                  key=lambda kv: -len(kv[1])):
            idx = np.asarray(idx, dtype=int)
            gx, gy, gz = to_xyz(ibl_gt[idx])
            hover = [f"IBL GT<br>region: {ibl_acr[i]}<br>"
                     f"gt=({ibl_gt[i, 0]:.0f},{ibl_gt[i, 1]:.0f},"
                     f"{ibl_gt[i, 2]:.0f})µm" for i in idx]
            traces.append(go.Scatter3d(
                x=gx, y=gy, z=gz, mode="markers",
                marker=dict(size=2.5,
                            color=COARSE_COLORS.get(coarse, "#999"),
                            opacity=0.85, symbol="circle"),
                name=f"IBL GT · {coarse} (n={len(idx)})",
                text=hover, hoverinfo="text",
                legendgroup=f"ibl_gt_{coarse}",
            ))

        # IBL predictions (same coarse coloring, diamond marker)
        for coarse, idx in sorted(by_coarse.items(),
                                  key=lambda kv: -len(kv[1])):
            idx = np.asarray(idx, dtype=int)
            px, py, pz = to_xyz(ibl_pred[idx])
            errs = np.linalg.norm(ibl_pred[idx] - ibl_gt[idx], axis=1)
            hover = [f"IBL pred<br>region: {ibl_acr[i]}<br>"
                     f"pred=({ibl_pred[i, 0]:.0f},{ibl_pred[i, 1]:.0f},"
                     f"{ibl_pred[i, 2]:.0f})µm<br>err={e:.0f}µm"
                     for i, e in zip(idx, errs)]
            traces.append(go.Scatter3d(
                x=px, y=py, z=pz, mode="markers",
                marker=dict(size=2.5,
                            color=COARSE_COLORS.get(coarse, "#999"),
                            opacity=0.5, symbol="diamond"),
                name=f"IBL pred · {coarse} (n={len(idx)})",
                text=hover, hoverinfo="text",
                legendgroup=f"ibl_pred_{coarse}",
                visible="legendonly",
            ))

        # Error lines (single trace, off by default)
        line_x, line_y, line_z = [], [], []
        for g, p in zip(ibl_gt, ibl_pred):
            line_x.extend([g[2], p[2], None])
            line_y.extend([g[0], p[0], None])
            line_z.extend([-g[1], -p[1], None])
        traces.append(go.Scatter3d(
            x=line_x, y=line_y, z=line_z, mode="lines",
            line=dict(color="rgba(255,100,100,0.15)", width=1),
            hoverinfo="skip",
            name=f"IBL err-lines (mean={ibl_err_stats['mean']:.0f}µm)",
            visible="legendonly",
        ))

    # 3) Monkey predictions (per probe)
    if len(monkey_pred) > 0:
        # Group by (session, probe, area)
        keys = list(zip(monkey_session, monkey_probe, monkey_area))
        seen = []
        for k in keys:
            if k not in seen:
                seen.append(k)
        for (sess, probe, area) in seen:
            mask = np.array([(s == sess and p == probe and a == area)
                             for s, p, a in keys])
            if not mask.any():
                continue
            mx, my, mz = to_xyz(monkey_pred[mask])
            hover = [f"Monkey {sess}/{probe}<br>area: {area}<br>"
                     f"pred=({monkey_pred[i, 0]:.0f},"
                     f"{monkey_pred[i, 1]:.0f},"
                     f"{monkey_pred[i, 2]:.0f})µm"
                     for i in np.where(mask)[0]]
            traces.append(go.Scatter3d(
                x=mx, y=my, z=mz, mode="markers",
                marker=dict(size=3.5,
                            color=AREA_COLOR.get(area, "#333"),
                            opacity=0.85, symbol="diamond-open",
                            line=dict(width=1, color="black")),
                name=f"Monkey {sess}·{probe}·{area} (n={int(mask.sum())})",
                text=hover, hoverinfo="text",
                legendgroup=f"monkey_{sess}",
            ))

    # Figure
    fig = go.Figure(data=traces)
    title = (f"XYZ prediction onto Allen CCF (mouse) — {model_name}<br>"
             f"<sub>IBL (mouse) GT vs pred "
             f"(mean {ibl_err_stats['mean']:.0f}µm, "
             f"med {ibl_err_stats['median']:.0f}µm, "
             f"R² {ibl_err_stats['r2']:.3f}, n={ibl_err_stats['n']}) "
             f"·  Monkey (n={len(monkey_pred)}) "
             f"⚠ cross-species: monkey LFP projected into mouse CCF µm "
             f"— not anatomical monkey coordinates</sub>")
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        scene=dict(
            aspectmode="data",
            bgcolor="white",
            xaxis=dict(title="ML (µm)", color="#555", gridcolor="#ddd"),
            yaxis=dict(title="AP (µm)", color="#555", gridcolor="#ddd"),
            zaxis=dict(title="-DV (µm, dorsal up)",
                       color="#555", gridcolor="#ddd"),
            camera=dict(eye=dict(x=1.7, y=-0.7, z=0.7),
                        up=dict(x=0, y=0, z=1)),
        ),
        paper_bgcolor="white",
        font=dict(color="black"),
        legend=dict(bgcolor="rgba(255,255,255,0.95)",
                    font=dict(size=9, color="black"),
                    itemsizing="constant"),
        margin=dict(l=0, r=0, t=70, b=0),
        width=1500, height=950,
    )
    import plotly.io as pio
    pio.write_html(fig, str(output_path), include_plotlyjs="cdn")
    log(f"Saved {output_path} ({os.path.getsize(output_path)/1e6:.1f} MB)")


# ── Main ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft-gauss-ckpt",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "w2v2_240k_probe_dist_v2_matched/finetune_gaussian/"
                            "best_gaussian_xyz_model.pt"))
    ap.add_argument("--config",
                    default=os.path.expandvars("${REPO_ROOT}/"
                            "pretraining/configs/"
                            "wav2vec2_probe_dist_v2_embedonly_full.yaml"))
    ap.add_argument("--ibl-dir",
                    default=os.path.expandvars("${IBL_DIR}/data/ibl/"
                            "subject_split_v2/eval_v2_100k/probe_val"))
    ap.add_argument("--monkey-dir", default=os.path.expandvars("${MONKEY_DIR}"))
    ap.add_argument("--ibl-max-samples", type=int, default=5000)
    ap.add_argument("--monkey-samples-per-probe", type=int, default=500)
    ap.add_argument("--ibl-sr", type=int, default=1250)
    ap.add_argument("--monkey-sr", type=int, default=2500)
    ap.add_argument("--annotation",
                    default=os.path.expandvars("${REPO_ROOT}/"
                            "data/allen_ccf/annotation_25.nrrd"))
    ap.add_argument("--structure-tree",
                    default=os.path.expandvars("${REPO_ROOT}/"
                            "data/allen_ccf/structure_tree.json"))
    ap.add_argument("--output-dir",
                    default=os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                            "xyz_pred_ibl_monkey_240k_pdmv2"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--mesh-step", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-name",
                    default="w2v2_240k_probe_dist_v2_matched / ft_gauss")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    backbone, head, y_mean, y_std = load_ft_gauss(
        args.ft_gauss_ckpt, args.config, device)

    # ── IBL ──
    ibl_samples = load_ibl_samples(
        args.ibl_dir, args.ibl_max_samples, args.seed)
    ibl_sigs = [s[0] for s in ibl_samples]
    ibl_acr = np.array([s[1] for s in ibl_samples], dtype=str)
    ibl_gt = np.array([s[2] for s in ibl_samples], dtype=np.float32)
    log(f"Embedding IBL ({len(ibl_sigs)}) @ {args.ibl_sr} Hz → 16kHz ...")
    ibl_out = embed_and_predict(backbone, head, ibl_sigs, args.ibl_sr,
                                y_mean, y_std, device, args.batch_size)
    ibl_pred = ibl_out["pred_xyz"]
    ibl_err = np.linalg.norm(ibl_pred - ibl_gt, axis=1)
    # R² per axis then averaged (same convention as finetune_gaussian_results.json)
    from sklearn.metrics import r2_score
    ibl_r2 = r2_score(ibl_gt, ibl_pred, multioutput="uniform_average")
    ibl_err_stats = {"mean": float(ibl_err.mean()),
                     "median": float(np.median(ibl_err)),
                     "r2": float(ibl_r2),
                     "n": int(len(ibl_err))}
    log(f"IBL: mean_err={ibl_err_stats['mean']:.0f}µm  "
        f"median={ibl_err_stats['median']:.0f}µm  "
        f"R²={ibl_err_stats['r2']:.4f}  n={ibl_err_stats['n']}")

    # Coarse region per IBL sample (for coloring)
    acr_to_coarse = load_structure_tree(args.structure_tree)
    ibl_coarse = np.array([acr_to_coarse.get(a, "root") for a in ibl_acr],
                          dtype=str)

    # ── Monkey ──
    monkey_pred_list = []
    monkey_meta = []   # list of (session, probe, area) per sample
    for pair, imec, sess, area in MONKEY_PROBES:
        sigs = load_monkey_probe(args.monkey_dir, pair, imec,
                                 args.monkey_samples_per_probe, args.seed)
        if not sigs:
            continue
        log(f"Embedding {pair}·{imec} ({sess}·{area}) — {len(sigs)} samples "
            f"@ {args.monkey_sr} Hz → 16kHz")
        out = embed_and_predict(backbone, head, sigs, args.monkey_sr,
                                y_mean, y_std, device, args.batch_size)
        monkey_pred_list.append(out["pred_xyz"])
        for _ in range(len(sigs)):
            monkey_meta.append((sess, imec, area))
        del sigs

    if monkey_pred_list:
        monkey_pred = np.concatenate(monkey_pred_list, axis=0)
        monkey_session = np.array([m[0] for m in monkey_meta], dtype=str)
        monkey_probe = np.array([m[1] for m in monkey_meta], dtype=str)
        monkey_area = np.array([m[2] for m in monkey_meta], dtype=str)
    else:
        monkey_pred = np.empty((0, 3), dtype=np.float32)
        monkey_session = monkey_probe = monkey_area = np.array([], dtype=str)

    # ── Save predictions ──
    npz_path = os.path.join(args.output_dir, "predictions.npz")
    np.savez_compressed(
        npz_path,
        ibl_pred_xyz=ibl_pred,
        ibl_gt_xyz=ibl_gt,
        ibl_err_um=ibl_err.astype(np.float32),
        ibl_fine_acr=ibl_acr,
        ibl_coarse=ibl_coarse,
        monkey_pred_xyz=monkey_pred,
        monkey_session=monkey_session,
        monkey_probe=monkey_probe,
        monkey_area=monkey_area,
    )
    log(f"Saved {npz_path}")

    stats_path = os.path.join(args.output_dir, "ibl_err_stats.json")
    with open(stats_path, "w") as f:
        json.dump(ibl_err_stats, f, indent=2)
    log(f"Saved {stats_path}")

    # ── Brain mesh + HTML ──
    verts, faces = build_brain_mesh(args.annotation, step=args.mesh_step)
    html_path = os.path.join(args.output_dir, "brain_xyz_predictions.html")
    build_html(verts, faces, ibl_gt, ibl_pred, ibl_acr, ibl_coarse,
               monkey_pred, monkey_session, monkey_probe, monkey_area,
               html_path, args.model_name, ibl_err_stats)
    log("DONE")


if __name__ == "__main__":
    main()
