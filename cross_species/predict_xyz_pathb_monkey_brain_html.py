#!/usr/bin/env python3
"""Predict XYZ for IBL probe_val + 12 monkey probes via Path B λ=3.0 full-FT
ft_gauss ckpt and render an Allen CCF brain-mesh HTML.

Path B ckpt format differs from the canonical `finetune_xyz_gaussian.py`:
  Path B (`finetune/train_xyz_finetune.py`):
    backbone_state_dict, mse_head_state_dict (Linear(768→3, normalized)),
    gauss_head_state_dict (Linear(768→3) + Linear(768→3)), normalizer_stats
    {ap_min, ap_max, dv_min, dv_max, midline, d_min, d_max}.
  Decoding: linear MSE head → (ap_n, dv_n, d_n) ∈ [0,1]
            → ap = ap_n*(ap_max-ap_min)+ap_min  (raw µm)
            → dv same; lr = midline - d (LEFT hemisphere fold).

We use the MSE head (deterministic point predictor) for visualization,
matching the IBL regression-probe-on-monkey eval script.

Reuses mesh/HTML rendering and IBL/monkey loaders from
predict_xyz_ibl_monkey_brain_html (sibling script).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio

SCRIPT_DIR = Path(__file__).resolve().parent       # cross_species/
BENCH_ROOT = SCRIPT_DIR.parent                     # repo root
PRETRAIN_ROOT = BENCH_ROOT / "pretraining"
ALPHA_ROOT = BENCH_ROOT.parent
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(PRETRAIN_ROOT))             # exposes `backbones`
sys.path.insert(0, str(ALPHA_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))                # exposes sibling cross_species modules

from backbones.wav2vec2_backbone import Wav2Vec2Backbone  # noqa: E402

# Reuse rendering + loaders from sibling script.
from predict_xyz_ibl_monkey_brain_html import (   # noqa: E402
    MONKEY_PROBES,
    COARSE_COLORS,
    log,
    load_ibl_samples,
    load_monkey_probe,
    load_structure_tree,
    build_brain_mesh,
    build_html,
)


def load_pathb(ckpt_path, config_path, device):
    """Load Path B ckpt: backbone + linear MSE head (768→3, normalized)."""
    log(f"Loading Path B ckpt: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    required = ("backbone_state_dict", "mse_head_state_dict", "normalizer_stats")
    for k in required:
        if k not in ckpt:
            raise RuntimeError(f"Path B ckpt missing '{k}'")

    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["rand_init"] = True   # weights come from ckpt; skip HF download
    cfg["queue_size"] = 0
    backbone = Wav2Vec2Backbone(cfg)
    missing, unexpected = backbone.load_state_dict(
        ckpt["backbone_state_dict"], strict=False
    )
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
    backbone.to(device).eval()

    hidden_dim = int(cfg.get("hidden_size", 768))
    mse_head = torch.nn.Linear(hidden_dim, 3, bias=True)
    mse_head.load_state_dict(ckpt["mse_head_state_dict"])
    mse_head.to(device).eval()
    log(f"  mse_head: Linear({hidden_dim}, 3)")

    stats = ckpt["normalizer_stats"]
    log(f"  norm: ap [{stats['ap_min']:.0f}, {stats['ap_max']:.0f}]  "
        f"dv [{stats['dv_min']:.0f}, {stats['dv_max']:.0f}]  "
        f"d [{stats['d_min']:.0f}, {stats['d_max']:.0f}]  "
        f"midline={stats['midline']:.0f}  "
        f"epoch={ckpt.get('epoch')}  val_mse={ckpt.get('val_mse')}")
    return backbone, mse_head, stats


def denormalize(pred_norm, stats):
    """(N, 3) normalized → (N, 3) µm (ap, dv, lr) on LEFT hemisphere."""
    arr = np.asarray(pred_norm, dtype=np.float64)
    ap = arr[:, 0] * (stats["ap_max"] - stats["ap_min"]) + stats["ap_min"]
    dv = arr[:, 1] * (stats["dv_max"] - stats["dv_min"]) + stats["dv_min"]
    d = arr[:, 2] * (stats["d_max"] - stats["d_min"]) + stats["d_min"]
    lr = stats["midline"] - d
    return np.stack([ap, dv, lr], axis=1).astype(np.float32)


@torch.no_grad()
def embed_and_predict(backbone, mse_head, signals, src_sr, stats,
                      device, batch_size=64):
    if not signals:
        return {"emb": np.empty((0, 768), dtype=np.float32),
                "pred_xyz": np.empty((0, 3), dtype=np.float32),
                "pred_norm": np.empty((0, 3), dtype=np.float32)}
    embs, preds_norm = [], []
    total = (len(signals) + batch_size - 1) // batch_size
    for i in range(0, len(signals), batch_size):
        batch = np.stack(signals[i:i + batch_size])
        wav = torch.tensor(batch, dtype=torch.float32, device=device)
        if src_sr != 16000:
            wav = torchaudio.functional.resample(wav, src_sr, 16000)
        emb = backbone.encode(wav)
        pred = mse_head(emb)
        embs.append(emb.cpu().numpy().astype(np.float32))
        preds_norm.append(pred.cpu().numpy().astype(np.float32))
        if (i // batch_size) % 10 == 0:
            log(f"    batch {i // batch_size + 1}/{total}")
    emb = np.concatenate(embs, axis=0)
    pred_norm = np.concatenate(preds_norm, axis=0)
    pred_xyz = denormalize(pred_norm, stats)
    return {"emb": emb, "pred_xyz": pred_xyz, "pred_norm": pred_norm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",
                    default="${IBL_DIR}/ray_results/benchmarks/"
                            "finetune_xyz_75k_joint_lambda_3_0_7741664/"
                            "checkpoints/finetune_best_valmse.pt")
    ap.add_argument("--config",
                    default="${IBL_DIR}/Alphabrain_staging/"
                            "pretraining/configs/"
                            "wav2vec2_ibl_v2_75k_ssl_crossneg_b64_clean.yaml")
    ap.add_argument("--ibl-dir",
                    default="${IBL_DIR}/Alphabrain_staging/data/ibl/"
                            "subject_split_v2/eval_v2_100k/probe_val")
    ap.add_argument("--monkey-dir", default="${MONKEY_DIR}")
    ap.add_argument("--ibl-max-samples", type=int, default=5000)
    ap.add_argument("--monkey-samples-per-probe", type=int, default=500)
    ap.add_argument("--ibl-sr", type=int, default=1250)
    ap.add_argument("--monkey-sr", type=int, default=2500)
    ap.add_argument("--annotation",
                    default=str(ALPHA_ROOT / "data/allen_ccf/annotation_25.nrrd"))
    ap.add_argument("--structure-tree",
                    default=str(ALPHA_ROOT / "data/allen_ccf/structure_tree.json"))
    ap.add_argument("--output-dir",
                    default="${RESULTS_DIR}/Neurips_2026/"
                            "per_region_rmse_scatter/may6/xyz_pred_monkey/"
                            "fullft_pathB_75k")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--mesh-step", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-name",
                    default="w2v2 IBL 75k Path B λ=3.0 full-FT (MSE head)")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    backbone, mse_head, stats = load_pathb(args.ckpt, args.config, device)

    # ── IBL ──
    ibl_samples = load_ibl_samples(args.ibl_dir, args.ibl_max_samples, args.seed)
    ibl_sigs = [s[0] for s in ibl_samples]
    ibl_acr = np.array([s[1] for s in ibl_samples], dtype=str)
    ibl_gt = np.array([s[2] for s in ibl_samples], dtype=np.float32)
    log(f"Embedding IBL ({len(ibl_sigs)}) @ {args.ibl_sr} Hz → 16kHz ...")
    ibl_out = embed_and_predict(backbone, mse_head, ibl_sigs, args.ibl_sr,
                                stats, device, args.batch_size)
    ibl_pred = ibl_out["pred_xyz"]

    # Fold IBL GT to LEFT hemisphere for fair error against LEFT-folded preds.
    ibl_gt_lh = ibl_gt.copy()
    rh_mask = ibl_gt_lh[:, 2] > stats["midline"]
    ibl_gt_lh[rh_mask, 2] = 2.0 * stats["midline"] - ibl_gt_lh[rh_mask, 2]

    ibl_err = np.linalg.norm(ibl_pred - ibl_gt_lh, axis=1)
    from sklearn.metrics import r2_score
    ibl_r2 = r2_score(ibl_gt_lh, ibl_pred, multioutput="uniform_average")
    ibl_err_stats = {"mean": float(ibl_err.mean()),
                     "median": float(np.median(ibl_err)),
                     "r2": float(ibl_r2),
                     "n": int(len(ibl_err)),
                     "note": "GT LR folded to LEFT hemisphere (Path B convention)"}
    log(f"IBL: mean_err={ibl_err_stats['mean']:.0f}µm  "
        f"median={ibl_err_stats['median']:.0f}µm  "
        f"R²={ibl_err_stats['r2']:.4f}  n={ibl_err_stats['n']}")

    acr_to_coarse = load_structure_tree(args.structure_tree)
    ibl_coarse = np.array([acr_to_coarse.get(a, "root") for a in ibl_acr],
                          dtype=str)

    # ── Monkey ──
    monkey_pred_list = []
    monkey_meta = []
    for pair, imec, sess, area in MONKEY_PROBES:
        sigs = load_monkey_probe(args.monkey_dir, pair, imec,
                                 args.monkey_samples_per_probe, args.seed)
        if not sigs:
            continue
        log(f"Embedding {pair}·{imec} ({sess}·{area}) — {len(sigs)} samples "
            f"@ {args.monkey_sr} Hz → 16kHz")
        out = embed_and_predict(backbone, mse_head, sigs, args.monkey_sr,
                                stats, device, args.batch_size)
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
        ibl_gt_xyz_lh=ibl_gt_lh,
        ibl_err_um=ibl_err.astype(np.float32),
        ibl_fine_acr=ibl_acr,
        ibl_coarse=ibl_coarse,
        monkey_pred_xyz=monkey_pred,
        monkey_session=monkey_session,
        monkey_probe=monkey_probe,
        monkey_area=monkey_area,
    )
    log(f"Saved {npz_path}")

    with open(os.path.join(args.output_dir, "ibl_err_stats.json"), "w") as f:
        json.dump(ibl_err_stats, f, indent=2)

    # ── Mesh + HTML ──
    verts, faces = build_brain_mesh(args.annotation, step=args.mesh_step)
    html_path = os.path.join(args.output_dir, "brain_xyz_predictions.html")
    build_html(verts, faces,
               ibl_gt_lh, ibl_pred, ibl_acr, ibl_coarse,
               monkey_pred, monkey_session, monkey_probe, monkey_area,
               html_path, args.model_name, ibl_err_stats)
    log(f"Done. Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
