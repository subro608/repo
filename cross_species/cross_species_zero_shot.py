"""Zero-shot cross-species embedding alignment: IBL (309 classes) + Monkey PFC.

Loads an IBL-trained w2v2 SSL checkpoint, embeds:
  - IBL probe_val (25k samples, labels = fine_acr from hierarchy_dict, 309 classes)
  - Monkey PFC (4 probes × N samples, labels = imec0..3 → area 46/8m/8p/45)
under the same model. Produces:
  - Joint PCA + UMAP plots (IBL grey background, monkey colored by probe)
  - Centroid cosine similarity: each monkey probe → all 309 IBL fine_acr regions
  - Top-K nearest-IBL-region per monkey probe (CSV)
  - .npz with all embeddings, labels, source tags

Usage:
    python3 cross_species_zero_shot.py \
        --checkpoint ${IBL_DIR}/ray_results/benchmarks/w2v2_v2_crossneg_75k_5020280/checkpoints/ssl_wav2vec2_best.pt \
        --ibl-split-dir ${IBL_DIR}/data/ibl/subject_split_v2/eval_v2_100k/probe_val \
        --shared-fine-ids ${IBL_DIR}/data/ibl/shared_fine_ids_309.txt \
        --monkey-dir ${MONKEY_DIR} \
        --output-dir ${RESULTS_DIR}/Neurips_2026/cross_species_zero_shot
"""

import argparse
import csv
import glob
import hashlib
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

# Import at module level — see feedback_structseq_lazy_import.md
from backbones.wav2vec2_backbone import Wav2Vec2Backbone  # noqa: E402


# (pair, imec) → (session, area). pair0=251031, pair1=251125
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
# Color by anatomical area (shared across sessions)
AREA_COLOR = {
    "area_8_dlPFC":    "#1f77b4",
    "PMd_premotor":    "#ff7f0e",
    "area_9|46_dlPFC": "#2ca02c",
    "area_45_vlPFC":   "#d62728",
    "area_46_dlPFC":   "#9467bd",
    "area_8m_dlPFC":   "#8c564b",
    "area_8p_dlPFC":   "#e377c2",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_backbone(ckpt_path, device):
    log(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = dict(ckpt.get("config", {}))
    # Skip HF pretrained download: weights come from ckpt anyway.
    config["rand_init"] = True
    # Disable optional aux paths that allocate buffers (queue) we don't need.
    config["queue_size"] = 0
    backbone = Wav2Vec2Backbone(config)
    state_dict = ckpt.get("backbone_state_dict") or ckpt.get("model_state_dict") or ckpt
    missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
    if missing:
        log(f"  load_state_dict missing keys: {len(missing)} (first 3: {missing[:3]})")
    if unexpected:
        log(f"  load_state_dict unexpected keys: {len(unexpected)} (first 3: {unexpected[:3]})")
    encoder_missing = [k for k in missing if k.startswith("model.wav2vec2.encoder")]
    if encoder_missing:
        raise RuntimeError(
            f"Encoder weights missing from checkpoint ({len(encoder_missing)} keys); "
            f"first: {encoder_missing[:3]}"
        )
    backbone.to(device).eval()
    log(f"  Backbone loaded: epoch={ckpt.get('epoch')} probe_acc={ckpt.get('probe_acc')}")
    return backbone


def load_shared_fine_ids(path):
    """Read shared_fine_ids_309.txt → set of int fine_ids and id→acronym map."""
    if not path or not os.path.exists(path):
        return None, None
    fine_ids, acr_map = set(), {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            try:
                fid = int(parts[0])
            except ValueError:
                continue
            fine_ids.add(fid)
            acr_map[fid] = parts[1]
    log(f"  Loaded {len(fine_ids)} shared fine_ids from {os.path.basename(path)}")
    return fine_ids, acr_map


def load_ibl_split(split_dir, allowed_fine_ids=None, max_samples=None, seed=42):
    """Load samples from an IBL compact split directory.

    Each sample tuple: (signal[3750] @ 1250 Hz, meta_str, hierarchy_dict, coords).
    Returns: list of (signal, fine_acr, fine_id, meta_str)
    """
    files = sorted(glob.glob(os.path.join(split_dir, "samples_*.pkl")))
    log(f"IBL split {split_dir}: {len(files)} files")
    if not files:
        raise FileNotFoundError(
            f"No samples_*.pkl found under {split_dir}. Check --ibl-split-dir."
        )
    samples = []
    for fp in files:
        with open(fp, "rb") as f:
            data = pickle.load(f)
        for s in data:
            signal, meta_str, hier, _coords = s
            fid = hier.get("fine_id")
            facr = hier.get("fine_acr")
            if allowed_fine_ids is not None and fid not in allowed_fine_ids:
                continue
            samples.append((signal, facr, fid, meta_str))
        log(f"  loaded {os.path.basename(fp)}: cumulative {len(samples)} kept")
    if not samples:
        raise RuntimeError(
            f"0 IBL samples survived filtering under {split_dir}. "
            f"Check --shared-fine-ids whitelist vs the split."
        )
    if max_samples and len(samples) > max_samples:
        rng = random.Random(seed)
        samples = rng.sample(samples, max_samples)
        log(f"  subsampled to {len(samples)}")
    return samples


def load_monkey_probe(monkey_dir, pair, imec, n_samples, seed=42):
    """Load N random samples from one part0 file of a monkey probe.

    Format: (signal[7500] @ 2500 Hz, meta_str, label_dict, xyz)
    """
    fpath = os.path.join(monkey_dir, f"samples_{imec}_{pair}_part0.pkl")
    if not os.path.exists(fpath):
        log(f"  SKIP {pair}/{imec}: {fpath} missing")
        return []
    log(f"Loading monkey {pair}/{imec} from {os.path.basename(fpath)} ...")
    t0 = time.time()
    with open(fpath, "rb") as f:
        data = pickle.load(f)
    log(f"  loaded {len(data)} samples in {time.time()-t0:.1f}s; subsampling {n_samples}")
    # hashlib.md5 for reproducibility across processes (python hash() is randomized)
    h = hashlib.md5(f"{pair}_{imec}".encode()).hexdigest()
    probe_seed = seed + int(h[:8], 16)
    rng = random.Random(probe_seed)
    indices = rng.sample(range(len(data)), min(n_samples, len(data)))
    probe_key = f"{pair}_{imec}"
    samples = []
    for i in indices:
        signal, meta_str, _label_dict, _xyz = data[i]
        samples.append((signal.astype(np.float32), probe_key, meta_str))
    del data
    return samples


@torch.no_grad()
def embed_signals(backbone, signals, src_sr, device, batch_size=64):
    """Embed a list of np.float32 signals at src_sr Hz. Resamples to 16 kHz."""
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
        if (i // batch_size) % 25 == 0:
            log(f"  embed batch {i // batch_size + 1}/{(len(signals) + batch_size - 1) // batch_size}")
    return np.concatenate(out, axis=0)


def cosine_sim(a, b, eps=1e-12):
    """Cosine similarity matrix [N, M] from a [N,D] and b [M,D]."""
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + eps)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + eps)
    return an @ bn.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--ibl-split-dir", required=True,
                    help="IBL compact split directory (e.g. eval_v2_100k/probe_val)")
    ap.add_argument("--shared-fine-ids", default=None,
                    help="Path to shared_fine_ids_309.txt; restricts IBL labels to these")
    ap.add_argument("--ibl-max-samples", type=int, default=25000)
    ap.add_argument("--ibl-sr", type=int, default=1250)
    ap.add_argument("--monkey-dir", default=os.path.expandvars("${MONKEY_DIR}"))
    ap.add_argument("--monkey-samples-per-probe", type=int, default=2000)
    ap.add_argument("--monkey-sr", type=int, default=2500)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-k", type=int, default=15,
                    help="Top-K nearest IBL fine_acrs reported per monkey probe")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    backbone = load_backbone(args.checkpoint, device)
    allowed, _acr_lookup = load_shared_fine_ids(args.shared_fine_ids)

    # ── IBL embeddings ───────────────────────────────────────────────
    ibl_samples = load_ibl_split(
        args.ibl_split_dir, allowed_fine_ids=allowed,
        max_samples=args.ibl_max_samples, seed=args.seed,
    )
    ibl_signals = [s[0] for s in ibl_samples]
    ibl_labels = np.array([str(s[1]) for s in ibl_samples], dtype=str)
    ibl_fine_ids = np.array([s[2] for s in ibl_samples], dtype=np.int64)
    ibl_meta = np.array([str(s[3]) for s in ibl_samples], dtype=str)
    log(f"IBL: {len(ibl_signals)} samples, {len(np.unique(ibl_labels))} unique fine_acrs")
    log("Embedding IBL ...")
    ibl_emb = embed_signals(backbone, ibl_signals, args.ibl_sr, device, args.batch_size)
    log(f"IBL embeddings: {ibl_emb.shape}")
    del ibl_signals, ibl_samples

    # ── Monkey embeddings (all 8 probes: 2 pairs × 4 imec) ───────────
    monkey_emb_parts = []
    monkey_probe_keys, monkey_areas, monkey_sessions, monkey_meta_list = [], [], [], []
    for (pair, imec), (session, area) in PROBE_AREA.items():
        msamples = load_monkey_probe(args.monkey_dir, pair, imec,
                                     args.monkey_samples_per_probe, args.seed)
        if not msamples:
            continue
        msigs = [s[0] for s in msamples]
        log(f"Embedding monkey {pair}/{imec} ({area}) — {len(msigs)} samples")
        memb = embed_signals(backbone, msigs, args.monkey_sr, device, args.batch_size)
        monkey_emb_parts.append(memb)
        monkey_probe_keys.extend([s[1] for s in msamples])
        monkey_areas.extend([area] * len(msamples))
        monkey_sessions.extend([session] * len(msamples))
        monkey_meta_list.extend([s[2] for s in msamples])
        del msigs, msamples
    if not monkey_emb_parts:
        raise RuntimeError(
            f"No monkey probes loaded from {args.monkey_dir}. "
            "Expected samples_imec{0..3}_pair{0,1}_part0.pkl."
        )
    monkey_emb = np.concatenate(monkey_emb_parts, axis=0)
    monkey_probes = np.array(monkey_probe_keys, dtype=str)
    monkey_area_arr = np.array(monkey_areas, dtype=str)
    monkey_session_arr = np.array(monkey_sessions, dtype=str)
    monkey_meta = np.array([str(m) for m in monkey_meta_list], dtype=str)
    log(f"Monkey embeddings: {monkey_emb.shape}")

    # ── Save embeddings ──────────────────────────────────────────────
    out_npz = os.path.join(args.output_dir, "embeddings.npz")
    np.savez(
        out_npz,
        ibl_embeddings=ibl_emb, ibl_fine_acr=ibl_labels, ibl_fine_id=ibl_fine_ids, ibl_meta=ibl_meta,
        monkey_embeddings=monkey_emb, monkey_probe=monkey_probes,
        monkey_area=monkey_area_arr, monkey_session=monkey_session_arr, monkey_meta=monkey_meta,
    )
    log(f"Saved embeddings → {out_npz}")

    # ── Centroid cosine: monkey probes ↔ IBL fine_acrs ───────────────
    ibl_unique = np.unique(ibl_labels)
    ibl_centroids = np.stack([ibl_emb[ibl_labels == r].mean(axis=0) for r in ibl_unique])
    ibl_counts = np.array([(ibl_labels == r).sum() for r in ibl_unique])
    log(f"IBL centroids: {ibl_centroids.shape} ({len(ibl_unique)} regions)")

    monkey_unique = np.unique(monkey_probes)
    monkey_centroids = np.stack([monkey_emb[monkey_probes == p].mean(axis=0) for p in monkey_unique])
    log(f"Monkey centroids: {monkey_centroids.shape}")

    # similarity matrix [num_monkey_probes, num_ibl_regions]
    sim = cosine_sim(monkey_centroids, ibl_centroids)
    np.savez(
        os.path.join(args.output_dir, "centroid_cosine.npz"),
        monkey_probes=monkey_unique, ibl_fine_acrs=ibl_unique,
        ibl_counts=ibl_counts, sim=sim,
    )

    # Top-K nearest IBL fine_acrs per monkey probe
    # Reverse lookup: probe_key (pair_imec) → area
    key_to_area = {f"{p}_{i}": a for (p, i), (_s, a) in PROBE_AREA.items()}
    csv_path = os.path.join(args.output_dir, "nearest_ibl_regions.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fout:
        w = csv.writer(fout)
        w.writerow(["monkey_probe", "monkey_area", "rank", "ibl_fine_acr", "cosine_sim", "ibl_n"])
        for pi, probe in enumerate(monkey_unique):
            order = np.argsort(-sim[pi])[:args.top_k]
            for rank, j in enumerate(order, start=1):
                w.writerow([probe, key_to_area.get(probe, "?"), rank,
                            ibl_unique[j], f"{sim[pi, j]:.4f}", int(ibl_counts[j])])
    log(f"Saved top-{args.top_k} nearest IBL regions per monkey probe → {csv_path}")

    # ── Joint PCA + UMAP plots ───────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    all_emb = np.concatenate([ibl_emb, monkey_emb], axis=0)
    all_src = np.concatenate([np.full(len(ibl_emb), "ibl"), np.full(len(monkey_emb), "monkey")])
    all_label = np.concatenate([ibl_labels, monkey_probes])

    log("Joint PCA ...")
    scaler = StandardScaler().fit(all_emb)
    emb_scaled = scaler.transform(all_emb)
    pca = PCA(n_components=3, random_state=0).fit(emb_scaled)
    pca_xyz = pca.transform(emb_scaled)
    var = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(11, 9))
    is_ibl = all_src == "ibl"
    ax.scatter(pca_xyz[is_ibl, 0], pca_xyz[is_ibl, 1],
               c="#cccccc", s=4, alpha=0.30, edgecolors="none", label=f"IBL ({is_ibl.sum()})")
    for probe in monkey_unique:
        m = (all_src == "monkey") & (all_label == probe)
        area = key_to_area.get(probe, probe)
        marker = "o" if probe.startswith("pair0") else "D"
        ax.scatter(pca_xyz[m, 0], pca_xyz[m, 1],
                   c=AREA_COLOR.get(area, "#000"), s=22, alpha=0.80,
                   edgecolors="black", linewidth=0.4, marker=marker,
                   label=f"{probe} · {area} ({m.sum()})")
    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_title("Cross-species joint PCA — IBL (309 fine_acrs, grey) + Monkey PFC (colored)")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "joint_pca_2d.png"), dpi=160)
    plt.close(fig)
    log("Saved joint_pca_2d.png")

    # UMAP (optional)
    try:
        import umap
        log("Joint UMAP ...")
        reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3,
                            random_state=42, metric="cosine")
        umap_xy = reducer.fit_transform(emb_scaled)
        fig, ax = plt.subplots(figsize=(11, 9))
        ax.scatter(umap_xy[is_ibl, 0], umap_xy[is_ibl, 1],
                   c="#cccccc", s=4, alpha=0.30, edgecolors="none", label=f"IBL ({is_ibl.sum()})")
        for probe in monkey_unique:
            m = (all_src == "monkey") & (all_label == probe)
            area = key_to_area.get(probe, probe)
            marker = "o" if probe.startswith("pair0") else "D"
            ax.scatter(umap_xy[m, 0], umap_xy[m, 1],
                       c=AREA_COLOR.get(area, "#000"), s=22, alpha=0.80,
                       edgecolors="black", linewidth=0.4, marker=marker,
                       label=f"{probe} · {area} ({m.sum()})")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_title("Cross-species joint UMAP (cosine) — IBL grey + Monkey PFC")
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(args.output_dir, "joint_umap_2d.png"), dpi=160)
        plt.close(fig)
        log("Saved joint_umap_2d.png")
    except ImportError:
        log("umap-learn not installed; skipping UMAP")

    log("DONE")


if __name__ == "__main__":
    main()
