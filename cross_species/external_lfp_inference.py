#!/usr/bin/env python3
"""
Run LFP2Vec inference on external LFP binary files (SpikeGLX / CellExplorer).

Reads a raw .lfp binary (int16, channels-interleaved), chunks each channel
into non-overlapping 3-second windows on the fly, extracts frozen embeddings
with a pretrained SSL backbone, and runs a trained linear probe to predict
Allen CCF brain regions.

Outputs:
  - predictions.npz: per-chunk predictions, probabilities, embeddings
  - prediction_stability.png: prediction consistency per channel over time
  - region_summary.csv: majority-vote region per channel

Usage:
    singularity exec --nv ${CONTAINER_DIR}/w2v2_cuda_cu128_ray.sif \\
        python3 Lfp2vec_benchmarks/scripts/infer_external_lfp.py \\
            --lfp ${MISHI_DIR}/5DAYS/TES_sResp_M05_20240729/TES_sResp_M05_20240729.lfp \\
            --checkpoint ${RESULTS_DIR}/Neurips_2026/w2v2_1M_probe_dist_v2_matched/checkpoints/ssl_wav2vec2_best.pt \\
            --n-channels 385 --lfp-sr 1250 \\
            --output-dir ${RESULTS_DIR}/Neurips_2026/external_inference/mishi_20240729
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
ALPHABRAIN_ROOT = PROJECT_ROOT.parent / "repo"
sys.path.insert(0, str(ALPHABRAIN_ROOT))

from backbones import get_backbone
from utils.preprocessing import preprocess_batch
from scripts.finetune_xyz_gaussian import GaussianXYZHead


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Dataset: memory-mapped LFP binary → 3-sec chunks ──────────────────

class LfpChunkDataset(Dataset):
    """Memory-mapped chunking of a raw .lfp binary file.

    File layout: int16, channels-interleaved (SpikeGLX convention).
    Each row = one timepoint across all channels.
    """

    def __init__(self, lfp_path, n_channels, lfp_sr, chunk_sec=3.0,
                 skip_last_channel=True, model_input_sr=1250):
        """
        Args:
            lfp_path: path to .lfp binary (int16)
            n_channels: total channels in file (including sync if present)
            lfp_sr: sampling rate of LFP in Hz
            chunk_sec: chunk duration in seconds
            skip_last_channel: if True, drop last channel (sync/aux)
            model_input_sr: target SR for model input (1250 Hz for LFP2Vec)
        """
        self.lfp_path = lfp_path
        self.n_channels = n_channels
        self.lfp_sr = lfp_sr
        self.model_input_sr = model_input_sr
        self.chunk_samples = int(chunk_sec * lfp_sr)
        self.model_chunk_samples = int(chunk_sec * model_input_sr)
        self.skip_last = skip_last_channel
        self.n_neural = n_channels - 1 if skip_last_channel else n_channels
        self.needs_resample = (lfp_sr != model_input_sr)

        # Memory-map the file
        file_size = os.path.getsize(lfp_path)
        self.total_timepoints = file_size // (n_channels * 2)  # int16 = 2 bytes
        self.n_chunks_per_channel = self.total_timepoints // self.chunk_samples
        self.total_duration_sec = self.total_timepoints / lfp_sr

        # Total items = n_neural_channels × n_chunks
        self.n_items = self.n_neural * self.n_chunks_per_channel

        # Memory-map as (timepoints, channels)
        self.mmap = np.memmap(lfp_path, dtype=np.int16, mode='r',
                              shape=(self.total_timepoints, n_channels))

        resample_note = (f" (will resample {lfp_sr}→{model_input_sr} Hz)"
                         if self.needs_resample else "")
        log(f"LFP: {self.total_timepoints:,} timepoints, "
            f"{self.total_duration_sec:.1f}s ({self.total_duration_sec/60:.1f} min), "
            f"{self.n_neural} neural channels, "
            f"{self.n_chunks_per_channel} chunks/channel, "
            f"{self.n_items:,} total chunks{resample_note}")

    def __len__(self):
        return self.n_items

    def __getitem__(self, idx):
        # idx → (channel_idx, chunk_idx)
        ch_idx = idx // self.n_chunks_per_channel
        chunk_idx = idx % self.n_chunks_per_channel

        t_start = chunk_idx * self.chunk_samples
        t_end = t_start + self.chunk_samples

        # Read chunk from memory-mapped file
        signal = self.mmap[t_start:t_end, ch_idx].astype(np.float32)

        # Resample to model input SR if needed (e.g. 2500→1250 Hz)
        if self.needs_resample:
            from scipy.signal import resample
            signal = resample(signal, self.model_chunk_samples).astype(np.float32)

        return signal, ch_idx, chunk_idx


# ── Model loading ─────────────────────────────────────────────────────

def load_model(checkpoint_path, device, config_path=None):
    """Load backbone from checkpoint.

    Forces rand_init=True to skip HF download and avoid the dual-snapshot trap
    (see feedback_w2v2_rand_init_inference.md / feedback_hf_dual_snapshot.md).
    Since we always load weights from the local ckpt, HF pretrained weights are
    redundant.

    If `config_path` is given (yaml), use it to build the backbone config;
    otherwise fall back to `ckpt["config"]`.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if config_path is not None:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    elif "config" in ckpt:
        config = dict(ckpt["config"])
    else:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} has no 'config' key; "
            "pass --config pointing to the backbone yaml."
        )

    # Force rand_init=True: ckpt has all weights, no HF download needed.
    config["rand_init"] = True
    backbone_name = config.get("backbone", "wav2vec2")

    log(f"Loading {backbone_name} backbone (rand_init=True, "
        f"hidden_dim={config.get('hidden_size', 768)})")
    backbone = get_backbone(backbone_name, config)

    if "backbone_state_dict" not in ckpt:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} missing 'backbone_state_dict'."
        )
    bsd = ckpt["backbone_state_dict"]
    missing, unexpected = backbone.load_state_dict(bsd, strict=False)
    log(f"  backbone: loaded {len(bsd)} keys "
        f"(missing={len(missing)}, unexpected={len(unexpected)})")
    # Critical: with rand_init=True, any drift between yaml config and the ckpt
    # leaves part of the backbone randomly initialized. Fail loudly instead.
    if missing or unexpected:
        raise RuntimeError(
            f"Backbone state_dict mismatch — refusing to silently run with "
            f"random weights. missing[:5]={missing[:5]} "
            f"unexpected[:5]={unexpected[:5]}"
        )
    backbone = backbone.to(device)
    backbone.eval()

    epoch = ckpt.get("epoch", ckpt.get("best_epoch", "?"))
    val_loss = ckpt.get("val_loss", "?")
    probe_acc = ckpt.get("probe_acc", "?")
    log(f"Checkpoint: epoch={epoch}, val_loss={val_loss}, probe_acc={probe_acc}")

    return backbone, config, ckpt


def load_gauss_head(ckpt, hidden_dim, device):
    """Load GaussianXYZHead from a ft_gauss ckpt ('head_state_dict' key)."""
    if "head_state_dict" not in ckpt:
        raise RuntimeError("ckpt missing 'head_state_dict' — not a ft_gauss ckpt")
    head = GaussianXYZHead(input_dim=hidden_dim)
    h_missing, h_unexpected = head.load_state_dict(ckpt["head_state_dict"], strict=True)
    log(f"  gauss head: loaded {len(ckpt['head_state_dict'])} keys "
        f"(missing={len(h_missing)}, unexpected={len(h_unexpected)})")
    head = head.to(device)
    head.eval()
    return head


def load_coord_norm(coord_norm_path):
    """Load y_mean, y_std (µm) from coord_normalization.json."""
    with open(coord_norm_path) as f:
        cn = json.load(f)
    y_mean = np.array(cn["y_mean"], dtype=np.float32)
    y_std = np.array(cn["y_std"], dtype=np.float32)
    log(f"Coord norm: y_mean={y_mean}  y_std={y_std}")
    return y_mean, y_std


def load_probe(probe_path, hidden_dim, num_classes, device):
    """Load a trained linear probe head (supports repo format or raw state_dict)."""
    state = torch.load(probe_path, map_location="cpu", weights_only=False)

    # Repo format: dict with 'head_state_dict' key
    if isinstance(state, dict) and "head_state_dict" in state:
        head_state = state["head_state_dict"]
        # Detect head type from state dict keys
        if any("proj" in k for k in head_state):
            raise ValueError("MLP probe heads not supported — use linear probe weights")
        probe = nn.Linear(hidden_dim, num_classes)
        probe.load_state_dict(head_state)
    else:
        # Raw nn.Linear state dict
        probe = nn.Linear(hidden_dim, num_classes)
        probe.load_state_dict(state)

    probe = probe.to(device)
    probe.eval()
    return probe


def load_label_map(metadata_path):
    """Build {class_id (0..N-1) → acronym} matching CompactDataset's
    _effective_label_map at atlas_depth=9 (sorted set of fine_id_to_acr values)."""
    import pickle
    with open(metadata_path, "rb") as f:
        meta = pickle.load(f)
    if "fine_id_to_acr" in meta:
        all_acrs = sorted(set(meta["fine_id_to_acr"].values()))
        return {i: acr for i, acr in enumerate(all_acrs)}
    if "id_to_name" in meta:
        return meta["id_to_name"]
    return None


# ── Inference ─────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(backbone, dataloader, device, probe=None, gauss_head=None,
                  y_mean=None, y_std=None, output_dir=None):
    """Extract predictions for all chunks. Saves embeddings incrementally to disk.

    Returns dict with predictions, channel_ids, chunk_ids (kept in RAM — small).
    If `gauss_head` is provided, also computes per-chunk XYZ predictions
    (µ, log_var, pred_xyz in µm CCF).
    Embeddings written to output_dir/embeddings_raw.npy via memmap to avoid OOM.
    """
    total_items = len(dataloader.dataset)
    hidden_dim = backbone.hidden_dim

    # Pre-allocate memmap for embeddings (avoids OOM on long recordings)
    emb_path = os.path.join(output_dir, "embeddings_raw.npy") if output_dir else None
    emb_mmap = None
    if emb_path:
        emb_mmap = np.memmap(emb_path, dtype=np.float32, mode="w+",
                             shape=(total_items, hidden_dim))

    # Pre-allocate per-chunk XYZ outputs (3 floats each — small, keep in RAM)
    have_gauss = gauss_head is not None
    if have_gauss and (y_mean is None or y_std is None):
        raise ValueError("gauss_head given without y_mean/y_std for de-normalization")

    all_channels = []
    all_chunks = []
    all_preds = []
    all_mu = []
    all_logvar = []
    write_ptr = 0

    for batch_idx, (signals, ch_ids, chunk_ids) in enumerate(dataloader):
        signals = signals.float().to(device, non_blocking=True)
        signals = preprocess_batch(signals, backbone.needs_resampling)

        emb = backbone.encode(signals)  # [B, D]
        B = emb.shape[0]

        # Write embeddings to memmap
        if emb_mmap is not None:
            emb_mmap[write_ptr:write_ptr + B] = emb.cpu().numpy()
            write_ptr += B

        all_channels.append(ch_ids.numpy())
        all_chunks.append(chunk_ids.numpy())

        if probe is not None:
            logits = probe(emb)
            preds = logits.argmax(dim=-1)
            all_preds.append(preds.cpu().numpy())

        if have_gauss:
            mu, log_var = gauss_head(emb)
            all_mu.append(mu.cpu().numpy().astype(np.float32))
            all_logvar.append(log_var.cpu().numpy().astype(np.float32))

        if (batch_idx + 1) % 100 == 0:
            done = write_ptr
            log(f"  {done:,}/{total_items:,} chunks ({100*done/total_items:.1f}%)")

    if emb_mmap is not None:
        emb_mmap.flush()

    results = {
        "channel_ids": np.concatenate(all_channels, axis=0),
        "chunk_ids": np.concatenate(all_chunks, axis=0),
    }
    if all_preds:
        results["predictions"] = np.concatenate(all_preds, axis=0)
    if have_gauss:
        mu_norm = np.concatenate(all_mu, axis=0)
        log_var = np.concatenate(all_logvar, axis=0)
        pred_xyz = mu_norm * y_std[None, :] + y_mean[None, :]
        results["mu_norm"] = mu_norm
        results["log_var"] = log_var
        results["pred_xyz"] = pred_xyz.astype(np.float32)
    if emb_path:
        results["embeddings_path"] = emb_path

    return results


# ── Visualization ─────────────────────────────────────────────────────

ALLEN_STRUCTURE_TREE = (
    "${REPO_ROOT}/data/allen_ccf/structure_tree.json"
)


def _load_allen_acr_to_color(path=ALLEN_STRUCTURE_TREE):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        tree = json.load(f)
    out = {}
    for n in tree:
        a, c = n.get("acronym"), n.get("color_hex_triplet")
        if a and c:
            out[a] = "#" + c.upper()
    return out


def _allen_listed_cmap(label_map, fallback="#888888"):
    """ListedColormap with one Allen color per class_id (0..N-1)."""
    from matplotlib.colors import ListedColormap, to_rgba
    acr2col = _load_allen_acr_to_color()
    n = (max(label_map.keys()) + 1) if label_map else 1
    return ListedColormap([
        to_rgba(acr2col.get(label_map.get(i, ""), fallback))
        for i in range(n)
    ])


def plot_stability(results, n_channels, n_chunks, label_map, output_dir):
    """Plot prediction stability: channel × time heatmap with region labels."""
    preds = results["predictions"]
    ch_ids = results["channel_ids"]
    chunk_ids = results["chunk_ids"]

    pred_grid = np.full((n_channels, n_chunks), -1, dtype=np.int32)
    for i in range(len(preds)):
        pred_grid[ch_ids[i], chunk_ids[i]] = preds[i]

    acr_for = (lambda cid: label_map.get(int(cid), f"id{cid}")) if label_map \
        else (lambda cid: f"id{cid}")
    cmap = _allen_listed_cmap(label_map)

    fig, axes = plt.subplots(1, 2, figsize=(22, 10),
                             gridspec_kw={"width_ratios": [4, 1]})

    ax = axes[0]
    im = ax.imshow(pred_grid, aspect="auto", interpolation="nearest",
                   cmap=cmap, vmin=-0.5, vmax=cmap.N - 0.5)
    ax.set_xlabel("Time chunk (3s windows)", fontsize=12)
    ax.set_ylabel("Channel index", fontsize=12)
    ax.set_title("Predicted brain region per channel per time chunk", fontsize=14)

    # Per-channel majority + consistency
    majority = np.zeros(n_channels, dtype=np.int32)
    consistency = np.zeros(n_channels, dtype=np.float32)
    for ch in range(n_channels):
        valid = pred_grid[ch][pred_grid[ch] >= 0]
        if len(valid) > 0:
            vals, counts = np.unique(valid, return_counts=True)
            majority[ch] = vals[counts.argmax()]
            consistency[ch] = counts.max() / len(valid)

    # Inline acronym annotations: label the largest contiguous run per region per channel
    valid_chs = np.where(consistency > 0)[0]
    if len(valid_chs):
        seen_per_region = {}
        for ch in valid_chs:
            row = pred_grid[ch]
            if row.max() < 0:
                continue
            # find contiguous runs of the channel's majority class
            mj = majority[ch]
            mask = row == mj
            if not mask.any():
                continue
            edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]
            lengths = ends - starts
            best = lengths.argmax()
            if lengths[best] < max(20, n_chunks // 200):
                continue
            mid = (starts[best] + ends[best]) // 2
            # one annotation per (region) to avoid overlap; pick the best (longest run)
            prev = seen_per_region.get(int(mj))
            if prev is None or lengths[best] > prev[2]:
                seen_per_region[int(mj)] = (ch, mid, int(lengths[best]))
        for cid, (ch, mid, _l) in seen_per_region.items():
            ax.text(mid, ch, acr_for(cid),
                    color="black", fontsize=8, ha="center", va="center",
                    bbox=dict(facecolor="white", alpha=0.7, edgecolor="none",
                              boxstyle="round,pad=0.15"))

    # Discrete colorbar with acronym tick labels (only classes actually predicted)
    used_classes = sorted(np.unique(preds).tolist())
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02,
                        ticks=used_classes)
    cbar.ax.set_yticklabels([f"{cid} {acr_for(cid)}" for cid in used_classes],
                            fontsize=7)
    cbar.set_label("Predicted region (class_id  acr)", fontsize=10)

    # Right: majority vote per channel, y-tick labels = acronym
    ax2 = axes[1]
    colors = [cmap(majority[ch]) for ch in range(n_channels)]
    ax2.barh(range(n_channels), consistency, color=colors, height=1.0)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Consistency\n(fraction agreeing)", fontsize=10)
    ax2.set_ylabel("Channel", fontsize=10)
    ax2.set_title("Majority vote\nconsistency", fontsize=12)
    ax2.invert_yaxis()
    # Sparse y-ticks (every ~25 channels) labeled "ch — acr"
    step = max(1, n_channels // 30)
    yticks = list(range(0, n_channels, step))
    ax2.set_yticks(yticks)
    ax2.set_yticklabels([f"{ch}: {acr_for(majority[ch])}" for ch in yticks],
                        fontsize=7)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "prediction_stability.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved: {out_path}")

    # ── Summary CSV ──
    csv_path = os.path.join(output_dir, "region_summary.csv")
    with open(csv_path, "w") as f:
        f.write("channel,majority_region_id,majority_region_name,consistency,"
                "n_chunks,unique_predictions\n")
        for ch in range(n_channels):
            valid = pred_grid[ch][pred_grid[ch] >= 0]
            n_valid = len(valid)
            n_unique = len(np.unique(valid)) if n_valid > 0 else 0
            region_name = ""
            if label_map and majority[ch] in label_map:
                region_name = label_map[majority[ch]]
            f.write(f"{ch},{majority[ch]},{region_name},{consistency[ch]:.4f},"
                    f"{n_valid},{n_unique}\n")
    log(f"Saved: {csv_path}")

    return majority, consistency


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run LFP2Vec inference on external LFP binary files")
    parser.add_argument("--lfp", required=True, help="Path to .lfp binary file")
    parser.add_argument("--checkpoint", required=True,
                        help="Checkpoint path — either SSL ckpt (has 'config') "
                             "or ft_gauss ckpt (use with --config).")
    parser.add_argument("--config", default=None,
                        help="Backbone yaml config (required if ckpt has no 'config').")
    parser.add_argument("--ft-gauss-ckpt", default=None,
                        help="Optional separate ft_gauss ckpt. If given, its "
                             "backbone_state_dict overrides --checkpoint and its "
                             "head_state_dict is loaded for XYZ prediction.")
    parser.add_argument("--coord-norm", default=None,
                        help="coord_normalization.json for de-normalizing µ → µm CCF. "
                             "Required if XYZ prediction requested.")
    parser.add_argument("--probe-weights", default=None,
                        help="Trained linear probe weights (.pt). If not provided, "
                             "trains a quick probe from lp_eval data.")
    parser.add_argument("--n-channels", type=int, default=385,
                        help="Total channels in LFP file (default: 385)")
    parser.add_argument("--lfp-sr", type=int, default=1250,
                        help="LFP sampling rate in Hz (default: 1250)")
    parser.add_argument("--chunk-sec", type=float, default=3.0,
                        help="Chunk duration in seconds (default: 3.0)")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Inference batch size (default: 128)")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for results")
    parser.add_argument("--metadata",
                        default="${REPO_ROOT}/"
                                "blind_localization/data/atlas_data/"
                                "compact_atlas_lp_eval/metadata.pkl",
                        help="Path to lp_eval metadata.pkl for label mapping")
    parser.add_argument("--lp-eval-dir",
                        default="${REPO_ROOT}/"
                                "blind_localization/data/atlas_data/"
                                "compact_atlas_lp_eval",
                        help="Path to lp_eval dataset for training probe")
    parser.add_argument("--max-channels", type=int, default=0,
                        help="Limit to first N channels (0=all, for quick test)")
    parser.add_argument("--no-skip-sync", action="store_true",
                        help="Don't skip the last channel (sync/aux)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # Load backbone. Prefer ft_gauss ckpt for weights (fine-tuned), fall back
    # to --checkpoint.
    backbone_ckpt_path = args.ft_gauss_ckpt or args.checkpoint
    backbone, config, backbone_ckpt = load_model(
        backbone_ckpt_path, device, config_path=args.config
    )
    hidden_dim = config.get("hidden_size", 768)

    # Optional: Gaussian XYZ head
    gauss_head = None
    y_mean = None
    y_std = None
    if args.ft_gauss_ckpt is not None:
        if args.coord_norm is None:
            raise ValueError("--ft-gauss-ckpt requires --coord-norm")
        gauss_head = load_gauss_head(backbone_ckpt, hidden_dim, device)
        y_mean, y_std = load_coord_norm(args.coord_norm)

    # Load label map
    label_map = None
    if os.path.exists(args.metadata):
        label_map = load_label_map(args.metadata)
        if label_map:
            log(f"Loaded label map: {len(label_map)} classes")

    # Load or train probe
    probe = None
    num_classes = len(label_map) if label_map else 116

    if args.probe_weights and os.path.exists(args.probe_weights):
        probe = load_probe(args.probe_weights, hidden_dim, num_classes, device)
        log(f"Loaded probe from {args.probe_weights}")
    else:
        log("No probe weights provided — training quick linear probe on lp_eval...")
        probe = train_quick_probe(backbone, args.lp_eval_dir, hidden_dim,
                                  num_classes, device)

    # Create dataset
    dataset = LfpChunkDataset(
        args.lfp, args.n_channels, args.lfp_sr, args.chunk_sec,
        skip_last_channel=not args.no_skip_sync
    )

    if args.max_channels > 0:
        # Limit to first N channels
        n_items = args.max_channels * dataset.n_chunks_per_channel
        dataset.n_items = min(n_items, dataset.n_items)
        dataset.n_neural = min(args.max_channels, dataset.n_neural)
        log(f"Limited to {dataset.n_neural} channels, {dataset.n_items:,} chunks")

    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True, prefetch_factor=4
    )

    # Guard: no chunks for very short files
    if len(dataset) == 0:
        log("ERROR: LFP file too short for even one 3-sec chunk. Exiting.")
        return

    # Run inference
    log("Starting inference...")
    t0 = time.time()
    results = run_inference(
        backbone, dataloader, device,
        probe=probe, gauss_head=gauss_head,
        y_mean=y_mean, y_std=y_std,
        output_dir=args.output_dir,
    )
    elapsed = time.time() - t0
    log(f"Inference done in {elapsed:.1f}s "
        f"({len(dataset)/elapsed:.0f} chunks/sec)")
    if "pred_xyz" in results:
        log(f"pred_xyz: shape={results['pred_xyz'].shape}, "
            f"µm range x=[{results['pred_xyz'][:,0].min():.0f}, {results['pred_xyz'][:,0].max():.0f}] "
            f"y=[{results['pred_xyz'][:,1].min():.0f}, {results['pred_xyz'][:,1].max():.0f}] "
            f"z=[{results['pred_xyz'][:,2].min():.0f}, {results['pred_xyz'][:,2].max():.0f}]")

    # Save predictions (small — no embeddings, those are in memmap)
    npz_path = os.path.join(args.output_dir, "predictions.npz")
    save_dict = {k: v for k, v in results.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(npz_path, **save_dict)
    log(f"Saved: {npz_path} ({os.path.getsize(npz_path)/1e6:.1f} MB)")
    # Sidecar JSON with class_id → region_name map so the npz stays pure numeric.
    if label_map is not None:
        map_path = os.path.join(args.output_dir, "label_map.json")
        with open(map_path, "w") as f:
            json.dump({int(k): str(v) for k, v in label_map.items()}, f, indent=2)
        log(f"Saved: {map_path}")
    if "embeddings_path" in results:
        emb_size = os.path.getsize(results["embeddings_path"]) / 1e6
        log(f"Embeddings memmap: {results['embeddings_path']} ({emb_size:.1f} MB)")

    # Plot stability
    if "predictions" in results:
        plot_stability(results, dataset.n_neural,
                       dataset.n_chunks_per_channel, label_map, args.output_dir)

    # Print summary
    if "predictions" in results:
        preds = results["predictions"]
        unique, counts = np.unique(preds, return_counts=True)
        log(f"\nPrediction summary: {len(unique)} unique classes predicted")
        top_k = min(20, len(unique))
        sort_idx = np.argsort(-counts)[:top_k]
        for i in sort_idx:
            name = label_map.get(unique[i], "?") if label_map else "?"
            log(f"  Class {unique[i]:3d} ({name:>10s}): "
                f"{counts[i]:,} chunks ({100*counts[i]/len(preds):.1f}%)")


def train_quick_probe(backbone, lp_eval_dir, hidden_dim, num_classes, device):
    """Train a quick linear probe on lp_eval train split.

    CompactDataset returns 3-tuple: (signal, label_id, coords).
    We use gpu_resample=True so signal stays at 1250Hz and preprocess_batch
    handles resampling on GPU (avoids double-resampling).
    atlas_depth=9 gives 116-class labels matching lp_eval.
    """
    from blind_localization.data.lazyloader_dataset import CompactDataset

    log("Loading lp_eval train split for probe training...")
    train_dir = os.path.join(lp_eval_dir, "train")
    train_ds = CompactDataset(
        train_dir,
        include_labels=True,
        atlas_depth=9,         # 116-class fine-grained labels
        gpu_resample=True,     # keep at 1250Hz, resample on GPU via preprocess_batch
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,
                              num_workers=4, pin_memory=True)

    # Extract embeddings
    log("Extracting train embeddings...")
    all_emb, all_labels = [], []
    with torch.no_grad():
        for batch in train_loader:
            signals, labels, _ = batch  # CompactDataset returns (signal, label, coords)
            signals = signals.float().to(device)
            signals = preprocess_batch(signals, backbone.needs_resampling)
            emb = backbone.encode(signals)
            all_emb.append(emb.cpu())
            all_labels.append(labels)
            if sum(e.shape[0] for e in all_emb) >= 50000:
                break

    train_emb = torch.cat(all_emb)
    train_labels = torch.cat(all_labels).long()

    # Filter out samples with label=-1 (unmapped atlas regions)
    valid = train_labels >= 0
    train_emb = train_emb[valid]
    train_labels = train_labels[valid]
    log(f"Train embeddings: {train_emb.shape} ({valid.sum()} valid of {len(valid)})")

    # Train linear probe
    probe = nn.Linear(hidden_dim, num_classes).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_emb_gpu = train_emb.to(device)
    train_labels_gpu = train_labels.to(device)

    for epoch in range(30):
        perm = torch.randperm(train_emb_gpu.shape[0])
        total_loss = 0
        n_batches = 0
        for i in range(0, len(perm), 512):
            idx = perm[i:i+512]
            logits = probe(train_emb_gpu[idx])
            loss = criterion(logits, train_labels_gpu[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                all_logits = probe(train_emb_gpu)
                acc = (all_logits.argmax(1) == train_labels_gpu).float().mean()
                log(f"  Probe epoch {epoch+1}: loss={total_loss/n_batches:.4f}, "
                    f"train_acc={acc:.4f}")

    probe.eval()
    log("Quick probe trained")
    return probe


if __name__ == "__main__":
    main()
