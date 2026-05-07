#!/usr/bin/env python3
"""End-to-end xyz fine-tuning on top of an SSL pretrain ckpt.

Two modes:
  - supervised:  init from SSL ckpt, drop SSL/CD losses, unfreeze the encoder,
                 train encoder + xyz heads on probe_train xyz labels only.
  - joint:       keep SSL+CD losses on the unlabeled SSL-train pool, AND apply
                 xyz MSE+NLL on probe_train batches. Round-robin interleave.

Both modes share the same xyz head structure: a single linear MSE head
(`nn.Linear(768, 3)`) AND a Gaussian NLL head (`GaussianLinearProbe(768)`),
trained jointly. Encoder features are mean-pooled over time, then both heads
are applied to (B, 768).

Target = per-channel xyz (matches the headline `_perchannel` evaluation,
not centroid). Folded LR via the same `CentroidNormalizer` used by the
frozen-probe pipeline.

Saved checkpoint format is back-compat with `eval_regression_probe.py` —
`backbone_state_dict` + `config` keys are unchanged so the eval script can
load it as if it were an SSL ckpt. We additionally store
`mse_head_state_dict` and `gauss_head_state_dict` so eval can skip
re-fitting fresh probes when run with `--use_model_head`.
"""

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)         # repo root
PRETRAIN_ROOT = os.path.join(PROJECT_ROOT, "pretraining")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PRETRAIN_ROOT)                  # exposes `backbones`, `utils.preprocessing`, `utils.probe_distance_sampler`
sys.path.insert(0, SCRIPT_DIR)                     # exposes `eval_regression_probe`

from backbones import get_backbone
from utils.preprocessing import preprocess_batch
from utils.probe_distance_sampler import (
    SameProbeBatchSampler,
    ChannelAwareDataset,
    ChannelDistanceContrastiveLoss,
    parse_channel_id,
)

from eval_regression_probe import (
    CentroidNormalizer,
    GaussianLinearProbe,
    GaussianNLL3D,
    compute_region_centroids,
)


def log(msg, *, flush=True):
    """Lightweight stdout logger (replaces train_ssl.log)."""
    print(msg, flush=flush)


# ────────────────────────────────────────────────────────────────────────────
#                      Probe-train dataset wrapper
# ────────────────────────────────────────────────────────────────────────────

class LabeledProbeTrainDataset(torch.utils.data.Dataset):
    """Wraps a CompactDataset to yield (signal, channel_number, coords_xyz_um).

    coords_xyz_um is the (ap, dv, lr) tuple from `CompactDataset.__getitem__`'s
    third element, in raw µm. The training loop normalises via
    `CentroidNormalizer.encode()`.

    channel_number is parsed from meta_str (NP1.0 layout) so the joint mode
    can compute CD loss on the same probe-train batches.
    """

    def __init__(self, base_dataset):
        self.base = base_dataset
        self._channel_numbers = self._build_channel_index()

    def _build_channel_index(self):
        import pickle as _pkl
        compact_dir = self.base.compact_dir
        idx_data = _pkl.load(open(os.path.join(compact_dir, 'compact_index.pkl'), 'rb'))
        channels = []
        for fid in range(idx_data['n_files']):
            fpath = os.path.join(compact_dir, f'samples_{fid:06d}.pkl')
            samples = _pkl.load(open(fpath, 'rb'))
            for s in samples:
                meta = s[1] if len(s) >= 2 and isinstance(s[1], str) else ""
                channels.append(parse_channel_id(meta))
        return channels

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sig, _meta, coords = self.base[idx]
        ch = self._channel_numbers[idx] if self._channel_numbers else -1
        # coords is (ap, dv, lr) in µm
        return (sig,
                int(ch),
                np.asarray(coords, dtype=np.float32))


# ────────────────────────────────────────────────────────────────────────────
#                       Per-channel xyz target collection
# ────────────────────────────────────────────────────────────────────────────

def collect_probe_train_meta(ds):
    """Pull (coords_µm, fine_ids) out of a CompactDataset for normaliser fit.

    Mirrors `eval_regression_probe.collect_meta()` but does NOT need the
    full meta_str (we don't need to identify rows here — just fit the
    normaliser bounding box and the centroids).
    """
    n = len(ds)
    coords = np.zeros((n, 3), dtype=np.float64)
    fids = np.zeros(n, dtype=np.int64)
    for i in range(n):
        _, _, c = ds[i]
        h = ds.get_hierarchy(i)
        coords[i, 0] = float(c[0])
        coords[i, 1] = float(c[1])
        coords[i, 2] = float(c[2])
        fids[i] = int(h["fine_id"]) if h and "fine_id" in h else 0
    return coords, fids


def fit_normaliser_per_channel(probe_train_ds, probe_val_ds):
    """Build a `CentroidNormalizer` that covers per-channel (not centroid) xyz.

    Mirrors `eval_regression_probe.py` lines ~795-817 for `per_channel_xyz`:
    centroids fit the *initial* bounding box, then the box is widened to
    cover the actual per-channel coords on probe_train + probe_val so
    folded-LR-encoded targets stay within [0, 1].

    The centroids dict is also returned so the eval pipeline downstream
    (Kabsch refinement etc.) can be reproduced.
    """
    log("Collecting probe_train + probe_val coords/fine_ids for normaliser…")
    tr_coords, tr_fids = collect_probe_train_meta(probe_train_ds)
    va_coords, va_fids = collect_probe_train_meta(probe_val_ds)

    shared_fids = sorted(set(tr_fids.tolist()) & set(va_fids.tolist()) - {0})
    log(f"  train ∩ val fine_ids: {len(shared_fids)} (excl. 0)")
    keep_tr = np.isin(tr_fids, shared_fids)
    centroids = compute_region_centroids(
        tr_coords[keep_tr], tr_fids[keep_tr], shared_fids,
    )
    log(f"  computed {len(centroids)} centroids for normaliser bbox seed")

    normalizer = CentroidNormalizer(centroids)
    # Widen bbox to per-channel range (folded LR distance for d-axis).
    combined = np.concatenate([tr_coords, va_coords], axis=0)
    ap_lo, ap_hi = float(combined[:, 0].min()), float(combined[:, 0].max())
    dv_lo, dv_hi = float(combined[:, 1].min()), float(combined[:, 1].max())
    d_all = np.abs(combined[:, 2] - normalizer.midline)
    d_lo, d_hi = float(d_all.min()), float(d_all.max())
    normalizer.ap_min = min(normalizer.ap_min, ap_lo)
    normalizer.ap_max = max(normalizer.ap_max, ap_hi)
    normalizer.dv_min = min(normalizer.dv_min, dv_lo)
    normalizer.dv_max = max(normalizer.dv_max, dv_hi)
    normalizer.d_min = min(normalizer.d_min, d_lo)
    normalizer.d_max = max(normalizer.d_max, d_hi)
    log(f"  per-channel-widened normaliser: "
        f"ap[{normalizer.ap_min:.0f},{normalizer.ap_max:.0f}] "
        f"dv[{normalizer.dv_min:.0f},{normalizer.dv_max:.0f}] "
        f"d[{normalizer.d_min:.0f},{normalizer.d_max:.0f}]")
    return normalizer, centroids


# ────────────────────────────────────────────────────────────────────────────
#                              Validation
# ────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(backbone, mse_head, gauss_head, val_loader, normalizer, device):
    """Compute val xyz MSE + NLL on probe_val.

    Returns (val_mse, val_nll) — both in normalised space (matches probe loss).
    """
    backbone.eval()
    mse_head.eval()
    gauss_head.eval()

    mse_losses, nll_losses = [], []
    nll_fn = GaussianNLL3D()
    for sig, _ch, coords_um in val_loader:
        sig = sig.float().to(device, non_blocking=True)
        coords_um_np = coords_um.numpy()
        target_norm = torch.from_numpy(normalizer.encode(coords_um_np)).to(device)
        x = preprocess_batch(sig, backbone.needs_resampling, backbone.needs_normalization)
        emb = backbone.encode(x)
        pred = mse_head(emb)
        mse_losses.append(F.mse_loss(pred, target_norm).item())
        mu, log_var = gauss_head(emb)
        nll_losses.append(nll_fn(mu, log_var, target_norm).item())
    return float(np.mean(mse_losses)), float(np.mean(nll_losses))


# ────────────────────────────────────────────────────────────────────────────
#                              Train one epoch
# ────────────────────────────────────────────────────────────────────────────

def step_supervised(backbone, mse_head, gauss_head, sig, coords_um,
                    normalizer, device, nll_fn, lambda_xyz):
    """One supervised step: MSE + NLL on probe_train batch."""
    sig = sig.float().to(device, non_blocking=True)
    coords_um_np = coords_um.numpy() if isinstance(coords_um, torch.Tensor) else coords_um
    target_norm = torch.from_numpy(normalizer.encode(coords_um_np)).to(device)
    x = preprocess_batch(sig, backbone.needs_resampling, backbone.needs_normalization)
    emb = backbone.encode(x)
    pred = mse_head(emb)
    mu, log_var = gauss_head(emb)
    mse_loss = F.mse_loss(pred, target_norm)
    nll_loss = nll_fn(mu, log_var, target_norm)
    xyz_loss = mse_loss + nll_loss
    return lambda_xyz * xyz_loss, mse_loss.item(), nll_loss.item()


def step_ssl_cd(backbone, sig, channel_numbers, channel_dist_loss_fn,
                dist_target_fraction, ssl_loss_weight, device):
    """One SSL+CD step on an unlabeled batch (or on a labeled batch ignoring xyz).

    Mirrors `train_ssl_channel_dist.train_one_epoch` per-batch logic.
    Returns (loss_tensor, ssl_val, ch_val, adaptive_lambda).
    """
    sig = sig.float().to(device, non_blocking=True)
    channel_numbers = channel_numbers.float().to(device, non_blocking=True)
    x = preprocess_batch(sig, backbone.needs_resampling, backbone.needs_normalization)
    result = backbone.ssl_forward_detailed(x)
    ssl_loss = result["ssl_loss"]
    chunk_embeds = result.get("chunk_embeds")

    if ssl_loss is None or not torch.isfinite(ssl_loss):
        return None, 0.0, 0.0, 0.0

    ssl_val = ssl_loss.item()
    ch_val = 0.0
    adaptive_lambda = 0.0
    loss = ssl_loss_weight * ssl_loss
    if chunk_embeds is not None and dist_target_fraction > 0:
        ch_loss = channel_dist_loss_fn(chunk_embeds, channel_numbers)
        ch_val = ch_loss.item()
        if ch_val > 1e-8:
            adaptive_lambda = dist_target_fraction * ssl_val / ch_val
            loss = loss + adaptive_lambda * ch_loss
    return loss, ssl_val, ch_val, adaptive_lambda


# ────────────────────────────────────────────────────────────────────────────
#                                  main
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["supervised", "joint"])
    parser.add_argument("--init_ckpt", required=True, help="SSL ckpt to init from")
    parser.add_argument("--config", required=True, help="YAML for backbone build")
    parser.add_argument("--probe_data_path", required=True,
                        help="eval_v2_100k root (has probe_train/probe_val)")
    parser.add_argument("--ssl_data_path", default=None,
                        help="compact_atlas_ibl_v2_{25k,75k} root (joint mode only)")
    parser.add_argument("--results_dir", required=True)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--early_stop_patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--target_mode", default="per_channel_xyz",
                        choices=["per_channel_xyz"],
                        help="Only per-channel xyz supported here. The headline "
                        "_perchannel evaluation matches.")

    parser.add_argument("--lambda_xyz", type=float, default=1.0,
                        help="Weight on (MSE+NLL) xyz loss in joint mode. "
                        "Ignored in supervised mode (which is xyz-only).")

    parser.add_argument("--ssl_loss_weight", type=float, default=1.0,
                        help="Weight on SSL contrastive loss (joint mode).")
    parser.add_argument("--channel_dist_sigma", type=float, default=500.0)
    parser.add_argument("--channel_dist_temperature", type=float, default=0.2)
    parser.add_argument("--dist_target_fraction", type=float, default=0.1,
                        help="CD loss = this fraction of SSL loss, adaptive scaling.")
    parser.add_argument("--samples_per_probe", type=int, default=16,
                        help="SameProbeBatchSampler param (joint SSL-train loader).")
    parser.add_argument("--num_probes", type=int, default=4,
                        help="SameProbeBatchSampler param (joint SSL-train loader).")
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    args = parser.parse_args()

    if args.mode == "joint" and not args.ssl_data_path:
        raise SystemExit("joint mode requires --ssl_data_path")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    log(f"Mode: {args.mode}")

    # ── Backbone init from SSL ckpt ─────────────────────────────────────────
    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.mode == "joint":
        # CD loss path inside backbone needs `channel_distance=True` if we
        # ever use ssl_forward_detailed with the internal CD path. We use
        # the external ChannelDistanceContrastiveLoss instead, so this is
        # NOT needed — but `ssl_forward_detailed` still needs to give us
        # `chunk_embeds` so that the *external* CD loss can fire. It does
        # so when channel_distance=True triggers `needs_embeds`. Mirror
        # train_ssl_channel_dist.py's behaviour.
        config["channel_distance"] = True

    log(f"Backbone: {config['backbone']}")
    backbone = get_backbone(config["backbone"], config).to(device)
    log(f"Loading init ckpt: {args.init_ckpt}")
    init_ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    backbone.load_state_dict(init_ckpt["backbone_state_dict"])
    log(f"  init epoch={init_ckpt.get('epoch', '?')} "
        f"val_loss={init_ckpt.get('val_loss', '?')}")
    # If init_ckpt has heads / optimizer / epoch counter, this is a continuation
    # of a prior fine-tune (e.g. extending 20 → 40 ep). Otherwise it's a cold
    # start from an SSL ckpt (no heads, no epoch).
    is_resume = "mse_head_state_dict" in init_ckpt
    if is_resume:
        log(f"  RESUME detected — will load heads + optimizer + epoch counter")
    # NOTE: keep init_ckpt alive — heads + optimizer state are loaded below
    # once those modules exist.

    # ── xyz heads ──────────────────────────────────────────────────────────
    hidden_dim = backbone.hidden_dim if hasattr(backbone, "hidden_dim") else 768
    mse_head = nn.Linear(hidden_dim, 3).to(device)
    gauss_head = GaussianLinearProbe(input_dim=hidden_dim).to(device)
    log(f"Heads: Linear({hidden_dim}→3) MSE + GaussianLinearProbe({hidden_dim}→6)")
    if is_resume:
        mse_head.load_state_dict(init_ckpt["mse_head_state_dict"])
        gauss_head.load_state_dict(init_ckpt["gauss_head_state_dict"])
        log(f"  resumed mse_head + gauss_head from init_ckpt")

    # ── Datasets ───────────────────────────────────────────────────────────
    from blind_localization.data.lazyloader_dataset import CompactDataset
    compact_kwargs = dict(
        include_labels=True, dataset="IBL", verbose=False, atlas_depth=9,
        already_resampled=False, gpu_resample=True,
        input_sr=1250, model_sr=16000 if backbone.needs_resampling else 1250,
    )

    log(f"Loading probe_train + probe_val from {args.probe_data_path}")
    probe_train_base = CompactDataset(
        compact_dir=os.path.join(args.probe_data_path, "probe_train"),
        **compact_kwargs,
    )
    probe_val_base = CompactDataset(
        compact_dir=os.path.join(args.probe_data_path, "probe_val"),
        **compact_kwargs,
    )
    log(f"  probe_train {len(probe_train_base)}, probe_val {len(probe_val_base)}")

    normalizer, centroids = fit_normaliser_per_channel(probe_train_base, probe_val_base)

    probe_train_ds = LabeledProbeTrainDataset(probe_train_base)
    probe_val_ds = LabeledProbeTrainDataset(probe_val_base)

    probe_train_loader = DataLoader(
        probe_train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    probe_val_loader = DataLoader(
        probe_val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Joint mode: SSL-train loader (no labels) via SameProbeBatchSampler.
    ssl_train_loader = None
    channel_dist_loss_fn = None
    if args.mode == "joint":
        log(f"Loading SSL-train from {args.ssl_data_path}")
        ssl_train_base = CompactDataset(
            compact_dir=os.path.join(args.ssl_data_path, "train"),
            **compact_kwargs,
        )
        ssl_train_ds = ChannelAwareDataset(ssl_train_base)
        log(f"  ssl_train {len(ssl_train_base)} samples")

        sampler = SameProbeBatchSampler(
            ssl_train_base,
            samples_per_probe=args.samples_per_probe,
            num_probes=args.num_probes,
            seed=args.seed,
        )
        ssl_train_loader = DataLoader(
            ssl_train_ds, batch_sampler=sampler,
            num_workers=args.num_workers, pin_memory=True,
        )
        channel_dist_loss_fn = ChannelDistanceContrastiveLoss(
            sigma=args.channel_dist_sigma,
            temperature=args.channel_dist_temperature,
            samples_per_probe=args.samples_per_probe,
        )
        log(f"  SSL-train batches/epoch: {len(sampler)}, "
            f"probe-train batches/epoch: {len(probe_train_loader)}")

    # ── Optimizer ──────────────────────────────────────────────────────────
    params = (
        list(backbone.parameters())
        + list(mse_head.parameters())
        + list(gauss_head.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    nll_fn = GaussianNLL3D()

    log(f"Optimizer: AdamW lr={args.lr:.2e} wd={args.weight_decay}")
    log(f"Trainable params: {sum(p.numel() for p in params if p.requires_grad):,}")

    # Resume optimizer + epoch counter + best-val tracking, if available.
    start_epoch = 0
    resume_best_val_mse = float("inf")
    resume_no_improve = 0
    if is_resume:
        if "optimizer_state_dict" in init_ckpt:
            optimizer.load_state_dict(init_ckpt["optimizer_state_dict"])
            log(f"  resumed optimizer state")
        else:
            log(f"  init_ckpt has heads but no optimizer_state_dict — "
                f"optimizer starts fresh (Adam momentum reset)")
        start_epoch = int(init_ckpt.get("epoch", -1)) + 1
        # Prefer best_val_mse (new ckpts); fall back to val_mse (legacy ckpts
        # which only stored the latest epoch's val). This is conservative —
        # the legacy fallback may sit slightly above the true best, but that
        # only delays early-stopping by at most one cycle.
        resume_best_val_mse = float(init_ckpt.get(
            "best_val_mse", init_ckpt.get("val_mse", float("inf"))))
        resume_no_improve = int(init_ckpt.get("no_improve", 0))
        log(f"  start_epoch={start_epoch}  best_val_mse={resume_best_val_mse:.4f}  "
            f"no_improve={resume_no_improve}")
    del init_ckpt

    # ── Output dirs + W&B ──────────────────────────────────────────────────
    os.makedirs(args.results_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.results_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    wandb = None
    try:
        import wandb as _wandb
        if os.environ.get("WANDB_RUN_NAME"):
            _wandb.init(
                project=os.environ.get("WANDB_PROJECT", os.path.expandvars("${WANDB_PROJECT}")),
                entity=os.environ.get("WANDB_ENTITY"),
                name=os.environ.get("WANDB_RUN_NAME"),
                config={**config,
                        "mode": args.mode,
                        "init_ckpt": args.init_ckpt,
                        "lambda_xyz": args.lambda_xyz,
                        "channel_dist_sigma": args.channel_dist_sigma,
                        "dist_target_fraction": args.dist_target_fraction,
                        "lr": args.lr},
            )
            wandb = _wandb
    except Exception:
        pass

    # ── Training loop ──────────────────────────────────────────────────────
    best_val_mse = resume_best_val_mse
    no_improve = resume_no_improve

    if start_epoch >= args.epochs:
        log(f"start_epoch ({start_epoch}) >= --epochs ({args.epochs}); "
            f"nothing to do. Bump --epochs to extend training.")
        return

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        backbone.train()
        mse_head.train()
        gauss_head.train()

        ep_mse, ep_nll, ep_ssl, ep_cd, n_xyz, n_ssl = 0.0, 0.0, 0.0, 0.0, 0, 0

        if args.mode == "supervised":
            # Pure xyz training, no SSL/CD.
            for sig, _ch, coords_um in probe_train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss, mse_v, nll_v = step_supervised(
                    backbone, mse_head, gauss_head, sig, coords_um,
                    normalizer, device, nll_fn, args.lambda_xyz,
                )
                loss.backward()
                if args.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, args.grad_clip_norm)
                optimizer.step()
                ep_mse += mse_v
                ep_nll += nll_v
                n_xyz += 1
        else:
            # Joint mode: round-robin SSL-train and probe-train batches.
            ssl_iter = iter(ssl_train_loader)
            xyz_iter = iter(probe_train_loader)
            n_ssl_batches = len(ssl_train_loader)
            n_xyz_batches = len(probe_train_loader)
            total_steps = n_ssl_batches + n_xyz_batches

            for step in range(total_steps):
                # Round-robin: even step → SSL-train, odd step → probe-train.
                # Whichever runs out first loops back; the other runs to its end.
                use_ssl = (step % 2 == 0 and n_ssl_batches > 0) or n_xyz_batches == 0

                optimizer.zero_grad(set_to_none=True)
                if use_ssl:
                    try:
                        batch = next(ssl_iter)
                    except StopIteration:
                        ssl_iter = iter(ssl_train_loader)
                        batch = next(ssl_iter)
                    # ChannelAwareDataset returns (sig, label, coords, ch_num)
                    # — the channel number is always the LAST element.
                    sig = batch[0]
                    channel_numbers = batch[-1]
                    loss, ssl_v, ch_v, _ = step_ssl_cd(
                        backbone, sig, channel_numbers,
                        channel_dist_loss_fn, args.dist_target_fraction,
                        args.ssl_loss_weight, device,
                    )
                    if loss is None:
                        continue
                    loss.backward()
                    if args.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(params, args.grad_clip_norm)
                    optimizer.step()
                    if hasattr(backbone, "step_gumbel_temperature"):
                        backbone.step_gumbel_temperature()
                    ep_ssl += ssl_v
                    ep_cd += ch_v
                    n_ssl += 1
                else:
                    try:
                        batch = next(xyz_iter)
                    except StopIteration:
                        xyz_iter = iter(probe_train_loader)
                        batch = next(xyz_iter)
                    sig, ch, coords_um = batch
                    # SSL+CD on the labeled batch (probe_train has channel_numbers).
                    loss_ssl_cd, ssl_v, ch_v, _ = step_ssl_cd(
                        backbone, sig, ch.float(),
                        channel_dist_loss_fn, args.dist_target_fraction,
                        args.ssl_loss_weight, device,
                    )
                    # xyz losses (always, on the same forward through encoder
                    # — but cheaper to just do a separate forward; the SSL
                    # call already mutated things via masking. Do xyz forward
                    # through `encode()` instead, which is mask-free).
                    loss_xyz, mse_v, nll_v = step_supervised(
                        backbone, mse_head, gauss_head, sig, coords_um,
                        normalizer, device, nll_fn, args.lambda_xyz,
                    )
                    if loss_ssl_cd is None:
                        loss = loss_xyz
                    else:
                        loss = loss_ssl_cd + loss_xyz
                    loss.backward()
                    if args.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(params, args.grad_clip_norm)
                    optimizer.step()
                    if hasattr(backbone, "step_gumbel_temperature"):
                        backbone.step_gumbel_temperature()
                    if loss_ssl_cd is not None:
                        ep_ssl += ssl_v
                        ep_cd += ch_v
                        n_ssl += 1
                    ep_mse += mse_v
                    ep_nll += nll_v
                    n_xyz += 1

        # ── Validation ─────────────────────────────────────────────────────
        val_mse, val_nll = validate(
            backbone, mse_head, gauss_head,
            probe_val_loader, normalizer, device,
        )
        elapsed = time.time() - t0

        if n_ssl == 0:
            log(f"Epoch {epoch+1}/{args.epochs}  "
                f"train xyz_mse={ep_mse/max(n_xyz,1):.4f} "
                f"nll={ep_nll/max(n_xyz,1):.4f}  "
                f"| val mse={val_mse:.4f} nll={val_nll:.4f} | {elapsed:.0f}s")
        else:
            log(f"Epoch {epoch+1}/{args.epochs}  "
                f"train ssl={ep_ssl/max(n_ssl,1):.1f} "
                f"cd={ep_cd/max(n_ssl,1):.4f} "
                f"xyz_mse={ep_mse/max(n_xyz,1):.4f} "
                f"nll={ep_nll/max(n_xyz,1):.4f}  "
                f"| val mse={val_mse:.4f} nll={val_nll:.4f} | {elapsed:.0f}s")

        if wandb and wandb.run:
            log_dict = {
                "epoch": epoch,
                "train_xyz_mse": ep_mse / max(n_xyz, 1),
                "train_xyz_nll": ep_nll / max(n_xyz, 1),
                "val_xyz_mse": val_mse,
                "val_xyz_nll": val_nll,
            }
            if n_ssl > 0:
                log_dict["train_ssl_loss"] = ep_ssl / max(n_ssl, 1)
                log_dict["train_cd_loss"] = ep_cd / max(n_ssl, 1)
            wandb.log(log_dict)

        # ── Update best-val tracking BEFORE saving so payload state is
        #    consistent (resume picks up the right counters).
        improved = val_mse < best_val_mse - 1e-6
        if improved:
            best_val_mse = val_mse
            no_improve = 0
        else:
            no_improve += 1

        save_payload = {
            "backbone_state_dict": backbone.state_dict(),
            "mse_head_state_dict": mse_head.state_dict(),
            "gauss_head_state_dict": gauss_head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "normalizer_stats": normalizer.stats(),
            "centroids": {int(k): v.tolist() for k, v in centroids.items()},
            "epoch": epoch,
            "val_mse": val_mse,
            "val_nll": val_nll,
            "best_val_mse": best_val_mse,
            "no_improve": no_improve,
            "args": vars(args),
        }
        torch.save(save_payload, os.path.join(ckpt_dir, "finetune_latest.pt"))

        if improved:
            torch.save(save_payload, os.path.join(ckpt_dir, "finetune_best_valmse.pt"))
            log(f"  best val_mse={best_val_mse:.4f} — saved")
        elif (args.early_stop_patience > 0
                and no_improve >= args.early_stop_patience):
            log(f"Early stopping at epoch {epoch+1}: "
                f"no improvement for {args.early_stop_patience} epochs")
            break

    log(f"\nDone. Best val_mse={best_val_mse:.4f}")
    log(f"Results: {args.results_dir}")
    if wandb and wandb.run:
        wandb.finish()


if __name__ == "__main__":
    main()
