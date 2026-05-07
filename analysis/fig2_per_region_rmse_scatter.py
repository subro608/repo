"""Allen lp_eval — paired per-region scatter (anchor SSL × FT mode vs Allen baselines).

Mirrors plot_per_region_avg_w2v2_vs_all_panel_ibl_v2.py for the Allen test split.

For each anchor in {qv3, pdm, distc} × {fullft, cnnfr, fr} (9 anchors),
emit one 2×3 figure: anchor on x-axis, one of 6 Allen baselines on y-axis per
panel, dot per region colored by Allen CCF RGB, dot=region count, diagonal
parity line + median-shifted dotted line, all-sample mean star, top-N |Δ|
outliers labeled.

Aggregation default: per-region MEAN Euclidean error (matches IBL canonical
filename `panel_per_region_mean_w2v2_vs_all_*`).

Posthoc: gauss_wcons_line (weighted_consensus + line_projection) — Allen analog
of IBL's channel_consensus + depth_regression.

Inputs (all row-aligned to lp_eval `test` split, 473,976 samples):
    SSL ft_gauss : ray_results/Neurips_2026/<ssl_dir>/<ft_subdir>/gaussian_predictions.npz
    Baselines    : ray_results/Neurips_2026/baseline/preds_<key>.npz

Outputs (one per anchor, 9 total):
    ray_results/Neurips_2026/per_region_rmse_scatter/
        panel_per_region_mean_<ssl>_<ft>_vs_baselines_75k_allen[_labeled].png

Container: ${CONTAINER} (needs iblatlas for region.rgb + acronym).
"""
import argparse
import os
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
try:
    from adjustText import adjust_text
    _HAVE_ADJUSTTEXT = True
except ImportError:
    _HAVE_ADJUSTTEXT = False


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(os.path.dirname(SCRIPT_DIR)))
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(DATA_DIR, "results"))
RIVAL_DIR = os.environ.get("RIVAL_DIR", os.path.join(DATA_DIR, "rival"))
DSET_DIR = os.path.join(DATA_DIR, "atlas_data", "eval")
ATLAS_META_PATH = os.path.join(DSET_DIR, "metadata.pkl")
META_CACHE_FID = os.path.join(SCRIPT_DIR, ".cache_lp_eval_test_meta_fid.npz")
VOLUME_CACHE_FID = os.path.join(SCRIPT_DIR, ".cache_lp_eval_fid_volumes.npz")

NEURIPS_DIR = os.path.join(RESULTS_DIR, "Neurips_2026")
BASELINE_DIR = os.path.join(NEURIPS_DIR, "baseline")

SSL_VARIANTS = [
    {"key": "qv3",   "ssl_dir": "<run_id>",
     "label": "SSL-masked"},
    {"key": "pdm",   "ssl_dir": "w2v2_75k_probe_dist_v2_matched",
     "label": "within-probe channel dist-contrastive"},
    {"key": "distc", "ssl_dir": "w2v2_75k_distc_best",
     "label": "CCF distance-contrastive"},
]
FT_MODES = [
    {"key": "fullft", "subdir": "finetune_gaussian_fullft", "label": "Full FT"},
    {"key": "cnnfr",  "subdir": "finetune_gaussian",         "label": "CNN-frozen"},
    {"key": "fr",     "subdir": "finetune_gaussian_frozen",  "label": "Fully frozen"},
]
VSP_BASE = os.path.join(RIVAL_DIR, "ray_results", "atlas_experiments", "<run_id>")

BASELINES = [
    {"key": "histgbm_band",  "label": "HistGBM / band power",  "color": "#FB5607",
     "source": "classical"},
    {"key": "knn_band",      "label": "kNN-5 / band power",    "color": "#8338EC",
     "source": "classical"},
    {"key": "knn_pca_psd",   "label": "kNN-5 / PCA(50) PSD",   "color": "#FFBE0B",
     "source": "classical"},
    {"key": "pca_ridge_psd", "label": "PCA+Ridge / PSD",       "color": "#06A77D",
     "source": "classical"},
    {"key": "vit",           "label": "ViT",                   "color": "#1F78B4",
     "source": "rival",
     "npz": f"{VSP_BASE}/vit_rival_xyz_hp_allen/gaussian_predictions.npz"},
    {"key": "anynet",        "label": "AnyNet",                "color": "#33A02C",
     "source": "rival",
     "npz": f"{VSP_BASE}/anynet_rival_xyz_hp_allen/gaussian_predictions.npz"},
]


# ── Per-sample meta cache ─────────────────────────────────────────────────
def build_or_load_meta_cache(cache_path=META_CACHE_FID):
    if os.path.isfile(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        return z["fine_ids"], z["probes"], z["channels"], z["coords"]
    print(f"[*] building meta cache → {cache_path}", flush=True)
    fine_ids, probes, channels, coords = [], [], [], []
    for fold in range(1, 6):
        sd = os.path.join(DSET_DIR, f"test_fold{fold}")
        for f in sorted(os.listdir(sd)):
            if not f.startswith("samples_"):
                continue
            with open(os.path.join(sd, f), "rb") as fh:
                samples = pickle.load(fh)
            for s in samples:
                parts = str(s[1]).split("_")
                fine_ids.append(int(s[2]["fine_id"]))
                probes.append(parts[2])
                channels.append(parts[3])
                coords.append(np.asarray(s[3], dtype=np.float32))
    fine_ids = np.array(fine_ids, dtype=np.int64)
    probes = np.array(probes)
    channels = np.array(channels)
    coords = np.stack(coords).astype(np.float32)
    np.savez(cache_path, fine_ids=fine_ids, probes=probes,
             channels=channels, coords=coords)
    return fine_ids, probes, channels, coords


def verify_alignment(coords_cache, true_xyz, model_key, tol_um=1.0):
    if coords_cache.shape != true_xyz.shape:
        raise SystemExit(f"{model_key}: shape {coords_cache.shape} vs {true_xyz.shape}")
    diff = np.abs(coords_cache - true_xyz).max(axis=1)
    bad = int((diff > tol_um).sum())
    if bad > 0:
        raise SystemExit(
            f"{model_key}: meta/coord order mismatch — {bad}/{len(diff)} "
            f"samples differ by > {tol_um}µm. max={diff.max():.2f}µm")


# ── Allen CCF region volumes (descendant-aware, cached) ─────────────────
VOLUME_CACHE_VERSION = 2  # bump if encoding/traversal changes


def compute_or_load_volumes(ba, canonical_sids, cache_path=VOLUME_CACHE_FID):
    """Return per-fid volume in µm³ (sum of voxel counts for fid + descendants)."""
    if os.path.isfile(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        cached_sids = z["sids"]
        cached_ver = int(z["version"]) if "version" in z.files else 0
        if (cached_ver == VOLUME_CACHE_VERSION
                and np.array_equal(cached_sids,
                                   np.asarray(canonical_sids, dtype=np.int64))):
            return z["volumes_um3"].astype(np.float64)

    print(f"[*] computing region volumes from CCF annotation → {cache_path}",
          flush=True)
    label = np.asarray(ba.label)  # (Nx, Ny, Nz)
    voxel_um3 = (25.0) ** 3        # 25µm CCF → 15,625 µm³ / voxel

    ids_arr = np.asarray(ba.regions.id)
    sid_to_idx = {int(sid): i for i, sid in enumerate(ids_arr)}
    n_regions = len(ids_arr)

    # ba.label may store either dense indices into ba.regions OR raw Allen
    # structure IDs (depending on iblatlas version / NRRD source). Detect:
    # if max(label) is much larger than n_regions, it must be raw IDs.
    flat = label.ravel().astype(np.int64)
    flat = flat[flat > 0]  # 0 = outside-brain in raw-ID encoding; -1 = unset in idx encoding
    if flat.size == 0:
        raise SystemExit("ba.label appears empty after filtering — check atlas init")
    label_max = int(flat.max())
    if label_max < n_regions:
        # Dense-index encoding: bincount directly
        counts_per_idx = np.bincount(flat, minlength=n_regions)
        print(f"    ba.label encoding: dense indices (max={label_max} < "
              f"n_regions={n_regions})", flush=True)
    else:
        # Raw-ID encoding: remap each unique ID to index via sid_to_idx
        print(f"    ba.label encoding: raw structure IDs (max={label_max} >= "
              f"n_regions={n_regions}) — remapping", flush=True)
        unique_ids, counts_per_id = np.unique(flat, return_counts=True)
        counts_per_idx = np.zeros(n_regions, dtype=np.int64)
        for uid, c in zip(unique_ids, counts_per_id):
            ix = sid_to_idx.get(int(uid))
            if ix is not None:
                counts_per_idx[ix] += int(c)

    # Build descendant set per fid via parent-pointer traversal.
    # iblatlas stores parents as structure IDs (not indices) — convert.
    # Stop at root (parent == 0 / NaN / self-loop).
    parents_raw = np.asarray(ba.regions.parent)
    children = {i: [] for i in range(n_regions)}
    for ci, pid in enumerate(parents_raw):
        if pid is None:
            continue
        try:
            pid_f = float(pid)
        except (TypeError, ValueError):
            continue
        if np.isnan(pid_f) or pid_f <= 0:
            continue
        parent_ix = sid_to_idx.get(int(pid_f))
        if parent_ix is not None and parent_ix != ci:
            children[parent_ix].append(ci)

    def descendants_with_self(idx):
        out = [idx]
        stack = [idx]
        while stack:
            cur = stack.pop()
            for ch in children.get(cur, ()):
                out.append(ch)
                stack.append(ch)
        return out

    volumes = np.zeros(len(canonical_sids), dtype=np.float64)
    for j, sid in enumerate(canonical_sids):
        ix = sid_to_idx.get(int(sid))
        if ix is None:
            continue
        all_idx = descendants_with_self(ix)
        n_voxels = int(counts_per_idx[all_idx].sum())
        volumes[j] = n_voxels * voxel_um3

    np.savez(cache_path,
             sids=np.asarray(canonical_sids, dtype=np.int64),
             volumes_um3=volumes,
             version=np.int64(VOLUME_CACHE_VERSION))
    return volumes


# ── Posthoc: gauss_wcons_line ────────────────────────────────────────────
def _group_indices(probes, channels):
    g = {}
    for i, key in enumerate(zip(probes, channels)):
        g.setdefault(key, []).append(i)
    return g


def refine_weighted_consensus(pred, stds, probes, channels):
    refined = pred.copy()
    for idxs in _group_indices(probes, channels).values():
        idx = np.asarray(idxs)
        p = pred[idx]; s = stds[idx]
        w = 1.0 / (s ** 2 + 1e-6)
        w_norm = w / w.sum(axis=0, keepdims=True)
        refined[idx] = (p * w_norm).sum(axis=0)
    return refined


def refine_line_projection(pred, probes, channels):
    key_to_idx = _group_indices(probes, channels)
    probe_to = {}
    for (p, c), idxs in key_to_idx.items():
        cent = pred[idxs[0]]
        probe_to.setdefault(p, {})[c] = (cent, np.asarray(idxs))
    refined = pred.copy()
    for pid, chans in probe_to.items():
        cents = np.array([v[0] for v in chans.values()])
        if len(cents) < 3:
            for ch, (cent, idxs) in chans.items():
                refined[idxs] = cent
            continue
        pca = PCA(n_components=1)
        pca.fit(cents)
        center = cents.mean(axis=0)
        direction = pca.components_[0]
        for ch, (cent, idxs) in chans.items():
            t = float(np.dot(cent - center, direction))
            refined[idxs] = center + t * direction
    return refined


def apply_posthoc(pred, stds, probes, channels):
    g2 = refine_weighted_consensus(pred, stds, probes, channels)
    return refine_line_projection(g2, probes, channels)


# ── Per-region aggregation ────────────────────────────────────────────────
def aggregate_per_region(err, fine_ids, sids, agg):
    out = np.full(len(sids), np.nan)
    for i, sid in enumerate(sids):
        m = (fine_ids == sid)
        if not m.any():
            continue
        e = err[m]
        if agg == "mean":
            out[i] = float(e.mean())
        elif agg == "rmse":
            out[i] = float(np.sqrt(np.mean(e ** 2)))
        else:
            out[i] = float(np.median(e))
    return out


# ── Build err array for one model file ────────────────────────────────────
def model_err(npz_path, coords_cache, probes, channels, model_key):
    d = np.load(npz_path)
    pred = d["preds"].astype(np.float32)
    true = d["true"].astype(np.float32)
    stds = d["stds"].astype(np.float32)
    verify_alignment(coords_cache, true, model_key)
    pred_post = apply_posthoc(pred, stds, probes, channels)
    return np.linalg.norm(pred_post - true, axis=1).astype(np.float64)


MAJOR_REGION_ACRS = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL",
                     "TH", "HY", "MB", "P", "MY", "CB"]


def build_major_region_handles(ba):
    """Return matplotlib scatter handles for the major Allen brain divisions.

    Looks up each major-region acronym in the iblatlas region table and
    builds a coloured swatch handle. Skips acronyms that are not present.
    """
    acr_arr = np.asarray(ba.regions.acronym)
    rgb_arr = np.asarray(ba.regions.rgb)
    handles = []
    for acr in MAJOR_REGION_ACRS:
        ix = np.where(acr_arr == acr)[0]
        if len(ix) == 0:
            continue
        rgb = rgb_arr[ix[0]].astype(np.float32) / 255.0
        handles.append(
            plt.scatter([], [], s=70, c=[rgb], edgecolor="black",
                        linewidth=0.4, alpha=0.95, label=acr)
        )
    return handles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir",
                    default=os.path.join(NEURIPS_DIR, "per_region_rmse_scatter"))
    ap.add_argument("--scale_label", default="75k")
    ap.add_argument("--agg", choices=["mean", "rmse", "median"], default="mean")
    ap.add_argument("--label_top_n", type=int, default=5)
    ap.add_argument("--label_all", action="store_true")
    ap.add_argument("--anchors", default="all",
                    help="comma-separated 'ssl_ft' keys or 'all' for all 9")
    ap.add_argument("--volume-edge", action="store_true",
                    help="encode CCF region volume as scatter edge thickness "
                         "(size still encodes test sample count)")
    ap.add_argument("--size-by-density", action="store_true",
                    help="size dots by samples/volume_mm³ (sampling density). "
                         "Combines both signals into one channel; ignores "
                         "--volume-edge if also set.")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # ── Load metadata + per-sample cache ─────────────────────────────────
    print("[*] Loading lp_eval metadata + per-sample cache…", flush=True)
    meta = pickle.load(open(ATLAS_META_PATH, "rb"))
    fid_to_acr = {int(k): str(v) for k, v in meta["fine_id_to_acr"].items()}
    canonical_sids = sorted(fid_to_acr.keys())
    sid_arr = np.array(canonical_sids, dtype=np.int64)

    fine_ids, probes, channels, coords_cache = build_or_load_meta_cache()
    print(f"    cache rows: {len(fine_ids):,}", flush=True)

    # ── iblatlas for region RGB + acronym ────────────────────────────────
    print("[*] Loading iblatlas AllenAtlas…", flush=True)
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(res_um=25)
    ids_arr = np.asarray(ba.regions.id)
    rgb_arr = np.asarray(ba.regions.rgb)
    acr_arr = np.asarray(ba.regions.acronym)
    sid_to_rgb = {}; sid_to_acr = {}
    for sid in canonical_sids:
        ix = np.where(ids_arr == sid)[0]
        sid_to_rgb[sid] = (rgb_arr[ix[0]].astype(np.uint8) if len(ix)
                           else np.array([200, 200, 200], dtype=np.uint8))
        sid_to_acr[sid] = (fid_to_acr.get(sid)
                           or (str(acr_arr[ix[0]]) if len(ix) else f"sid{sid}"))
    rgb_per_region = np.stack(
        [sid_to_rgb[s].astype(np.float32) / 255.0 for s in canonical_sids])
    acr_per_region = [sid_to_acr[s] for s in canonical_sids]

    keep = np.isin(fine_ids, sid_arr)  # all rows kept (lp_eval canonical = all 116 fids)
    fid_keep = fine_ids[keep]
    counts = np.zeros(len(canonical_sids), dtype=np.int64)
    for i, s in enumerate(canonical_sids):
        counts[i] = int((fid_keep == s).sum())

    # ── Compute err arrays for all baseline + rival models once ─────────
    print("[*] Computing rival err arrays…", flush=True)
    base_err = {}
    base_agg = {}
    for b in BASELINES:
        t0 = time.time()
        if b["source"] == "rival":
            npz = b["npz"]
        else:
            npz = os.path.join(BASELINE_DIR, f"preds_{b['key']}.npz")
        e = model_err(npz, coords_cache, probes, channels, b["key"])
        base_err[b["key"]] = e[keep]
        base_agg[b["key"]] = aggregate_per_region(e[keep], fid_keep,
                                                   canonical_sids, args.agg)
        print(f"    {b['key']}: per-sample mean={e.mean():.0f}µm  "
              f"({time.time()-t0:.1f}s)", flush=True)

    # ── Resolve anchor list ──────────────────────────────────────────────
    if args.anchors == "all":
        anchor_pairs = [(s["key"], f["key"]) for s in SSL_VARIANTS for f in FT_MODES]
    else:
        anchor_pairs = []
        for tok in args.anchors.split(","):
            tok = tok.strip()
            ssl, ft = tok.split("_", 1) if "_" in tok else (None, None)
            if ssl is None or ssl not in {s["key"] for s in SSL_VARIANTS} \
                    or ft not in {f["key"] for f in FT_MODES}:
                raise SystemExit(f"bad anchor token: {tok!r} "
                                 f"(expected ssl_ft like qv3_fullft)")
            anchor_pairs.append((ssl, ft))

    # Dot size ∝ √(samples per region). Allen lp_eval is imbalanced
    # (counts span ~50× across 116 fids), so size encoding is meaningful.
    SIZE_MIN, SIZE_MAX = 8.0, 80.0
    sqrt_counts = np.sqrt(counts.astype(np.float64))
    sqrt_max = float(sqrt_counts.max()) if sqrt_counts.max() > 0 else 1.0
    sizes = SIZE_MIN + (SIZE_MAX - SIZE_MIN) * (sqrt_counts / sqrt_max)
    # Reference counts for the size legend (rounded to nice numbers near
    # the 25th/50th/95th percentile of non-zero counts).
    nz = counts[counts > 0]
    legend_counts = sorted({int(round(np.percentile(nz, p) / 100) * 100)
                            for p in (25, 50, 95)})
    legend_counts = [c for c in legend_counts if c > 0]

    # ── Optional: size dots by sampling density (samples / mm³) ──────────
    size_legend_title = "region size (samples)"
    size_legend_fmt = lambda c: f"{c:,} samples"
    legend_density_vals = []
    if args.size_by_density:
        volumes_um3 = compute_or_load_volumes(ba, canonical_sids)
        volumes_mm3 = np.maximum(volumes_um3, 1.0) / 1.0e9
        density = counts.astype(np.float64) / volumes_mm3
        density[counts == 0] = 0.0
        # Use √(density) for size mapping (compresses dynamic range).
        sqrt_d = np.sqrt(density)
        sqrt_d_max = float(sqrt_d.max()) if sqrt_d.max() > 0 else 1.0
        sizes = SIZE_MIN + (SIZE_MAX - SIZE_MIN) * (sqrt_d / sqrt_d_max)
        nz_d = density[density > 0]
        if len(nz_d) > 0:
            legend_density_vals = sorted({
                float(np.percentile(nz_d, p)) for p in (25, 50, 95)
            })
            legend_density_vals = [v for v in legend_density_vals if v > 0]
        size_legend_title = "sampling density"
        size_legend_fmt = lambda v: f"{v:.1f} samp/mm³"
        legend_counts = legend_density_vals  # reuse legend builder
        sqrt_counts = sqrt_d  # so legend ref-size math below stays correct
        sqrt_max = sqrt_d_max
        print(f"[*] sampling density (samp/mm³): "
              f"min={nz_d.min():.2f}  median={np.median(nz_d):.2f}  "
              f"max={nz_d.max():.2f}", flush=True)

    # ── Optional: edge thickness ∝ √(region volume) ──────────────────────
    EDGE_MIN, EDGE_MAX = 0.30, 2.20  # pt
    edge_widths = np.full(len(canonical_sids), 0.30, dtype=np.float64)
    legend_volumes_mm3 = []
    if args.volume_edge:
        volumes_um3 = compute_or_load_volumes(ba, canonical_sids)
        sqrt_vol = np.sqrt(np.maximum(volumes_um3, 1.0))
        sqrt_vol_max = float(sqrt_vol.max()) if sqrt_vol.max() > 0 else 1.0
        edge_widths = EDGE_MIN + (EDGE_MAX - EDGE_MIN) * (sqrt_vol / sqrt_vol_max)
        nz_v = volumes_um3[volumes_um3 > 0]
        if len(nz_v) > 0:
            volumes_mm3 = nz_v / 1.0e9
            ref_vols_mm3 = sorted({
                float(np.percentile(volumes_mm3, p)) for p in (25, 50, 95)
            })
            legend_volumes_mm3 = [v for v in ref_vols_mm3 if v > 0]
        print(f"[*] volume range µm³: "
              f"{volumes_um3[volumes_um3>0].min():.2e} – "
              f"{volumes_um3.max():.2e}", flush=True)

    # ── For each anchor, build 2×3 figure ───────────────────────────────
    for (ssl_key, ft_key) in anchor_pairs:
        ssl = next(s for s in SSL_VARIANTS if s["key"] == ssl_key)
        ft  = next(f for f in FT_MODES     if f["key"] == ft_key)
        npz = os.path.join(NEURIPS_DIR, ssl["ssl_dir"], ft["subdir"],
                           "gaussian_predictions.npz")
        if not os.path.isfile(npz):
            print(f"[!] missing {npz} — skipping", flush=True)
            continue

        print(f"[*] anchor {ssl_key}/{ft_key}", flush=True)
        anchor_err = model_err(npz, coords_cache, probes, channels,
                               f"{ssl_key}_{ft_key}")[keep]
        anchor_agg = aggregate_per_region(anchor_err, fid_keep,
                                           canonical_sids, args.agg)

        # Shared axis limits — 99th percentile across anchor + 6 baselines
        pooled = np.concatenate(
            [a[np.isfinite(a)] for a in [anchor_agg] + list(base_agg.values())])
        err_max = float(np.percentile(pooled, 99)) * 1.05

        fig, axes = plt.subplots(2, 3, figsize=(21, 14))
        axes_f = axes.flatten()
        valid_global = (counts > 0) & np.isfinite(anchor_agg)

        for ax, b in zip(axes_f[:len(BASELINES)], BASELINES):
            o_agg = base_agg[b["key"]]
            o_err = base_err[b["key"]]
            valid = valid_global & np.isfinite(o_agg)
            n_valid = int(valid.sum())
            if n_valid == 0:
                ax.text(0.5, 0.5, "no valid regions", ha="center", va="center",
                        transform=ax.transAxes); continue
            delta = o_agg - anchor_agg
            med_d = float(np.nanmedian(delta[valid]))

            ax.plot([0, err_max], [0, err_max], color="black",
                    linestyle="--", linewidth=1.0, alpha=0.7, zorder=4)
            ax.plot([0, err_max], [0 + med_d, err_max + med_d],
                    color="black", linestyle=":", linewidth=1.0, alpha=0.8,
                    zorder=4)

            ax.scatter(anchor_agg[valid], o_agg[valid],
                       s=sizes[valid],
                       c=rgb_per_region[valid],
                       edgecolor="black",
                       linewidths=edge_widths[valid] if args.volume_edge
                                  else 0.3,
                       alpha=0.92, zorder=5)

            ax.text(0.025, 0.975,
                    f"median Δ = {med_d:+.0f} µm",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=9.0,
                    bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.6",
                              pad=0.3))

            ax.set_xlim(0, err_max)
            ax.set_ylim(0, err_max)
            ax.set_aspect("equal", adjustable="box")
            anchor_label = f"{ssl['label']} · {ft['label']}"
            ax.set_xlabel(f"{anchor_label} — per-region {args.agg} (µm)",
                          fontsize=9)
            ax.set_ylabel(f"{b['label']} — per-region {args.agg} (µm)",
                          fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.25)
            ax.set_title(f"{anchor_label}  vs  {b['label']}",
                         fontsize=10, color=b["color"], fontweight="bold")

        # ── Per-panel legends: density (lower-left) + major regions
        # (lower-right). Both legends repeat on every panel. ─────────────
        major_handles = build_major_region_handles(ba)
        for ax in axes_f[:len(BASELINES)]:
            # Density / sample-count size legend in the lower-left
            if legend_counts:
                ref_sizes = [
                    SIZE_MIN + (SIZE_MAX - SIZE_MIN)
                    * (np.sqrt(c) / sqrt_max)
                    for c in legend_counts
                ]
                size_handles = [
                    plt.scatter([], [], s=s, color="0.4",
                                edgecolor="black", linewidth=0.3,
                                alpha=0.85, label=size_legend_fmt(c))
                    for s, c in zip(ref_sizes, legend_counts)
                ]
                size_leg = ax.legend(handles=size_handles,
                                      loc="lower left", fontsize=6.5,
                                      framealpha=0.85,
                                      title=size_legend_title,
                                      title_fontsize=6.5,
                                      labelspacing=0.85, borderpad=0.45)
                ax.add_artist(size_leg)
            # Major-regions legend in the lower-right
            if major_handles:
                fresh = [
                    plt.scatter([], [], s=55, c=[h.get_facecolor()[0]],
                                edgecolor="black", linewidth=0.4,
                                alpha=0.95, label=h.get_label())
                    for h in major_handles
                ]
                ax.legend(handles=fresh, loc="lower right",
                          fontsize=6.0, framealpha=0.92,
                          title="major brain regions",
                          title_fontsize=6.5, ncol=2,
                          columnspacing=0.5, handletextpad=0.3,
                          labelspacing=0.30, borderpad=0.4)

        # ── Hide any extra axes (when len(BASELINES) < grid cells) ──────
        for ax_extra in axes_f[len(BASELINES):]:
            ax_extra.axis("off")

        anchor_label = f"{ssl['label']} · {ft['label']}"
        fig.suptitle(
            f"Allen lp_eval — per-region {args.agg} 3D error  "
            f"(anchor: w2v2 {args.scale_label} · {anchor_label})",
            fontsize=13, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        extra_lab = "_labeled" if args.label_all else ""
        extra_vol = "_volEdge" if args.volume_edge else ""
        extra_dens = "_density" if args.size_by_density else ""
        out = os.path.join(
            args.out_dir,
            f"panel_per_region_{args.agg}_{ssl_key}_{ft_key}_vs_baselines_"
            f"{args.scale_label}_allen{extra_lab}{extra_vol}{extra_dens}.png")
        fig.savefig(out, dpi=240, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close(fig)
        print(f"[+] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
