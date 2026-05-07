"""IBL eval_v2_100k — per-region RMSE histogram, one curve per model.

Reads per_region_rmse_scatter_75k_ibl_v2.json and overlays a step
histogram of per-region 3D RMSE for each of the 6 models. Each curve
shows how many of the 309 strict canonical regions fall into each
RMSE bin for that model.
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

DEFAULT_JSON = (os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                "per_region_rmse_scatter/per_region_rmse_scatter_75k_ibl_v2.json"))
DEFAULT_OUT_DIR = (os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                   "per_region_rmse_scatter"))

MODEL_COLORS = {
    "ssl_cd_s500_75k": "#882255",
    "vit":             "#1F78B4",
    "anynet":          "#33A02C",
    "histgbm_band":    "#FB5607",
    "knn_band":        "#8338EC",
    "knn_pca_psd":     "#FFBE0B",
}
PLOT_ORDER = ["vit", "anynet", "histgbm_band", "knn_band", "knn_pca_psd",
              "ssl_cd_s500_75k"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--rmse_max", type=float, default=None,
                    help="clip RMSE axis (µm); default = global 99th pct")
    args = ap.parse_args()

    with open(args.json) as f:
        payload = json.load(f)
    per_model = payload["per_model"]

    # Common bin edges across all models for a fair overlay
    all_rmse = []
    for key in PLOT_ORDER:
        r = np.asarray(per_model[key]["per_sid_rmse_um_in_order"], dtype=np.float64)
        all_rmse.append(r[np.isfinite(r)])
    pooled = np.concatenate(all_rmse)
    rmse_max = (args.rmse_max if args.rmse_max is not None
                else float(np.percentile(pooled, 99)))
    edges = np.linspace(0, rmse_max, args.bins + 1)

    # Pre-compute per-model arrays + per-model KDE on a shared grid.
    # Y-axis is "# regions per µm" (density × N), so areas are comparable
    # and the y unit is interpretable.
    grid = np.linspace(0, rmse_max, 400)
    per_model_rmse = {}
    per_model_density = {}
    y_max = 0.0
    for key in PLOT_ORDER:
        r = np.asarray(per_model[key]["per_sid_rmse_um_in_order"], dtype=np.float64)
        r = r[np.isfinite(r)]
        per_model_rmse[key] = r
        kde = gaussian_kde(r, bw_method=0.30)  # mild smoothing
        # density is in 1/µm; multiply by N to get "# regions per µm"
        density = kde(grid) * len(r)
        per_model_density[key] = density
        y_max = max(y_max, float(density.max()))
    y_max *= 1.10

    pooled_median = float(np.median(pooled))
    n_strict = len(pooled) // len(PLOT_ORDER)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5),
                              sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, key in zip(axes, PLOT_ORDER):
        rmse = per_model_rmse[key]
        med = float(np.median(rmse))
        density = per_model_density[key]
        ax.fill_between(grid, density,
                        color=MODEL_COLORS[key], alpha=0.40, zorder=3)
        ax.plot(grid, density,
                color=MODEL_COLORS[key], linewidth=2.0, zorder=4)
        # Reference: pooled median (vertical line, same in every panel)
        ax.axvline(pooled_median, color="grey", linestyle=":", linewidth=1.0,
                   alpha=0.7, zorder=2,
                   label=f"pooled median {pooled_median:.0f}")
        # Per-model median
        ax.axvline(med, color="black", linestyle="--", linewidth=1.2,
                   zorder=5, label=f"this model median {med:.0f}")
        ax.set_title(
            f'{per_model[key]["label"]}\n'
            f'overall RMSE = {per_model[key]["overall_rmse_um"]:.0f} µm',
            fontsize=10)
        ax.set_xlim(0, rmse_max)
        ax.set_ylim(0, y_max)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # Shared axis labels
    for ax in axes[3:]:
        ax.set_xlabel("per-region 3D RMSE (µm)", fontsize=10)
    for ax in (axes[0], axes[3]):
        ax.set_ylabel(f"# regions per µm (KDE × N={n_strict})", fontsize=10)

    fig.suptitle(
        "IBL eval_v2_100k — per-region 3D RMSE distribution by model "
        "(channel-avg + depth-line posthoc)",
        fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out_png = os.path.join(args.out_dir,
                           f"rmse_hist_75k_ibl_{args.out_suffix}.png")
    fig.savefig(out_png, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out_png}")


if __name__ == "__main__":
    main()
