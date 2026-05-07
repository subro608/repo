"""IBL eval_v2_100k — per-region RMSE KDE overlay (single panel, all 6 models).

Reuses the per-region RMSE values from per_region_rmse_scatter_75k_ibl_v2.json
and overlays a Gaussian KDE for each of the 6 models on one axis with
translucent fills, so the cross-model shifts are visible at a glance.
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
              "ssl_cd_s500_75k"]  # SSL last → drawn on top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--bw", type=float, default=0.30)
    ap.add_argument("--rmse_max", type=float, default=None,
                    help="x-axis cap (µm); default = global 99th pct")
    args = ap.parse_args()

    with open(args.json) as f:
        payload = json.load(f)
    per_model = payload["per_model"]

    pooled = []
    per_model_rmse = {}
    for key in PLOT_ORDER:
        r = np.asarray(per_model[key]["per_sid_rmse_um_in_order"], dtype=np.float64)
        r = r[np.isfinite(r)]
        per_model_rmse[key] = r
        pooled.append(r)
    pooled = np.concatenate(pooled)
    rmse_max = (args.rmse_max if args.rmse_max is not None
                else float(np.percentile(pooled, 99)))

    grid = np.linspace(0, rmse_max, 600)
    n_strict = len(per_model_rmse[PLOT_ORDER[0]])

    fig, ax = plt.subplots(1, 1, figsize=(11, 6.5))

    y_max = 0.0
    for key in PLOT_ORDER:
        rmse = per_model_rmse[key]
        kde = gaussian_kde(rmse, bw_method=args.bw)
        density = kde(grid)  # probability density (∫ = 1)
        med = float(np.median(rmse))
        is_ssl = (key == "ssl_cd_s500_75k")
        ax.fill_between(grid, density,
                        color=MODEL_COLORS[key],
                        alpha=0.18 if not is_ssl else 0.28,
                        zorder=2 if not is_ssl else 4)
        ax.plot(grid, density,
                color=MODEL_COLORS[key],
                linewidth=2.6 if is_ssl else 1.8,
                alpha=0.95 if is_ssl else 0.85,
                zorder=3 if not is_ssl else 5,
                label=(f'{per_model[key]["label"].replace(" (rival)", "")}  '
                       f'(median={med:.0f}, '
                       f'overall={per_model[key]["overall_rmse_um"]:.0f} µm)'))
        # tiny tick at this model's median, at the curve height
        h_at_med = float(kde(np.array([med]))[0])
        ax.plot([med, med], [0, h_at_med],
                color=MODEL_COLORS[key], linestyle="--", linewidth=1.0,
                alpha=0.55, zorder=3)
        y_max = max(y_max, float(density.max()))

    ax.set_xlim(0, rmse_max)
    ax.set_ylim(0, y_max * 1.10)
    ax.set_xlabel("per-region 3D RMSE (µm) — channel-avg + depth-line posthoc",
                  fontsize=11)
    ax.set_ylabel("probability density (1/µm)", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax.set_title(
        "IBL eval_v2_100k — per-region 3D RMSE distributions overlaid (KDE)",
        fontsize=11)

    fig.tight_layout()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out_png = os.path.join(args.out_dir,
                           f"rmse_kde_overlay_75k_ibl_{args.out_suffix}.png")
    fig.savefig(out_png, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out_png}")


if __name__ == "__main__":
    main()
