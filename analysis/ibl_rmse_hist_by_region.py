"""IBL eval_v2_100k — per-region RMSE, regions on Y axis (per-model panels).

Reads per_region_rmse_scatter_75k_ibl_v2.json and replaces the
count-vs-RMSE histogram with a 2×3 grid where each panel is a horizontal
bar chart for one model:

  • y-axis: region acronym (sorted by Allen division, then alphabet)
  • x-axis: per-region 3D RMSE (µm)
  • bar color: Allen division (Isocortex, OLF, HPF, …)
  • shared x-axis across panels for direct comparison
  • optional --top_n filter to keep only the largest N regions by count
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_JSON = (os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                "per_region_rmse_scatter/per_region_rmse_scatter_75k_ibl_v2.json"))
DEFAULT_OUT_DIR = (os.path.expandvars("${RESULTS_DIR}/Neurips_2026/"
                   "per_region_rmse_scatter"))

PLOT_ORDER = ["ssl_cd_s500_75k", "anynet", "vit",
              "histgbm_band", "knn_pca_psd", "knn_band"]

DIVISION_COLOR = {
    "Isocortex": "#70FF71",
    "OLF":       "#9AD2BD",
    "HPF":       "#7ED04B",
    "CTXsp":     "#8ADA87",
    "CNU":       "#98D6F9",
    "TH":        "#FF7080",
    "HY":        "#E64438",
    "MB":        "#FF64FF",
    "HB":        "#FF9B88",
    "CB":        "#F0F080",
    "OTHER":     "#CCCCCC",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--out_suffix", default="v2")
    ap.add_argument("--top_n", type=int, default=None,
                    help="if set, keep top-N regions by sample count")
    ap.add_argument("--rmse_max", type=float, default=None,
                    help="x-axis cap (µm); default = global 99th pct")
    args = ap.parse_args()

    with open(args.json) as f:
        payload = json.load(f)
    acrs   = list(payload["axis_order_acrs"])
    divs   = list(payload["axis_order_divisions"])
    counts = np.asarray(payload["sample_count_in_order"], dtype=np.int64)
    per_model = payload["per_model"]
    n_regions = len(acrs)

    if args.top_n is not None and args.top_n < n_regions:
        keep_idx = np.argsort(-counts)[:args.top_n]
        keep_idx = np.sort(keep_idx)
        acrs   = [acrs[i] for i in keep_idx]
        divs   = [divs[i] for i in keep_idx]
        counts = counts[keep_idx]
        n_regions = len(acrs)
        rmse_per_model = {
            k: np.asarray(per_model[k]["per_sid_rmse_um_in_order"],
                          dtype=np.float64)[keep_idx]
            for k in PLOT_ORDER
        }
    else:
        rmse_per_model = {
            k: np.asarray(per_model[k]["per_sid_rmse_um_in_order"],
                          dtype=np.float64)
            for k in PLOT_ORDER
        }

    pooled = np.concatenate([rmse_per_model[k] for k in PLOT_ORDER])
    pooled = pooled[np.isfinite(pooled)]
    rmse_max = (args.rmse_max if args.rmse_max is not None
                else float(np.percentile(pooled, 99)))

    y_pos = np.arange(n_regions)[::-1]
    bar_colors = [DIVISION_COLOR.get(d, "#CCCCCC") for d in divs]

    height = max(7.0, min(60.0, 0.16 * n_regions + 1.5))
    fig, axes = plt.subplots(2, 3, figsize=(16, height),
                              sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, key in zip(axes, PLOT_ORDER):
        rmse = rmse_per_model[key]
        med = float(np.nanmedian(rmse))
        ax.barh(y_pos, rmse, height=0.85,
                color=bar_colors, edgecolor="black", linewidth=0.2,
                zorder=3)
        ax.axvline(med, color="black", linestyle="--", linewidth=1.0,
                   alpha=0.85, zorder=4,
                   label=f"median = {med:.0f} µm")
        ax.set_xlim(0, rmse_max)
        ax.set_ylim(-0.5, n_regions - 0.5)
        ax.set_title(
            f'{per_model[key]["label"].replace(" (rival)", "")}\n'
            f'overall RMSE = {per_model[key]["overall_rmse_um"]:.0f} µm',
            fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    # Y ticks on left column only
    for ax in (axes[0], axes[3]):
        ax.set_yticks(y_pos)
        ax.set_yticklabels(acrs, fontsize=5.5)
    for ax in axes:
        if ax not in (axes[0], axes[3]):
            ax.tick_params(axis="y", labelleft=False)
    for ax in axes[3:]:
        ax.set_xlabel("per-region 3D RMSE (µm)", fontsize=10)

    # Division legend (top-left of figure)
    handles = [plt.Rectangle((0, 0), 1, 1,
                             facecolor=DIVISION_COLOR[d],
                             edgecolor="black", linewidth=0.3)
               for d in DIVISION_COLOR]
    fig.legend(handles, list(DIVISION_COLOR.keys()),
               loc="upper center", ncol=11, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 0.985))

    fig.suptitle(
        f"IBL eval_v2_100k — per-region 3D RMSE  "
        f"(N={n_regions} regions"
        f"{', top-' + str(args.top_n) + ' by count' if args.top_n else ''};"
        f"  channel-avg + depth-line posthoc)",
        fontsize=11, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    suffix = args.out_suffix
    extra = f"_top{args.top_n}" if args.top_n else ""
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out_png = os.path.join(args.out_dir,
                           f"rmse_hist_by_region_75k_ibl_{suffix}{extra}.png")
    fig.savefig(out_png, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out_png}")


if __name__ == "__main__":
    main()
