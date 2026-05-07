"""IBL eval_v2_100k — per-region 3D RMSE, regions on Y axis.

Reads per_region_rmse_scatter_75k_ibl_v2.json (built by
plot_per_region_rmse_scatter_ibl_v2.py) and plots:

  • y-axis: brain region acronym (sorted by Allen division, then alphabet)
  • x-axis: per-region 3D RMSE (µm)
  • one colored dot per model per region (canonical 6-model palette)
  • left-margin colored strip + division labels (Isocortex, OLF, …)
  • optional --top_n filter to keep the largest N regions by sample count

Run on login node / cs partition; no GPU, no iblatlas (works from JSON only).
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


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
                    help="x-axis cap (µm); default = global 99th pct of RMSE")
    args = ap.parse_args()

    with open(args.json) as f:
        payload = json.load(f)
    acrs = payload["axis_order_acrs"]
    divs = payload["axis_order_divisions"]
    counts = np.asarray(payload["sample_count_in_order"], dtype=np.int64)
    per_model = payload["per_model"]
    n_regions = len(acrs)

    if args.top_n is not None and args.top_n < n_regions:
        keep_idx = np.argsort(-counts)[:args.top_n]
        keep_idx = np.sort(keep_idx)  # preserve division ordering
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

    # Y position: 0 at top → reverse range so first region is highest
    y_pos = np.arange(n_regions)[::-1]

    # Build division runs (contiguous blocks in `divs`)
    runs = []
    cur, start = divs[0], 0
    for i in range(1, n_regions):
        if divs[i] != cur:
            runs.append((cur, start, i - 1))
            cur, start = divs[i], i
    runs.append((cur, start, n_regions - 1))

    # Figure size: ~0.16 inch per region row, capped reasonably
    height = max(6.0, min(60.0, 0.18 * n_regions + 1.5))
    fig, ax = plt.subplots(1, 1, figsize=(10.5, height))

    # Light alternating row banding for readability
    for i in range(n_regions):
        if i % 2 == 0:
            ax.axhspan(y_pos[i] - 0.5, y_pos[i] + 0.5,
                       color=(0.96, 0.96, 0.96), zorder=0)

    # Plot dots (SSL last → on top)
    for key in PLOT_ORDER:
        rmse = rmse_per_model[key]
        is_ssl = (key == "ssl_cd_s500_75k")
        ax.scatter(rmse, y_pos,
                   s=28 if is_ssl else 22,
                   color=MODEL_COLORS[key],
                   alpha=0.95 if is_ssl else 0.80,
                   edgecolor="white", linewidth=0.4,
                   zorder=4 if is_ssl else 3,
                   label=(f'{per_model[key]["label"].replace(" (rival)", "")}'
                          f'  (overall={per_model[key]["overall_rmse_um"]:.0f} µm)'))

    ax.set_xlim(0, rmse_max)
    ax.set_ylim(-0.5, n_regions - 0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(acrs, fontsize=6.5)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("per-region 3D RMSE (µm) — channel-avg + depth-line posthoc",
                  fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)

    # Left strip: one colored rectangle per division run (in axes-fraction
    # x, data y), labelled with division acronym
    strip_x0, strip_w = -0.085, 0.035
    for div_acr, start, end in runs:
        # `start..end` are positions on the original (top-down) axis; map to
        # y_pos coordinates (which are flipped)
        y_top = y_pos[start] + 0.5
        y_bot = y_pos[end] - 0.5
        rect = Rectangle(
            (strip_x0, y_bot), strip_w, y_top - y_bot,
            transform=ax.get_yaxis_transform(),
            facecolor=DIVISION_COLOR.get(div_acr, "#CCCCCC"),
            edgecolor="black", linewidth=0.4,
            clip_on=False, zorder=4)
        ax.add_patch(rect)
        if (end - start) >= 1:  # only label if ≥2 regions
            ax.annotate(
                div_acr,
                xy=(strip_x0 + strip_w / 2, (y_top + y_bot) / 2),
                xycoords=("axes fraction", "data"),
                ha="center", va="center", fontsize=8, fontweight="bold",
                color="white" if div_acr == "HY" else "black",
                annotation_clip=False, zorder=5,
                rotation=90 if (y_top - y_bot) > 4 else 0)

    title = (f"IBL eval_v2_100k — per-region 3D RMSE  "
             f"(N={n_regions} regions"
             f"{', top-' + str(args.top_n) + ' by count' if args.top_n else ''}"
             f")")
    fig.suptitle(title, fontsize=11, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.985])

    suffix = args.out_suffix
    extra = f"_top{args.top_n}" if args.top_n else ""
    out_png = os.path.join(args.out_dir,
                           f"per_region_rmse_horizontal_75k_ibl_{suffix}{extra}.png")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out_png}")


if __name__ == "__main__":
    main()
