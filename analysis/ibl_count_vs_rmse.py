"""IBL eval_v2_100k — per-region sample count vs 3D RMSE scatter.

Reads the JSON written by `plot_per_region_rmse_scatter_ibl_v2.py`
(`per_region_rmse_scatter_75k_ibl_v2.json`) and plots, for each of the
6 models, every region as a point at (sample_count, RMSE_um).

Same 6 models, same posthoc, same 309 strict canonical fids, ≥5-sample
filter — just a different layout to expose the count→RMSE relationship.

Usage (no GPU; CPU container):
  singularity exec ${CONTAINER_DIR}/${CONTAINER} \
    python3 plot_count_vs_rmse_ibl_v2.py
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

MODEL_COLORS = {
    "ssl_cd_s500_75k": "#882255",
    "vit":             "#1F78B4",
    "anynet":          "#33A02C",
    "histgbm_band":    "#FB5607",
    "knn_band":        "#8338EC",
    "knn_pca_psd":     "#FFBE0B",
}
PLOT_ORDER = ["vit", "anynet", "histgbm_band", "knn_band", "knn_pca_psd",
              "ssl_cd_s500_75k"]  # SSL last → on top
TOP_K_LABELS = 6  # per-model worst-RMSE regions to annotate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--out_suffix", default="v2")
    args = ap.parse_args()

    with open(args.json) as f:
        payload = json.load(f)

    acrs = payload["axis_order_acrs"]
    counts = np.asarray(payload["sample_count_in_order"], dtype=np.int64)
    n_show = len(acrs)
    assert n_show == len(counts)

    per_model = payload["per_model"]
    print(f"[*] {n_show} regions, {len(per_model)} models")

    # ── Plot ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    finite_max = 0.0
    for key in PLOT_ORDER:
        rmse = np.asarray(per_model[key]["per_sid_rmse_um_in_order"],
                          dtype=np.float64)
        finite = np.isfinite(rmse)
        if finite.any():
            finite_max = max(finite_max, float(np.nanmax(rmse[finite])))

        label = (f'{per_model[key]["label"]}  '
                 f'(RMSE={per_model[key]["overall_rmse_um"]:.0f} µm)')
        ax.scatter(counts[finite], rmse[finite],
                   s=28, color=MODEL_COLORS[key], alpha=0.80,
                   edgecolor="white", linewidth=0.4,
                   label=label, zorder=3 if key != "ssl_cd_s500_75k" else 4)

    # Per-model linear OLS trend (count → RMSE) to surface any residual
    # sample-size effect even though IBL eval_v2_100k is roughly balanced.
    for key in PLOT_ORDER:
        rmse = np.asarray(per_model[key]["per_sid_rmse_um_in_order"],
                          dtype=np.float64)
        finite = np.isfinite(rmse)
        if finite.sum() < 10:
            continue
        x = counts[finite].astype(np.float64)
        y = rmse[finite]
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, slope * xs + intercept,
                color=MODEL_COLORS[key], linewidth=1.2, alpha=0.55,
                linestyle="--", zorder=2)

    # Worst-RMSE region labels per model (sparse to avoid clutter)
    label_targets = {}
    for key in PLOT_ORDER:
        rmse = np.asarray(per_model[key]["per_sid_rmse_um_in_order"],
                          dtype=np.float64)
        finite = np.flatnonzero(np.isfinite(rmse))
        if len(finite) == 0:
            continue
        topk = finite[np.argsort(rmse[finite])[-TOP_K_LABELS:]]
        for i in topk:
            # Pick the highest-RMSE model for each region label so multiple
            # models don't double-stack labels on the same region.
            cur = label_targets.get(i)
            if cur is None or rmse[i] > cur[1]:
                label_targets[i] = (key, float(rmse[i]))

    for i, (key, r) in label_targets.items():
        ax.annotate(
            acrs[i], xy=(counts[i], r),
            xytext=(4, 3), textcoords="offset points",
            ha="left", va="bottom",
            fontsize=6.8, color="black",
            bbox=dict(facecolor="white", alpha=0.55,
                      edgecolor="none", pad=0.3),
            zorder=6)

    ax.set_xlabel("samples per region", fontsize=11)
    ax.set_xlim(counts.min() * 0.98, counts.max() * 1.02)
    ax.set_ylabel("per-region 3D RMSE (µm)\n"
                  "(channel-avg + depth-line fit posthoc)", fontsize=11)
    ax.set_ylim(0, finite_max * 1.05 if finite_max > 0 else 5000)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax.set_title(
        f"IBL eval_v2_100k — sample count vs per-region RMSE\n"
        f"strict {payload['n_strict_canonical']} canonical fids, "
        f"≥{payload['min_samples_filter']} samples (n={n_show}); "
        f"counts narrow (1200–1571) — eval set is balanced by design",
        fontsize=10.5)

    fig.tight_layout()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out_png = os.path.join(args.out_dir,
                           f"count_vs_rmse_75k_ibl_{args.out_suffix}.png")
    fig.savefig(out_png, dpi=240, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[+] wrote {out_png}")


if __name__ == "__main__":
    main()
