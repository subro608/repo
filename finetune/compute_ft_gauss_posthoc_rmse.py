"""Compute per-axis and overall RMSE from post-hoc refined ft_gauss predictions
(both gauss_wcons_depth_regr = depth regression and gauss_weighted = time/channel
weighted average); save CSV + bar plots per variant for each method."""
import csv
import os
import numpy as np
import matplotlib.pyplot as plt

NR26 = os.path.expandvars("${RESULTS_DIR}/Neurips_2026")
OUT_DIR = os.path.join(NR26, "ft_gauss_rmse_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

SCALES = ["5k", "25k", "75k", "240k", "1M"]
VARIANTS = {
    "distc": "distc_best",
    "pd_v2": "probe_dist_v2_matched",
    "qv3":   "quantizer_best_v3",
}
METHODS = {
    "depth_regr": "gauss_wcons_depth_regr",  # best XYZ refinement
    "weighted":   "gauss_weighted",           # time-chunk weighted average
}
AXIS_NAMES = ["AP", "DV", "ML"]


def rmse_stats(preds: np.ndarray, true: np.ndarray) -> dict:
    resid = preds - true
    per_axis = np.sqrt((resid ** 2).mean(axis=0))
    overall = float(np.sqrt((resid ** 2).mean()))
    return {
        "rmse_AP": float(per_axis[0]),
        "rmse_DV": float(per_axis[1]),
        "rmse_ML": float(per_axis[2]),
        "rmse_overall": overall,
        "n_samples": int(preds.shape[0]),
    }


def main() -> None:
    rows: list[dict] = []
    for variant_key, variant_suffix in VARIANTS.items():
        for scale in SCALES:
            model_dir = f"w2v2_{scale}_{variant_suffix}"
            npz_path = os.path.join(NR26, model_dir, "refine_posthoc", "refined_predictions.npz")
            if not os.path.isfile(npz_path):
                print(f"MISS: {npz_path}")
                continue
            with np.load(npz_path, allow_pickle=True) as d:
                true = d["true"].astype(np.float64)
                method_arrays = {m: d[k].astype(np.float64) for m, k in METHODS.items() if k in d.files}
            for method_key, preds in method_arrays.items():
                stats = rmse_stats(preds, true)
                row = {"variant": variant_key, "scale": scale, "model": model_dir,
                       "method": method_key, **stats}
                rows.append(row)
                print(f"{model_dir:45s} [{method_key:10s}]  AP={stats['rmse_AP']:6.1f}  "
                      f"DV={stats['rmse_DV']:6.1f}  ML={stats['rmse_ML']:6.1f}  "
                      f"overall={stats['rmse_overall']:6.1f}  N={stats['n_samples']}")

    csv_path = os.path.join(OUT_DIR, "ft_gauss_posthoc_rmse.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "scale", "model", "method",
                                               "rmse_AP", "rmse_DV", "rmse_ML",
                                               "rmse_overall", "n_samples"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV saved: {csv_path}")

    variant_display = {"distc": "Distance Contrastive (distc)",
                       "pd_v2": "Probe Distance v2 Matched (pd_v2)",
                       "qv3":   "Quantizer v3 (qv3)"}
    method_display = {"depth_regr": "post-hoc depth regression (gauss_wcons_depth_regr)",
                      "weighted":   "post-hoc time/channel weighted (gauss_weighted)"}
    axis_colors = {"AP": "#1f77b4", "DV": "#2ca02c", "ML": "#d62728", "overall": "#7f7f7f"}

    for method_key in METHODS:
        for variant_key in VARIANTS:
            variant_rows = [r for r in rows if r["variant"] == variant_key
                            and r["method"] == method_key]
            scales_present = [r["scale"] for r in variant_rows]
            x = np.arange(len(scales_present))
            width = 0.2
            fig, ax = plt.subplots(figsize=(8, 5))
            metrics = ["rmse_AP", "rmse_DV", "rmse_ML", "rmse_overall"]
            labels = ["AP", "DV", "ML", "overall"]
            for i, (m, lab) in enumerate(zip(metrics, labels)):
                vals = [r[m] for r in variant_rows]
                bars = ax.bar(x + (i - 1.5) * width, vals, width,
                              label=lab, color=axis_colors[lab])
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5,
                            f"{v:.0f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(scales_present)
            ax.set_xlabel("SSL pre-training data scale")
            ax.set_ylabel("RMSE (µm)")
            ax.set_title(f"{method_display[method_key]}\n{variant_display[variant_key]}")
            ax.legend(loc="upper right", ncol=4)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            plot_path = os.path.join(OUT_DIR, f"posthoc_{method_key}_bars_{variant_key}.png")
            fig.savefig(plot_path, dpi=200)
            plt.close(fig)
            print(f"Plot saved: {plot_path}")


if __name__ == "__main__":
    main()
