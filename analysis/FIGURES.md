# NeurIPS 2026 Figure Tracker

Script-level index of plot generators used for the NeurIPS 2026 submission.
Each entry: what it does → what it reads → what it writes → how to run.

---

## Data & model source workspaces

NeurIPS figures pull from three HPC cluster trees. All shared via group ACLs.

| Owner | NetID | Workspace root | Provides |
|-------|-------|----------------|----------|
| **the authors** | `user` | `${REPO_ROOT}` | Allen w2v2 SSL ckpts (5K/25K/75K/240K/1M × distc/pdm/qv3), ft_gauss heads, lp_eval + lp_eval_v2 datasets, plotting scripts, ray_results/Neurips_2026 figures |
| **the authors** | `rival` | `${RIVAL_DIR}` | Rival baselines (ViT, AnyNet, NeuralBM, KNN-band, KNN-PCA-PSD, HistGBM-band, etc.), d2v / w2v2-large / WavLM ckpts; inventory: `MODEL_WEIGHTS_AND_RESULTS.md` |
| **collaborator** | `ibl` | `${IBL_DIR}` | IBL w2v2 + whisper-small SSL ckpts, IBL ft_gauss, IBL eval_v2_100k dataset, container `w2v2_cuda_cu128_ibl.sif`, ray_results (IBL); inventory: `active_paths_wav2vec2_ibl.txt`, `whisper_small_paths.txt` |

**Other supporting trees**
- `${MONKEY_DIR}/` — shared monkey LFP (4-class, Subject A/B)
- `${MISHI_DIR}/` — external collaborator's mouse HPC/RSC NeuroPixels LFP
- `${RESULTS_DIR}/Neurips_2026/` — **all figure outputs land here**
- `${CONTAINER_DIR}/` — `w2v2_cuda_cu128.sif`, `_ray.sif`, `_ibl.sif`, `_np2.sif`

**Cross-tree convention**: scripts in `user` read Allen ckpts from `user`, IBL ckpts from `ibl`, rival predictions from `rival`, and write all PNG/HTML outputs into `user/ray_results/Neurips_2026/`. `user` and `rival` are both the authors.

---

## Canonical color palette

Used consistently across all line / bar / KDE / overlay plots. Hex codes are stable — keep these in sync when adding new scripts.

### Rival baselines (Allen + IBL, panel titles + line colors)
| Rival | Hex | Hue |
|-------|-----|-----|
| HistGBM / band power | `#FB5607` | orange |
| kNN-5 / band power | `#8338EC` | purple |
| kNN-5 / PCA(50) PSD | `#FFBE0B` | yellow |
| PCA+Ridge / PSD (Allen only) | `#06A77D` | teal-green |
| ViT (rival) | `#1F78B4` | medium blue |
| AnyNet (rival) | `#33A02C` | green |

### w2v2 anchors (`MODEL_COLORS` in `plot_hierarchy_compare.py`)
| Mode | Hex | Hue |
|------|-----|-----|
| w2v2_ssl | `#5C6BC0` | indigo |
| w2v2_distc | `#EF5350` | red-pink |
| w2v2_xyz | `#26A69A` | teal |
| w2v2_distpred | `#26C6DA` | cyan |
| w2v2_dcdp | `#EC407A` | pink |
| w2v2_pretrained | `#AB47BC` | purple |

### IBL anchor (ibl flagship)
| Anchor | Key | Hex | Used in |
|--------|-----|-----|---------|
| w2v2 IBL 75k cd σ=500 (perchannel) | `ssl_cd_s500_75k` | `#882255` (wine / burgundy) | `plot_count_vs_error_ibl_v2.py`, `plot_rmse_kde_overlay_ibl_v2.py`, `plot_rmse_hist_ibl_v2.py`, `plot_count_vs_rmse_ibl_v2.py`, `plot_count_vs_error_with_region_rug_ibl_v2.py` |

### whisper-base / whisper-small variants (`MODEL_COLORS` in `plot_hierarchy_compare.py`)
| Backbone | Convention |
|----------|------------|
| whisper-base (`wb_*`) | solid hues — same per-mode colors as the generic `ssl/xyz/distc/...` keys |
| whisper-small (`ws_*`) | pastel variants of same hues |

### Region dot colors
- All scatter-panel scripts (Allen + IBL `_ibl_v2`) color **dots by Allen CCF RGB** via `iblatlas.AllenAtlas(res_um=25).regions.rgb` — never by model.
- The 12 **major brain divisions** legend (Isocortex, OLF, HPF, CTXsp, STR, PAL, TH, HY, MB, P, MY, CB) uses the same `regions.rgb` lookup, so swatches match dots exactly.

### When to use which
- **Region scatter / paired panels** (Figure 2): dots = Allen CCF; rival color appears only in the panel title.
- **Multi-model overlay** (KDE, hist, count-vs-error, horizontal bars): use the rival/anchor hex codes above for the line/bar of each model.

---

# Figure 2 — Per-region 3D RMSE scatter

## `plot_per_region_avg_anchor_vs_baselines_allen_75k.py`

**Does**: 2×3 paired-scatter grid per anchor — anchor SSL × FT mode vs 6 Allen baselines on Allen lp_eval. One dot per fine-region (116 fids).

**Reads**:
- Anchor predictions: `ray_results/Neurips_2026/<ssl_dir>/<ft_subdir>/gaussian_predictions.npz` (`ssl_dir ∈ {w2v2_75k_quantizer_best_v3, w2v2_75k_probe_dist_v2_matched, w2v2_75k_distc_best}`; `ft_subdir ∈ {finetune_gaussian_fullft, finetune_gaussian, finetune_gaussian_frozen}`)
- Classical baselines: `ray_results/Neurips_2026/baseline/preds_{histgbm_band,knn_band,knn_pca_psd,pca_ridge_psd}.npz`
- NN rivals: `${RIVAL_DIR}/ray_results/atlas_experiments/2026-04-22/{vit,anynet}_rival_xyz_hp_allen/gaussian_predictions.npz`
- Atlas meta: `blind_localization/data/atlas_data/compact_atlas_lp_eval/metadata.pkl` + iblatlas (`AllenAtlas(res_um=25)`)
- Caches: `Lfp2vec_benchmarks/scripts/.cache_lp_eval_test_meta_fid.npz`, `.cache_lp_eval_fid_volumes.npz`

**Writes** (9 PNGs):
```
ray_results/Neurips_2026/per_region_rmse_scatter/allen_75k_panels/
  panel_per_region_rmse_<ssl>_<ft>_vs_baselines_75k_allen_density.png
```

**Run**:
```bash
singularity exec ${CONTAINER_DIR}/w2v2_cuda_cu128_ibl.sif \
    python3 plot_per_region_avg_anchor_vs_baselines_allen_75k.py \
        --anchors all --agg rmse --size-by-density \
        --out_dir ray_results/Neurips_2026/per_region_rmse_scatter/allen_75k_panels
```

**Key flags**: `--agg {mean,rmse,median}`, `--size-by-density` (size = samples / CCF mm³), `--volume-edge` (size = samples, edge thickness = volume), `--anchors <ssl>_<ft>,...` or `all`. Posthoc applied: `gauss_wcons_line` (weighted-consensus + line-projection refinement). Runs on cs login or any CPU node — no GPU.

---

## `plot_per_region_recall_anchor_vs_baselines_allen_75k.py`

**Does**: Same 2×3 paired-scatter layout as the RMSE script, but the per-region metric is **classification recall** (XYZ → atlas-voxel-label → per-class accuracy at the 116 lp_eval fine classes). One dot per fid, x = anchor recall, y = baseline recall.

**Reads**: same anchor + baseline `gaussian_predictions.npz` files as the RMSE script. Atlas: `data/allen_ccf/annotation_25.nrrd` + `structure_tree.json` (parent-walk to canonical 116 fids). Posthoc: `gauss_wcons_line`.

**Writes** (9 PNGs in linear axis, 9 more in log axis):
```
ray_results/Neurips_2026/per_region_rmse_scatter/allen_75k_recall_panels/
  panel_per_region_recall_<ssl>_<ft>_vs_baselines_75k_allen[_log].png
```

**Run**:
```bash
singularity exec ${CONTAINER_DIR}/w2v2_cuda_cu128_ibl.sif \
    python3 plot_per_region_recall_anchor_vs_baselines_allen_75k.py \
        --posthoc_key gauss_wcons_line --axis_scale {linear,log,symlog}
```

**Key flags**: `--posthoc_key {gauss_weighted,gauss_wcons_line,raw}`, `--axis_scale {linear,log,symlog}` (log clips zero-recall regions to floor=1e-3), `--anchors all`. Best balanced recall (across 116 fids, posthoc=gauss_wcons_line): **distc · Full FT 10.11%, qv3 · Full FT 9.86%, pdm · Full FT 7.87%** vs best rival AnyNet 3.45%, ViT 3.21%, classical baselines ~1%. Login-node CPU run, ~1 min.

---

## `plot_per_region_roc_voxel_dist_anchor_vs_baselines_allen_75k.py`

**Does**: One-vs-rest ROC per anchor (anchor + 6 baselines overlaid). Score per (sample, class): `score[i, C] = − dist(pred_xyz[i], nearest atlas voxel of class C)` in µm. Pred lands inside region C → score = 0 (max); outside → −distance. Per-class ROC ranks all 473,976 samples by closeness to C's territory; aggregated to **macro AUC** (mean over 116 classes) and **weighted AUC** (sample-count-weighted).

**Reads**: same anchor + baseline npz set as the RMSE script. Atlas via `nrrd.read(annotation_25.nrrd)` → 116-class label volume (parent-walk to canonical fids).

**Writes** (9 PNGs):
```
ray_results/Neurips_2026/per_region_rmse_scatter/allen_75k_roc_voxel_panels/
  roc_voxeldist_macro_<ssl>_<ft>_vs_baselines_75k_allen.png
```

**Run**:
```bash
singularity exec ${CONTAINER_DIR}/w2v2_cuda_cu128_ibl.sif \
    python3 plot_per_region_roc_voxel_dist_anchor_vs_baselines_allen_75k.py \
        --posthoc_key gauss_wcons_line --curve macro
```

**Implementation note** (perf-critical): scores are computed via streaming `scipy.ndimage.distance_transform_edt` — for each class C, build a single distance volume (~7s, 620 MB float64), index at all 15 models' pred-voxels in lockstep, then free. Total runtime ~17 min for all 9 anchors + 6 baselines on login-node CPU. The cKDTree-per-class approach was 7.5 min *per model* (unusable at this scale).

**Numbers** (75K, posthoc=gauss_wcons_line, macro AUC over 116 classes):
| Model | Macro AUC | Weighted AUC |
|---|---:|---:|
| distc · Full FT | 0.949 | 0.934 |
| distc · CNN-frozen | 0.948 | 0.937 |
| qv3 · Full FT | 0.947 | 0.937 |
| pdm · Full FT | 0.942 | 0.925 |
| AnyNet (best rival) | 0.857 | 0.853 |
| ViT | 0.796 | 0.808 |
| kNN-PCA-PSD | 0.772 | 0.750 |
| PCA+Ridge / PSD | 0.733 | 0.650 |
| kNN-band | 0.687 | 0.643 |
| HistGBM | 0.674 | 0.632 |

At FPR = 0.1, SSL anchors hit TPR ≈ 0.85 vs AnyNet ≈ 0.55 — **~30 pp gap at the operationally meaningful low-FPR regime**.

**Sanity check on prediction localization**: 100% of all model predictions land inside the (528,320,456) atlas box; ≥ 99.9% land inside the brain mask (max off-brain drift ≤ 170 µm — single cortical-layer thickness). Voxel-distance scores are tight, no off-brain pathology.

**Why not centroid-based score?** Earlier `plot_per_region_roc_anchor_vs_baselines_allen_75k.py` (centroid-Gaussian) is **deprecated for Fig 2** — penalizes correct predictions in elongated regions (HPF, fiber tracts) just because they're far from the geometric center of the region; gives macro AUC < 0.5 for HistGBM/kNN-band because their uncalibrated `stds` push the Gaussian likelihood at true centroids below random. The voxel-distance version respects region shape, matches the recall scatter's atlas-lookup framework, and gives all baselines AUC > chance.

---

# Figure 3 — Allen depth-5 confusion matrices (lp_eval canonical, snap-to-brain)

## `plot_depth2_confusion_allen.py`

**Does**: Depth-N confusion matrices on Allen lp_eval test (all 5 folds, n=473,976 samples). For each of {AnyNet, ViT, w2v2_75k_distc, w2v2_75k_pdm, w2v2_75k_qv3}, voxelize the model's `gauss_wcons_line` posthoc XYZ predictions into Allen `annotation_25.nrrd` → ancestor lookup at the requested depth → confusion matrix + balanced accuracy. Despite the file name, the script is **depth-parametric** via `--depth N`. Fig 3 uses `--depth 5 --lp-eval-progression --snap-to-brain` for the canonical 11-class lp_eval rollup with no OUTSIDE bucket.

**Reads**:
- Model predictions (refined posthoc): `<model_dir>/refine_posthoc/refined_predictions.npz` (key `gauss_wcons_line`)
  - user: `ray_results/Neurips_2026/w2v2_75k_{distc_best, probe_dist_v2_matched, quantizer_best_v3}/refine_posthoc/refined_predictions.npz`
  - rival: `RivalBaselines/ray_results/atlas_experiments/2026-04-22/{anynet, vit}_rival_xyz_hp_allen/refine_posthoc/refined_predictions.npz`
- Atlas: `data/allen_ccf/{annotation_25.nrrd, structure_tree.json}`
- lp_eval canonical maps: `blind_localization/data/atlas_data/compact_atlas_lp_eval/metadata.pkl` (`fine_id_to_acr` 116-fid set + `effective_label_maps_by_depth[depth]` rollup)
- Snap cache (built once per depth): `Lfp2vec_benchmarks/scripts/.cache_allen25_nearest_<tag>.npz` where `<tag>` is e.g. `d5_lpeval`

**Writes** (per depth, under output dir suffix `_lpeval_snap` for canonical Fig 3 mode):
```
ray_results/Neurips_2026/per_region_rmse_scatter/depth5_confusion_lpeval_snap/
  confusion_<model>_d5.png    # 5 per-model heatmaps with cell counts
  confusion_grid.png           # 1×5 side-by-side panel
  summary.json                 # per-model bal_acc, top1, full CMs, label list
```

**Run** (Fig 3 — canonical depth 5):
```bash
singularity exec ${CONTAINER_DIR}/w2v2_cuda_cu128_ibl.sif \
    python3 Lfp2vec_benchmarks/scripts/plot_depth2_confusion_allen.py \
        --depth 5 --lp-eval-progression --snap-to-brain
```

**Key flags**:
- `--depth N` — Allen native depth (default 2). Tested at 2/3/4/5; works through 9.
- `--lp-eval-progression` — use `effective_label_maps_by_depth` from lp_eval metadata for canonical class names + ordering. Otherwise uses strict Allen-tree depth-N ancestor.
- `--snap-to-brain` — pre-computes per-depth EDT (`scipy.ndimage.distance_transform_edt`) over the valid-voxel mask (sids that have a depth-N rollup). Predictions outside the volume, on background voxels, or with no depth-N ancestor get snapped to the nearest valid voxel before lookup. Eliminates the OUTSIDE bucket and recovers all 473,976 samples (no drops). EDT runs ~15s, cached after.
- `--models` — comma-separated subset of `{anynet, vit, distc, pdm, qv3}`; default `all`.

**Posthoc**: `gauss_wcons_line` (weighted-consensus + per-probe line projection) — the canonical posthoc per `feedback_posthoc_wcons_line_vs_weighted.md`. Loaded directly from `refined_predictions.npz`; not recomputed.

**Headline depth-5 bal_acc** (lp_eval+snap, 11 canonical classes, n=473,976):
| Model | bal_acc | top-1 |
|---|---|---|
| w2v2 75k qv3 | **0.370** | 0.810 |
| w2v2 75k distc | 0.367 | 0.814 |
| w2v2 75k pdm | 0.330 | 0.767 |
| AnyNet | 0.256 | 0.666 |
| ViT | 0.201 | 0.612 |

Class set at depth 5: `DORpm, DORsm, HPF, Isocortex, LZ, MRN, PRT, SCm, alv, fi, hc`.

**Caveats**:
- Uses `gauss_wcons_line` posthoc-refined XYZ. To switch to raw μ or `gauss_weighted`, edit `POSTHOC_KEY` near the top of the script (one-line change).
- Without `--snap-to-brain`, ~10% of TRUE samples drop at depth 5 because their Allen voxel sid (e.g. MB at depth 3) has no atlas depth-5 sub-label. Snap fills this by spatial proximity.
- `gaussian_predictions.npz` (raw μ) and `refine_posthoc/refined_predictions.npz` (posthoc bundle) share row count and ordering = exactly `test_fold1..test_fold5` concatenated (per `metadata.pkl → split_n_samples`). Cross-model true distributions are identical down to per-class counts; verified during script run.

---

## `plot_per_region_avg_w2v2_vs_all_panel_ibl_v2.py`

**Does**: 8-rival paired-scatter panel for IBL 75K v2 (309 canonical fids). Anchor = w2v2.

**Reads**: w2v2 anchor `gaussian_predictions.npz` + IBL baselines + iblatlas. IBL eval split: `compact_atlas_lp_eval_v2`.

**Writes**: `panel_per_region_mean_w2v2_vs_all_75k_ibl_v2.png` (+ `_labeled`, `_240k` variants) under `per_region_rmse_scatter/`.

---

## `plot_per_region_avg_w2v2_vs_all_panel_ibl_kabsch.py`

**Does**: Same as above but with Kabsch-aligned coordinates.

**Writes**: `panel_per_region_mean_w2v2_vs_all_{75k,240k}_ibl_kabsch.png`.

---

## `plot_per_region_avg_w2v2_vs_all_ibl_v2.py`

**Does**: Single-rival scatters (one PNG per rival) for IBL.

**Writes**: `scatter_per_region_mean_w2v2_vs_{anynet,histgbm_band,knn_band,knn_pca_psd,vit}_75k_ibl_v2.png` (+ `_labeled`).

---

## `plot_per_region_avg_w2v2_vs_vit_ibl_v2.py`

**Does**: w2v2 vs ViT comparison — paired bar + scatter (RMSE aggregation).

**Writes**: `paired_bar_per_region_w2v2_vs_vit_75k_ibl_v2.png`, `scatter_per_region_rmse_w2v2_vs_vit_75k_ibl_v2.png`.

---

## `plot_per_region_rmse_scatter_ibl_v2.py`

**Does**: Raw per-region RMSE scatter (no rival overlay).

**Writes**: `per_region_rmse_scatter_75k_ibl_v2.{png,json}`.

---

## `plot_qq_w2v2_vs_all_panel_ibl_v2.py`

**Does**: QQ plots — empirical error CDFs of w2v2 vs each rival.

**Writes**: `panel_qq_w2v2_vs_all_{75k,240k}_ibl_v2.png`, `qq_w2v2_vs_vit_75k_ibl_v2.png`.

---

## `plot_per_region_rmse_horizontal_ibl_v2.py`

**Does**: Per-region horizontal RMSE bar chart (sorted by error).

**Writes**: `per_region_rmse_horizontal_75k_ibl_v2.png` (+ `_top60`).

---

## `plot_rmse_hist_ibl_v2.py`

**Does**: 2×3 histogram of per-sample errors across 6 models.

**Writes**: `rmse_hist_75k_ibl_v2.png`.

---

## `plot_rmse_hist_by_region_ibl_v2.py`

**Does**: Histogram per region (small multiples).

**Writes**: `rmse_hist_by_region_75k_ibl_v2.png` (+ `_top60`).

---

## `plot_rmse_kde_overlay_ibl_v2.py`

**Does**: KDE overlay of per-sample error distributions.

**Writes**: `rmse_kde_overlay_75k_ibl_v2.png`.

---

## `plot_count_vs_error_ibl_v2.py`

**Does**: Per-sample scatter — region sample-count (x) vs error (y).

**Writes**: `count_vs_error_75k_ibl_v2.png`.

---

## `plot_count_vs_error_with_region_rug_ibl_v2.py`

**Does**: Same as above + rug strip showing region density.

**Writes**: `count_vs_error_with_region_rug_75k_ibl_v2.png`.

---

## `plot_count_vs_rmse_ibl_v2.py`

**Does**: Per-region aggregated RMSE vs sample count.

**Writes**: `count_vs_rmse_75k_ibl_v2.png`.

---

## `plot_w2v2_vs_vit_alternatives_ibl_v2.py`

**Does**: 4 specialty comparison plots — Bland-Altman, CDF overlay, Δ histogram, hexbin Δ.

**Writes**: `bland_altman_w2v2_vs_vit_75k_ibl_v2.png`, `cdf_overlay_*.png`, `delta_hist_*.png`, `hexbin_delta_*.png`.

---

## `plot_w2v2_vs_vit_symmetrized_ibl_v2.py`

**Does**: Mirror-symmetrize per-region errors across hemispheres.

**Writes**: `mirror_symmetrize_w2v2_vs_vit_75k_ibl_v2.png`.

---

## `plot_scatter_w2v2_vs_vit_by_region_ibl_v2.py`

**Does**: Scatter colored/grouped by region.

**Writes**: `scatter_w2v2_vs_vit_by_region_75k_ibl_v2.png`.

---

## Template — add new entries below

```
## `<script>.py`
**Does**: <one-line purpose>
**Reads**: <input paths>
**Writes**: <output paths>
**Run**: <example command>
**Notes** (optional): <container, flags, dataset, metric, posthoc>
```
