# Lfp2vec_benchmarks — Config Reference

All YAML configs live in `configs/`. Pattern: `{backbone}_{data}_{mode}_{purpose}.yaml`

## Naming Conventions

- **backbone**: `wav2vec2` | `whisper_base` (wb) | `whisper_small` (ws) | `whisper_tiny` (wt)
- **data**: `5k` (Allen 5K/class) | `ibl` (IBL dataset) | `1M` (Allen 1M)
- **mode**: `ssl` | `distc` | `distpred` | `dcdp` (distc+distpred)
- **purpose**: `hebo` = Ray Tune HP search | `best` = 200-epoch full training | `tune` = older Ray Tune

## Config Table

| Config | Backbone | Mode | Tune Metric | Epochs | Trials | Results Dir |
|--------|----------|------|-------------|:------:|:------:|-------------|
| `base.yaml` | — | shared defaults | — | — | 500 | — |
| **wav2vec2 — Ray Tune** |
| `wav2vec2_5k_ssl_tune.yaml` | wav2vec2 | SSL (InfoNCE) | loss_per_mask (min) | 10 | 80 | `Neurips_2026/w2v2_5k_ssl_hebo` |
| `wav2vec2_5k_ssl_v2_tune.yaml` | wav2vec2 | SSL v2 (anti-collapse) | loss_per_mask (min) | 10 | 80 | `Neurips_2026/w2v2_5k_ssl_v2_hebo` |
| `wav2vec2_5k_ssl_v3_tune.yaml` | wav2vec2 | SSL v3 (VICReg) | val_loss (min) | 10 | 80 | `Neurips_2026/w2v2_5k_ssl_v3_hebo` |
| `wav2vec2_5k_distc_tune.yaml` | wav2vec2 | distc only | spatial_corr (max) | 10 | 80 | `Neurips_2026/w2v2_5k_distc_hebo` |
| `wav2vec2_5k_distc_valloss_tune.yaml` | wav2vec2 | distc only | val_loss (min) | 10 | 80 | `Neurips_2026/w2v2_5k_distc_valloss_hebo` |
| `wav2vec2_5k_distpred_tune.yaml` | wav2vec2 | distpred only | spatial_corr (max) | 10 | 80 | `Neurips_2026/w2v2_5k_distpred_hebo` |
| `wav2vec2_5k_distpred_valloss_tune.yaml` | wav2vec2 | distpred only | val_loss (min) | 10 | 80 | `Neurips_2026/w2v2_5k_distpred_valloss_hebo` |
| **wav2vec2 — Full Training (200ep)** |
| `wav2vec2_5k_ssl_v3_best.yaml` | wav2vec2 | SSL v3 | — | 200 | — | `Neurips_2026/w2v2_5k_ssl_v3_best` |
| `wav2vec2_5k_distc_best.yaml` | wav2vec2 | distc only | — | 200 | — | `Neurips_2026/w2v2_5k_distc_best` |
| `wav2vec2_5k_distpred_best.yaml` | wav2vec2 | distpred only | — | 200 | — | `Neurips_2026/w2v2_5k_distpred_best` |
| `wav2vec2_5k_distc_only.yaml` | wav2vec2 | distc only (standalone) | — | 200 | — | — |
| `wav2vec2_5k_dcdp_only.yaml` | wav2vec2 | distc+distpred | — | 200 | — | — |
| **wav2vec2 — Ray Tune (IBL 5K)** |
| `wav2vec2_ibl_ssl_v3_hebo.yaml` | wav2vec2 | SSL v3 (IBL) | val_loss (min) | 10 | 50 | `Neurips_2026/raytune/w2v2_ibl_ssl_v3_hebo` |
| `wav2vec2_ibl_distc_hebo.yaml` | wav2vec2 | distc (IBL) | spatial_corr (max) | 10 | 50 | `Neurips_2026/raytune/w2v2_ibl_distc_hebo` |
| `wav2vec2_ibl_distc_hebo_v2.yaml` | wav2vec2 | distc (IBL) v2 | spatial_corr (max) | 10 | 100 | `Neurips_2026/raytune/w2v2_ibl_distc_hebo_v2` |
| `wav2vec2_5k_distc_moco_hebo.yaml` | wav2vec2 | distc + MoCo queue | spatial_corr (max) | 10 | 50 | `Neurips_2026/raytune/w2v2_5k_distc_moco_hebo` |
| **whisper-base — Ray Tune** |
| `whisper_base_5k_ssl_hebo.yaml` | whisper_distill | SSL | val_loss (min) | 10 | 80 | `Neurips_2026/wb5k_ssl_hebo` |
| `whisper_base_5k_distc_hebo.yaml` | whisper_distill | distc | spatial_corr (max) | 10 | 80 | `Neurips_2026/wb5k_distc_hebo` |
| `whisper_base_5k_distpred_hebo.yaml` | whisper_distill | distpred | spatial_corr (max) | 10 | 80 | `Neurips_2026/wb5k_distpred_hebo` |
| **whisper-small — Ray Tune (Allen 5K)** |
| `whisper_small_5k_ssl_hebo.yaml` | whisper_distill | SSL | val_loss (min) | 10 | 80 | `benchmarks/ws5k_ssl_hebo` |
| `whisper_small_5k_distc_hebo.yaml` | whisper_distill | distc | spatial_corr (max) | 10 | 80 | `Neurips_2026/ws5k_distc_hebo` |
| `whisper_small_5k_distpred_hebo.yaml` | whisper_distill | distpred | spatial_corr (max) | 10 | 80 | `Neurips_2026/ws5k_distpred_hebo` |
| **whisper-small — Ray Tune (IBL)** |
| `whisper_small_ibl_ssl_hebo.yaml` | whisper_distill | SSL | val_loss (min) | 10 | 80 | `Neurips_2026/ws_ibl5k_ssl_hebo` |
| `whisper_small_ibl_distc_hebo.yaml` | whisper_distill | distc | spatial_corr (max) | 10 | 80 | `Neurips_2026/ws_ibl5k_distc_hebo` |
| `whisper_small_ibl_distpred_hebo.yaml` | whisper_distill | distpred | spatial_corr (max) | 10 | 80 | `Neurips_2026/ws_ibl5k_distpred_hebo` |
| **whisper-small — Full Training v1 HPs (200ep)** |
| `whisper_small_5k_ssl_best.yaml` | whisper_distill | SSL | — | 200 | — | `Neurips_2026/ws_small_5k_ssl_best` |
| `whisper_small_5k_distc_best.yaml` | whisper_distill | distc | — | 200 | — | `Neurips_2026/ws_small_5k_distc_best` |
| `whisper_small_5k_distpred_best.yaml` | whisper_distill | distpred | — | 200 | — | `Neurips_2026/ws_small_5k_distpred_best` |
| **whisper-small — Full Training v2 HPs (better — 57.74% at 5K)** |
| `whisper_small_5k_distc_best_v2.yaml` | whisper_distill | distc | — | 200 | — | `Neurips_2026/ws_small_5k_distc_best_v2` |
| `whisper_small_5k_distpred_best_v2.yaml` | whisper_distill | distpred | — | 200 | — | `Neurips_2026/ws_small_5k_distpred_best_v2` |
| **whisper-tiny — Ray Tune** |
| `whisper_tiny_5k_ssl_hebo.yaml` | whisper_distill | SSL | val_loss (min) | 10 | 80 | `Neurips_2026/wt5k_ssl_hebo` |
| `whisper_tiny_5k_distc_hebo.yaml` | whisper_distill | distc | spatial_corr (max) | 10 | 80 | `Neurips_2026/wt5k_distc_hebo` |
| `whisper_tiny_5k_distpred_hebo.yaml` | whisper_distill | distpred | spatial_corr (max) | 10 | 80 | `Neurips_2026/wt5k_distpred_hebo` |
| **whisper-tiny — Full Training** |
| `whisper_tiny_5k_ssl_best.yaml` | whisper_distill | SSL | — | 100 | — | `Neurips_2026/ws_tiny_5k_ssl_best` |

## Notes

- All results dirs are under `${RESULTS_DIR}/`
- `hebo` configs use HEBO searcher (heteroscedastic GP + Sobol seeding) via Ray Tune
- `best` configs use HPs from the best HEBO trial — check config comments for source trial ID and metric
- **SSL metric**: `loss_per_mask` (w2v2 v1/v2) or `val_loss` (w2v2 v3, whisper SSL)
- **Spatial modes**: distc/distpred use `spatial_corr` (max) — SSL-only modes use `val_loss` (min)
- **atlas_depth=9** in all configs (104/105-class hierarchical label)
- **ssl_epochs=10** for HP search, **200** for full training (whisper-tiny=100)
- **Scaling runs** (25k/75k/240k/1M) reuse the 5K `best` config — data path overridden in sbatch
- **v2 HPs** (whisper-small distc/distpred) are strictly better than v1; prefer `_best_v2.yaml` configs
- **w2v2 ssl_v3 collapses** at large scales (75k+): cosine→1.0, eff_rank→1; distc mode is stable
- **IBL dist_sigma**: v1 configs used loguniform(25, 500) µm — too small for IBL probes (3–4mm span); v2 uses loguniform(200, 2000) µm
