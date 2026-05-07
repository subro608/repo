# Lfp2vec_benchmarks — Script Reference

All scripts live in `scripts/`. All sbatch jobs: 1 node, ${SLURM_PARTITION}, `${SLURM_ACCOUNT}`.

## Ray Tune Scripts (48h wall time, 16 CPUs, 96GB RAM)

### wav2vec2 — Allen 5K
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_raytune_w2v2_5k_ssl.sbatch` | rt_w2v2_5k_ssl | wav2vec2_5k_ssl_tune.yaml | `Neurips_2026/w2v2_5k_ssl_hebo` |
| `run_raytune_w2v2_5k_ssl_v2.sbatch` | rt_w2v2_ssl_v2 | wav2vec2_5k_ssl_v2_tune.yaml | `Neurips_2026/w2v2_5k_ssl_v2_hebo` |
| `run_raytune_w2v2_5k_ssl_v3.sbatch` | rt_w2v2_ssl_v3 | wav2vec2_5k_ssl_v3_tune.yaml | `Neurips_2026/w2v2_5k_ssl_v3_hebo` |
| `run_raytune_w2v2_5k_distc.sbatch` | rt_w2v2_5k_distc | wav2vec2_5k_distc_tune.yaml | `Neurips_2026/w2v2_5k_distc_hebo` |
| `run_raytune_w2v2_5k_distc_valloss.sbatch` | rt_w2v2_dc_vl | wav2vec2_5k_distc_valloss_tune.yaml | `Neurips_2026/w2v2_5k_distc_valloss_hebo` |
| `run_raytune_w2v2_5k_distpred.sbatch` | rt_w2v2_5k_distpred | wav2vec2_5k_distpred_tune.yaml | `Neurips_2026/w2v2_5k_distpred_hebo` |
| `run_raytune_w2v2_5k_distpred_valloss.sbatch` | rt_w2v2_dp_vl | wav2vec2_5k_distpred_valloss_tune.yaml | `Neurips_2026/w2v2_5k_distpred_valloss_hebo` |
| `run_raytune_w2v2_5k_distc_moco.sbatch` | rt_w2v2_5k_dc_moco | wav2vec2_5k_distc_moco_hebo.yaml | `Neurips_2026/raytune/w2v2_5k_distc_moco_hebo` |

### wav2vec2 — IBL 5K
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_raytune_w2v2_ibl_ssl_v3.sbatch` | rt_w2v2_ibl_ssl | wav2vec2_ibl_ssl_v3_hebo.yaml | `Neurips_2026/raytune/w2v2_ibl_ssl_v3_hebo` |
| `run_raytune_w2v2_ibl_distc.sbatch` | rt_w2v2_ibl_dc | wav2vec2_ibl_distc_hebo.yaml | `Neurips_2026/raytune/w2v2_ibl_distc_hebo` |
| `run_raytune_w2v2_ibl_distc_v2.sbatch` | rt_w2v2_ibl_dc_v2 | wav2vec2_ibl_distc_hebo_v2.yaml | `Neurips_2026/raytune/w2v2_ibl_distc_hebo_v2` |

### whisper-base — Allen 5K
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_raytune_wb5k_ssl_hebo.sbatch` | rt_wb5k_ssl | whisper_base_5k_ssl_hebo.yaml | `Neurips_2026/wb5k_ssl_hebo` |
| `run_raytune_wb5k_distc_hebo.sbatch` | rt_wb5k_distc | whisper_base_5k_distc_hebo.yaml | `Neurips_2026/wb5k_distc_hebo` |
| `run_raytune_wb5k_distpred_hebo.sbatch` | rt_wb5k_dp | whisper_base_5k_distpred_hebo.yaml | `Neurips_2026/wb5k_distpred_hebo` |

### whisper-small — Allen 5K
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_raytune_ws5k_ssl_hebo.sbatch` | rt_ws5k_ssl_hebo | whisper_small_5k_ssl_hebo.yaml | `benchmarks/ws5k_ssl_hebo` |
| `run_raytune_ws5k_distc_hebo.sbatch` | rt_ws5k_dc_hebo | whisper_small_5k_distc_hebo.yaml | `Neurips_2026/ws5k_distc_hebo` |
| `run_raytune_ws5k_distpred_hebo.sbatch` | rt_ws5k_dp_hebo | whisper_small_5k_distpred_hebo.yaml | `Neurips_2026/ws5k_distpred_hebo` |

### whisper-small — IBL 5K
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_raytune_ws_ibl_ssl.sbatch` | rt_ws_ibl_ssl | whisper_small_ibl_ssl_hebo.yaml | `Neurips_2026/ws_ibl5k_ssl_hebo` |
| `run_raytune_ws_ibl_distc.sbatch` | rt_ws_ibl_distc | whisper_small_ibl_distc_hebo.yaml | `Neurips_2026/ws_ibl5k_distc_hebo` |
| `run_raytune_ws_ibl_distpred.sbatch` | rt_ws_ibl_distpred | whisper_small_ibl_distpred_hebo.yaml | `Neurips_2026/ws_ibl5k_distpred_hebo` |

### whisper-tiny — Allen 5K
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_raytune_wt5k_ssl_hebo.sbatch` | rt_wt5k_ssl | whisper_tiny_5k_ssl_hebo.yaml | `Neurips_2026/wt5k_ssl_hebo` |
| `run_raytune_wt5k_distc_hebo.sbatch` | rt_wt5k_distc | whisper_tiny_5k_distc_hebo.yaml | `Neurips_2026/wt5k_distc_hebo` |
| `run_raytune_wt5k_distpred_hebo.sbatch` | rt_wt5k_dp | whisper_tiny_5k_distpred_hebo.yaml | `Neurips_2026/wt5k_distpred_hebo` |

## Full Training Scripts (48h wall time, 8 CPUs, 64GB RAM)

### wav2vec2 — SSL v3 (scaling)
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_train_w2v2_5k_ssl_v3_best.sbatch` | w2v2_ssl_v3_best | wav2vec2_5k_ssl_v3_best.yaml | `Neurips_2026/w2v2_5k_ssl_v3_best` |
| `run_train_w2v2_25k_ssl_v3_best.sbatch` | w2v2_ssl_v3_25k | wav2vec2_5k_ssl_v3_best.yaml | `Neurips_2026/w2v2_25k_ssl_v3_best` |
| `run_train_w2v2_75k_ssl_v3_best.sbatch` | w2v2_ssl_v3_75k | wav2vec2_5k_ssl_v3_best.yaml | `Neurips_2026/w2v2_75k_ssl_v3_best` |
| `run_train_w2v2_240k_ssl_v3_best.sbatch` | w2v2_ssl_v3_240k | wav2vec2_5k_ssl_v3_best.yaml | `Neurips_2026/w2v2_240k_ssl_v3_best` |
| `run_train_w2v2_1M_ssl_v3_best.sbatch` | w2v2_ssl_v3_1M | wav2vec2_5k_ssl_v3_best.yaml | `Neurips_2026/w2v2_1M_ssl_v3_best` |

### wav2vec2 — distc (scaling)
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_train_w2v2_5k_distc_best.sbatch` | w2v2_distc_best | wav2vec2_5k_distc_best.yaml | `Neurips_2026/w2v2_5k_distc_best` |
| `run_train_w2v2_25k_distc_best.sbatch` | w2v2_distc_25k | wav2vec2_5k_distc_best.yaml | `Neurips_2026/w2v2_25k_distc_best` |
| `run_train_w2v2_75k_distc_best.sbatch` | w2v2_distc_75k | wav2vec2_5k_distc_best.yaml | `Neurips_2026/w2v2_75k_distc_best` |
| `run_train_w2v2_240k_distc_best.sbatch` | w2v2_distc_240k | wav2vec2_5k_distc_best.yaml | `Neurips_2026/w2v2_240k_distc_best` |
| `run_train_w2v2_1M_distc_best.sbatch` | w2v2_distc_1M | wav2vec2_5k_distc_best.yaml | `Neurips_2026/w2v2_1M_distc_best` |

### wav2vec2 — distpred (5K only)
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_train_w2v2_5k_distpred_best.sbatch` | w2v2_dp_best | wav2vec2_5k_distpred_best.yaml | `Neurips_2026/w2v2_5k_distpred_best` |

### whisper-small — distc v1 HPs (scaling)
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_train_ws_small_5k_ssl_best.sbatch` | ws_small_ssl_best | whisper_small_5k_ssl_best.yaml | `Neurips_2026/ws_small_5k_ssl_best` |
| `run_train_ws_small_5k_distc_best.sbatch` | ws_small_distc_best | whisper_small_5k_distc_best.yaml | `Neurips_2026/ws_small_5k_distc_best` |
| `run_train_ws_small_5k_distpred_best.sbatch` | ws_small_dp_best | whisper_small_5k_distpred_best.yaml | `Neurips_2026/ws_small_5k_distpred_best` |
| `run_train_ws_small_25k_distc_best.sbatch` | ws_small_distc_25k | whisper_small_5k_distc_best.yaml | `Neurips_2026/ws_small_25k_distc_best` |
| `run_train_ws_small_75k_distc_best.sbatch` | ws_small_distc_75k | whisper_small_5k_distc_best.yaml | `Neurips_2026/ws_small_75k_distc_best` |
| `run_train_ws_small_240k_distc_best.sbatch` | ws_small_distc_240k | whisper_small_5k_distc_best.yaml | `Neurips_2026/ws_small_240k_distc_best` |
| `run_train_ws_small_1M_distc_best.sbatch` | ws_small_distc_1M | whisper_small_5k_distc_best.yaml | `Neurips_2026/ws_small_1M_distc_best` |

### whisper-small — distc/distpred v2 HPs (better, use these)
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_train_ws_small_5k_distc_best_v2.sbatch` | ws_small_distc_v2 | whisper_small_5k_distc_best_v2.yaml | `Neurips_2026/ws_small_5k_distc_best_v2` |
| `run_train_ws_small_5k_distpred_best_v2.sbatch` | ws_small_dp_v2 | whisper_small_5k_distpred_best_v2.yaml | `Neurips_2026/ws_small_5k_distpred_best_v2` |
| `run_train_ws_small_25k_distc_best_v2.sbatch` | ws_small_distc_v2_25k | whisper_small_5k_distc_best_v2.yaml | `Neurips_2026/ws_small_25k_distc_best_v2` |

### whisper-tiny
| Script | Job Name | Config | Results Dir |
|--------|----------|--------|-------------|
| `run_train_ws_tiny_5k_ssl_best.sbatch` | ws_tiny_ssl_best | whisper_tiny_5k_ssl_best.yaml | `Neurips_2026/ws_tiny_5k_ssl_best` |

## Other Scripts

### Training (standalone / legacy)
| Script | Job Name | Purpose |
|--------|----------|---------|
| `run_w2v2_5k_distc_only.sbatch` | — | Standalone distc training (no SSL InfoNCE) |
| `run_w2v2_5k_dcdp_only.sbatch` | — | Standalone distc+distpred training |

### Embedding Extraction
| Script | Job Name | Purpose |
|--------|----------|---------|
| `run_extract_backbone_embeddings.sbatch` | — | Extract multilayer embeddings from checkpoint |
| `run_multilayer_embeddings.sbatch` | — | Extract all-layer embeddings (batch_size=16) |
| `run_extract_pretrained_embs.sbatch` | — | Extract embeddings from frozen pretrained model |
| `run_embedding_metrics.sbatch` | embedding_metrics | Compute spatial_corr/cosine/eff_rank CSVs from .npz files |
| `run_analyze_raytune_embeddings.sbatch` | analyze_w2v2_embs | Analyze embeddings across Ray Tune trials |

### Analysis & Visualization
| Script | Job Name | Purpose |
|--------|----------|---------|
| `run_cka_raytune.sbatch` | — | CKA analysis across Ray Tune trials |
| `run_cka_umap_ws_small_best.sbatch` | cka_umap_ws_small | CKA + UMAP for ws_small best models |
| `run_collapse_check.sbatch` | collapse_check | Check embedding collapse metrics across checkpoints |
| `run_umap_all_best_trials.sbatch` | — | UMAP for all best trial embeddings |
| `run_umap_from_npz.sbatch` | — | UMAP from saved .npz embedding files |
| `run_umap_ssl_v3_epochs.sbatch` | umap_ssl_v3 | UMAP across training epochs for ssl_v3 |
| `run_umap_v3_full_3d_chunks.sbatch` | umap_v3_chunks | 3D UMAP chunks for ssl_v3 |
| `run_umap_ws_small_best_ep0_9.sbatch` | umap_ws_ep0_9 | UMAP at ep0–ep9 for ws_small best |
| `run_plot_probe_embeddings.sbatch` | — | Plot probe embeddings per region |
| `run_plot_embeddings.sbatch` | plot_embs | General embedding scatter plots |
| `run_embedding_scatter_5k.sbatch` | emb_scatter_5k | 5K embedding scatter by region |
| `run_viz_3d_embeddings.sbatch` | viz_3d_embs | 3D interactive embedding visualization |
| `run_viz_raytune_best.sbatch` | viz_rt_best | Visualize best Ray Tune trial embeddings |
| `run_viz_session_fulldata.sbatch` | viz_fulldata | Full-data session atlas visualization |
| `run_viz_ssl_v3.sbatch` | viz_ssl_v3 | Session viz for ssl_v3 models |

## Key Python Scripts

| Script | Purpose |
|--------|---------|
| `run_raytune.py` | Main Ray Tune entry point (HEBO searcher, _temp_dir fix at line 147) |
| `train_ssl.py` | Full training entry point (single GPU) |
| `train_ssl_ddp.py` | Full training entry point (DDP multi-GPU) |
| `eval_whisper_region.py` | Region eval: linear/mlp/finetune/full_finetune (105-class) |
| `eval_wav2vec2_region.py` | Same as above for wav2vec2 backbone |
| `visualize_session_predictions.py` | Session atlas viz (supports --replot to skip inference) |
| `plot_hierarchy_compare.py` | Hierarchy compare: depth_topk + distance_topk metrics |
| `plot_hierarchy_accuracy.py` | Atlas accuracy colormaps (blue, Gaussian smoothed) |
| `extract_backbone_embeddings.py` | Multilayer hook extraction (structseq fix: no lazy import in no_grad) |
| `cka_raytune.py` | CKA similarity analysis across trials/modes |
| `plot_umap_pretrained.py` | 2×3 UMAP grid: whisper-base/small/wav2vec2 × 5K/25K |

## Notes

- All sbatch scripts stage compact data to `$SLURM_TMPDIR` (local SSD) for fast I/O
- RAY_TMPDIR set to `${SLURM_TMPDIR}/ray_tmp` in all Ray Tune scripts (NFS socket fix)
- `run_raytune.py` passes `_temp_dir=os.environ.get("RAY_TMPDIR", "/tmp/ray")` to `ray.init()`
- SLURM logs: `${SLURM_LOG_DIR}/{job_name}_{job_id}.out`
