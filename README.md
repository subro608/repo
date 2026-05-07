# LFP2Vec — Self-Supervised Brain-Region Decoding from Local Field Potentials

Anonymous companion repository for a NeurIPS 2026 submission.

This repo contains the code used for the data pipeline, self-supervised pre-training,
fine-tuning, evaluation, and figure generation reported in the paper. All identifying
information (usernames, file paths, institutions, author names, W&B entities,
SLURM accounts and partitions) has been replaced with environment-variable
placeholders so that the code can be inspected without revealing author identity.

The ML/algorithmic content is unchanged.

---

## Repository layout

```
data/             Build balanced indices and compact atlas datasets from
                  raw NWB session pickles, plus the lazy-loading dataset class.

pretraining/      Wav2Vec2 / Whisper / Data2Vec backbone code, SSL training
                  loop (single-GPU and multi-GPU DDP), Ray Tune HEBO/Optuna
                  hyper-parameter search, and YAML configs for every backbone
                  × loss × scale combination used in the paper.

finetune/         Linear-probe fine-tuning, Gaussian XYZ regression head
                  (ft_gauss), post-hoc spatial refinement (gauss_weighted,
                  gauss_wcons_line, gauss_wcons_depth_regr) and the voxelizer
                  Bayesian probe family (regression / EBM / NSF / diffusion /
                  hybrid_bayesian).

eval/             Linear-probe / depth bal-acc / radius bal-acc evaluations,
                  embedding extraction, and cross-dataset XYZ transfer.

cross_species/    Zero-shot transfer to monkey, NeuroNexus, and an external
                  mouse HPC/RSC NeuroPixels dataset, plus joint Allen-IBL
                  embedding alignment.

analysis/         Figure-generation scripts. See analysis/FIGURES.md for the
                  mapping from script -> NeurIPS figure panel.

scripts/          A generic SLURM submission template (slurm_template.sbatch).
                  The original paper used several hundred specialized sbatch
                  files; we ship one parameterized template here.
```

## Dependencies

See `requirements.txt`. The major dependencies are:

- `torch` (>= 2.0), `transformers`, `torchaudio`
- `ray[tune]`, `optuna`, `HEBO`
- `wandb`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `plotly`
- `ibllib`, `iblatlas`, `nrrd` (for IBL atlas / Allen CCF lookups)
- `h5py`, `pynwb`, `pyarrow`

The original experiments ran inside Singularity containers on an HPC cluster.
A representative container provides PyTorch 2.9 + CUDA 12.8.

## Required environment variables

The code expects the following env vars to be set before running anything:

| Variable           | Meaning                                               |
|--------------------|-------------------------------------------------------|
| `WORKSPACE`        | Workspace root (replaces the original /scratch/<user>)|
| `REPO_ROOT`        | Path where this repo is checked out                    |
| `DATA_DIR`         | Raw and processed datasets                             |
| `RESULTS_DIR`      | Ray Tune / training run outputs                        |
| `CKPT_DIR`         | Saved SSL / fine-tune checkpoints                      |
| `SLURM_LOG_DIR`    | SLURM .out / .err log directory                        |
| `WANDB_DIR`        | W&B run directory                                      |
| `WANDB_CACHE`      | W&B cache directory                                    |
| `WANDB_ENTITY`     | W&B entity (set via `wandb login`)                     |
| `CONDA_ENVS`       | Conda environments root (optional)                     |
| `CONTAINER_DIR`    | Singularity container directory (optional)             |
| `SLURM_ACCOUNT`    | SLURM account                                          |
| `SLURM_PARTITION`  | SLURM partition / queue                                |
| `RIVAL_DIR`        | Path to rival baselines workspace (ViT, AnyNet, ...)   |
| `IBL_DIR`          | Path to IBL data + checkpoints                         |
| `MONKEY_DIR`       | Path to monkey LFP recordings                          |
| `MISHI_DIR`        | Path to external mouse HPC/RSC dataset                 |
| `EXTERNAL_DATA_DIR`| Generic external dataset root                          |

The provided SLURM template reads many of these via `${VAR}` expansion.

## Pipeline overview

1. **Data**:
   `data/build_balanced_index.py` -> `data/build_compact_balanced_data.py`
   produces a compact dataset of 3-second LFP chunks with CCF coordinates.

2. **Pre-training**:
   `pretraining/train.py` (single GPU) /
   `pretraining/run_ssl_full_training_multigpu.py` (DDP) trains the SSL
   objective. `pretraining/train_raytune.py` runs the HEBO/Optuna HP search.
   YAML configs live in `pretraining/configs/`.

3. **Fine-tuning**:
   `finetune/linear_probe.py` for 13-class brain-region classification.
   `finetune/finetune_xyz_gaussian.py` for the Gaussian XYZ regression head
   (`ft_gauss`). Post-hoc refinement in `finetune/eval_refine_xyz.py` and
   `finetune/compute_ft_gauss_posthoc_rmse.py`.

4. **Evaluation**:
   - `eval/eval_linear_probe.py` and `eval/eval_ft_gauss_depth_bal_acc.py`
     produce the per-depth balanced-accuracy numbers.
   - `eval/radius_balacc.py` computes top-k within-radius balanced accuracy.
   - `eval/cross_dataset_xyz.py` runs Allen<->IBL ft_gauss transfer.

5. **Cross-species transfer**:
   See `cross_species/monkey_embed_probe.py`,
   `cross_species/nn_zeroshot_xyz_atlas.py`, and the IBL/external-mouse
   inference scripts.

6. **Figures**:
   See `analysis/FIGURES.md` for the mapping. All plotting scripts read
   prediction `.npz` files written by the eval stage.

## Reproducing key figures

After evaluation has produced the prediction `.npz` files under
`${RESULTS_DIR}/Neurips_2026/`, the figures can be regenerated with:

```bash
# Fig 2 panels (Allen 75 K)
python analysis/fig2_per_region_rmse_scatter.py
python analysis/fig2_per_region_recall.py
python analysis/fig2_per_region_roc_voxel.py

# Fig 3 (depth-parametric confusion)
python analysis/fig3_depth5_confusion.py

# IBL panels
python analysis/ibl_per_region_panel.py
python analysis/ibl_per_region_rmse_scatter.py
# ...
```

## Notes

- W&B logging is on by default. Set `WANDB_MODE=offline` to disable, or
  log in with your own entity via `wandb login`.
- AMP is disabled by default in the SSL loop; large contrastive losses
  occasionally produce NaNs under mixed precision.
- Pretrained Wav2Vec2 initialization is required; random init causes
  representation collapse in our setting.
