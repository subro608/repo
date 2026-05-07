# Geometry-Aware Self-Supervised Electrophysiology Representation Learning

Anonymous companion repository for a NeurIPS 2026 submission.

This repo contains the code used for the data pipeline, self-supervised
pre-training, fine-tuning, evaluation, and figure generation reported in the
paper *Geometry-Aware Self-Supervised Electrophysiology Representation
Learning*. All identifying information (usernames, file paths, institutions,
author names, W&B entities, SLURM accounts and partitions) has been replaced
with environment-variable placeholders so that the code can be inspected
without revealing author identity.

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

---

## Requirements

To install dependencies:

```bash
pip install -r requirements.txt
```

Major dependencies:

- `torch` (>= 2.0), `transformers`, `torchaudio`
- `ray[tune]`, `optuna`, `HEBO`
- `wandb`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `plotly`
- `ibllib`, `iblatlas`, `nrrd` (for IBL atlas / Allen CCF lookups)
- `h5py`, `pynwb`, `pyarrow`

The original experiments ran inside Singularity containers on an HPC cluster.
A representative container provides PyTorch 2.9 + CUDA 12.8.

### Required environment variables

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
| `EXTERNAL_DATA_DIR`| Generic external dataset root (e.g. external mouse LFP)|

The provided SLURM template reads many of these via `${VAR}` expansion.

### Data preparation

```bash
# Build the balanced session-level index from raw NWB pickles
python data/build_balanced_index.py --data-root ${DATA_DIR}/Allen

# Extract a compact dataset of 3-second LFP chunks with CCF coordinates
python data/build_compact_balanced_data.py --scale 75k --out ${DATA_DIR}/compact_atlas_75k
```

---

## Training

Self-supervised pre-training is launched per backbone × loss via a YAML config;
the *scale* (5K / 25K / 75K / 240K / 1M) is selected at runtime by pointing
`--compact_data_path` at the corresponding compact dataset (built in the data-prep
step above). The config files in `pretraining/configs/` are tagged with the scale
of the HEBO trial they were derived from but the same hyper-parameters are
re-used across scales — see `pretraining/configs/CONFIGS.md` for the full mapping.
To train a single SSL run end-to-end:

```bash
python pretraining/train_ssl_benchmarks.py \
    --backbone wav2vec2 \
    --config pretraining/configs/wav2vec2_5k_distc_best.yaml \
    --compact_data_path ${DATA_DIR}/compact_atlas_75k \
    --results_dir ${RESULTS_DIR}/Neurips_2026
```

Single-GPU / Ray-Tune-compatible variant (no DDP):

```bash
python pretraining/train.py --ddp false \
    --stage ssl --batch_size_ssl 32 --lr_ssl 1e-4 \
    --checkpoint_dir ${CKPT_DIR}/wav2vec2_75k_distc
```

Hyper-parameter search (HEBO / Optuna via Ray Tune):

```bash
python pretraining/run_raytune.py \
    --backbone wav2vec2 \
    --config pretraining/configs/wav2vec2_5k_distc_tune.yaml \
    --num_samples 100 --search_alg hebo \
    --results_dir ${RESULTS_DIR}/raytune
```

Downstream fine-tuning — Gaussian XYZ regression head (`ft_gauss`):

```bash
python finetune/finetune_xyz_gaussian.py \
    --backbone wav2vec2 \
    --config pretraining/configs/wav2vec2_5k_distc_best.yaml \
    --checkpoint ${CKPT_DIR}/wav2vec2_75k_distc/best_probe.pt \
    --output-dir ${RESULTS_DIR}/Neurips_2026/w2v2_75k_distc_best/finetune_gaussian_fullft \
    --epochs 50 --batch-size 32 --lr-head 1e-3 --lr-backbone 5e-6
```

Post-hoc spatial refinement (no training; applies `gauss_weighted` /
`gauss_wcons_line` to existing predictions):

```bash
python finetune/refine_xyz_posthoc.py \
    --predictions ${RESULTS_DIR}/.../gaussian_predictions.npz \
    --variant gauss_wcons_line
```

The full sbatch template that drives any of these on a SLURM cluster is at
`scripts/slurm_template.sbatch`.

---

## Evaluation

13-class brain-region linear probe (Allen):

```bash
python eval/eval_linear_probe.py \
    --backbone wav2vec2 \
    --config pretraining/configs/wav2vec2_5k_distc_best.yaml \
    --checkpoint ${CKPT_DIR}/wav2vec2_75k_distc/best_probe.pt \
    --output_dir ${RESULTS_DIR}/Neurips_2026/eval/w2v2_75k_distc \
    --mode linear --probe_epochs 100
```

Depth-wise balanced accuracy (post-hoc Gaussian → Allen CCF lookup):

```bash
python eval/eval_ft_gauss_depth_bal_acc.py \
    --predictions ${RESULTS_DIR}/.../gaussian_predictions.npz \
    --output-dir ${RESULTS_DIR}/Neurips_2026/eval_depth_balacc \
    --tag w2v2_75k_distc
```

Radius-ball top-k bal-acc (cKDTree-based):

```bash
python eval/radius_balacc.py \
    --predictions ${RESULTS_DIR}/.../gaussian_predictions.npz \
    --radii 10,25,50,100,250,500,1000
```

Cross-dataset XYZ transfer (Allen ↔ IBL):

```bash
python eval/cross_dataset_xyz.py \
    --src-dataset Allen --tgt-dataset IBL \
    --checkpoint ${CKPT_DIR}/.../best_probe.pt
```

Embedding extraction utilities (`extract_backbone_embeddings.py`,
`extract_ft_gauss_embeddings.py`) write the `.npz` files consumed by the
analysis / figure scripts.

---

## Pre-trained Models

> **TODO** — Anonymous links to pre-trained SSL checkpoints + fine-tuned
> heads will be added prior to camera-ready. Each entry will list the YAML
> config used to train it, the SSL scale (5K / 25K / 75K / 240K / 1M), the
> SSL objective (CCFDistc / ChanDistc / MaskPred), and the post-hoc variant
> used to produce the headline number.

Expected layout of the public release:

```
checkpoints/
  w2v2_75k_distc_best/
    backbone.pt
    finetune_gaussian/best_probe.pt
    finetune_gaussian_fullft/best_probe.pt
    finetune_gaussian_frozen/best_probe.pt
  w2v2_240k_quantizer_best_v3/...
  w2v2_1M_distc_best/...
  ws_small_*/... data2vec_*/...
  ibl_75k_joint_pathB_lambda3/finetune_best_valmse.pt
```

All checkpoints will be released under the same MIT license as the code (see
`LICENSE`).

---

## Results

The full numerical tables (Allen 116-class voxel-distance, IBL 309-class
fold-LR, NeuroNexus 5-class, monkey 7-class, cross-species transfer, scaling
laws across 5 SSL scales × 3 objectives × 3 freeze modes) are reported in
the main text and supplementary of the paper.

> **TODO** — A condensed reproduction table mapping each headline number to
> its exact `python …` command will be added once the pre-trained-models
> release links are available. Until then, every reported number can be
> regenerated from the eval commands above plus the figure scripts in
> `analysis/` (see "Reproducing key figures" below).

---

## Pipeline overview

1. **Data**:
   `data/build_balanced_index.py` -> `data/build_compact_balanced_data.py`
   produces a compact dataset of 3-second LFP chunks with CCF coordinates.

2. **Pre-training**:
   `pretraining/train.py` (single GPU) and
   `pretraining/train_ssl_benchmarks.py` (multi-backbone benchmark loop) train
   the SSL objective. The HEBO / Optuna HP search is launched by
   `pretraining/run_raytune.py`, which wraps the training primitives in a
   Ray Tune trainable; YAML configs for every backbone x loss x scale
   combination live in `pretraining/configs/`.

3. **Fine-tuning**:
   `finetune/linear_probe.py` for 13-class brain-region classification.
   `finetune/finetune_xyz_gaussian.py` for the Gaussian XYZ regression head
   (`ft_gauss`). For the IBL flagship Path B joint trainer (MaskPred +
   ChanDistc with `--lambda_xyz`), see `finetune/train_xyz_finetune.py`.
   Post-hoc spatial refinement (`gauss_weighted`, `gauss_wcons_line`,
   `gauss_wcons_depth_regr`) in `finetune/refine_xyz_posthoc.py`; the
   learned-MLP refiner is `finetune/eval_refine_xyz.py`; final RMSE
   reduction is `finetune/compute_ft_gauss_posthoc_rmse.py`.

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

---

## Contributing

This repository accompanies an anonymous NeurIPS submission and is provided
for review purposes only. External contributions are not accepted at this
stage. After acceptance, the repository will move to its non-anonymous home
with contribution guidelines.

The code is released under the MIT License (see `LICENSE`).

---

## Notes

- W&B logging is on by default. Set `WANDB_MODE=offline` to disable, or
  log in with your own entity via `wandb login`.
- AMP is disabled by default in the SSL loop; large contrastive losses
  occasionally produce NaNs under mixed precision.
- Pretrained Wav2Vec2 initialization is required; random init causes
  representation collapse in our setting.
