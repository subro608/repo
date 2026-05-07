#!/bin/bash
#SBATCH --job-name=ft_classify
#SBATCH --output=/scratch/%u/slurm_logs/ft_classify_%j.out
#SBATCH --error=/scratch/%u/slurm_logs/ft_classify_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --gres=gpu:h200:1

set -euo pipefail

# ============================================================
# Fine-Tuning: Wav2Vec2 Brain Region Classification (13 classes)
# ============================================================
# Supports linear probing (frozen encoder) and full fine-tuning.
# Set FT_MODE=linear_probe or FT_MODE=full_finetune via env var.
# ============================================================

# ----------------------------
# Container setup
# ----------------------------
CONTAINERS_DIR="/scratch/${USER}/containers"
IMAGE="${CONTAINERS_DIR}/w2v2_cuda_cu128_ray.sif"

# ----------------------------
# Paths
# ----------------------------
REPO_ROOT="/scratch/${USER}/LFP2Vec/repo"
TRAIN_SCRIPT="${REPO_ROOT}/script/run_finetune_classification.py"

LOGDIR="/scratch/${USER}/slurm_logs"
mkdir -p "${LOGDIR}"

# Compact balanced data (session-level splits with coordinates)
COMPACT_DATA_DIR="${REPO_ROOT}/blind_localization/data/compact_balanced_session_level"

# SSL pre-trained checkpoint (from full SSL training job 2045226, trial bae49661 HPs)
SSL_CHECKPOINT="${SSL_CHECKPOINT:-/scratch/${USER}/checkpoints/ssl_full_constant_2026-02-13_2045226/best_model}"

# Checkpoint directory (unique per job)
DATE_STR=$(date +%Y-%m-%d)
FT_MODE="${FT_MODE:-linear_probe}"
CHECKPOINT_DIR="/scratch/${USER}/checkpoints/finetune_${FT_MODE}_${DATE_STR}_${SLURM_JOB_ID}"
mkdir -p "${CHECKPOINT_DIR}"

# ----------------------------
# Stage compact data to local SSD
# ----------------------------
LOCAL_DATA="${SLURM_TMPDIR}/compact_balanced_session_level"
mkdir -p "${LOCAL_DATA}"

echo "===== LOCAL STAGING ====="
echo "Copying compact data from network storage to node-local SSD..."
echo "Source: ${COMPACT_DATA_DIR}"
echo "Destination: ${LOCAL_DATA}"

if [[ -d "${COMPACT_DATA_DIR}/train" ]]; then
    rsync -a --progress "${COMPACT_DATA_DIR}/" "${LOCAL_DATA}/"
    echo "Staging complete."
    echo "Contents of ${LOCAL_DATA}:"
    ls -lh "${LOCAL_DATA}"
    du -sh "${LOCAL_DATA}"
else
    echo "ERROR: Compact data not found at ${COMPACT_DATA_DIR}"
    echo "Run build_compact_data.sbatch first!"
    exit 1
fi
echo "========================="

# ----------------------------
# Environment variables
# ----------------------------
export PYTHONPATH="${PYTHONPATH:-}:${REPO_ROOT}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export TORCH_SHOW_CPP_STACKTRACES=1
export TOKENIZERS_PARALLELISM=false

# Prevent BLAS/OMP oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# HuggingFace cache
export HF_HUB_DISABLE_XET=1
export HF_HOME="/scratch/${USER}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}"

# WandB configuration
export WANDB_PROJECT="${WANDB_PROJECT:-lfp2vec_training}"
export WANDB_ENTITY="${WANDB_ENTITY:-${WANDB_ENTITY}}"
export WANDB_DIR="${WANDB_DIR:-/scratch/${USER}/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-/scratch/${USER}/wandb_cache}"
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}"

# ----------------------------
# Training configuration (override via env vars)
# ----------------------------
FT_EPOCHS="${FT_EPOCHS:-}"
FT_LR="${FT_LR:-}"
FT_ENCODER_LR="${FT_ENCODER_LR:-}"
FT_BATCH_SIZE="${FT_BATCH_SIZE:-256}"
FT_PATIENCE="${FT_PATIENCE:-}"
FT_WARMUP_EPOCHS="${FT_WARMUP_EPOCHS:-}"
FT_CLASS_WEIGHTS="${FT_CLASS_WEIGHTS:-false}"
FT_ZSCORE="${FT_ZSCORE:-false}"
FT_PCA_EVERY="${FT_PCA_EVERY:-10}"
FT_NO_SSL="${FT_NO_SSL:-false}"
FT_UNFREEZE_ALL="${FT_UNFREEZE_ALL:-false}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-ft_${FT_MODE}}"

# ----------------------------
# Safety checks
# ----------------------------
echo "===== ENVIRONMENT CHECK ====="
echo "Node: $(hostname)"
echo "JobID: ${SLURM_JOB_ID:-}"
echo "IMAGE: ${IMAGE}"
nvidia-smi || true
echo "============================="

if [[ ! -f "${IMAGE}" ]]; then
  echo "ERROR: Container image not found: ${IMAGE}"
  exit 1
fi
if [[ ! -d "${REPO_ROOT}" ]]; then
  echo "ERROR: REPO_ROOT not found: ${REPO_ROOT}"
  exit 1
fi
if [[ ! -f "${TRAIN_SCRIPT}" ]]; then
  echo "ERROR: Training script not found: ${TRAIN_SCRIPT}"
  exit 1
fi
if [[ "${FT_NO_SSL}" != "true" ]] && [[ "${FT_MODE}" != "supervised_baseline" ]] && [[ ! -d "${SSL_CHECKPOINT}" ]]; then
  echo "ERROR: SSL checkpoint not found: ${SSL_CHECKPOINT}"
  exit 1
fi

echo "===== TRAINING CONFIG ====="
echo "GPU: 1x H200 (144GB VRAM)"
echo "RAM: 24GB"
echo "CPUs: 16"
echo ""
echo "--- Mode ---"
echo "Mode: ${FT_MODE}"
echo ""
echo "--- Data ---"
echo "Compact data (local): ${LOCAL_DATA}"
echo "SSL checkpoint: ${SSL_CHECKPOINT}"
echo ""
echo "--- Training ---"
echo "Epochs: ${FT_EPOCHS:-default}"
echo "Learning rate: ${FT_LR:-default}"
echo "Encoder LR: ${FT_ENCODER_LR:-default}"
echo "Batch size: ${FT_BATCH_SIZE}"
echo "Patience: ${FT_PATIENCE:-default}"
echo "Warmup epochs: ${FT_WARMUP_EPOCHS:-default}"
echo "Class weights: ${FT_CLASS_WEIGHTS}"
echo "Z-score: ${FT_ZSCORE}"
echo "PCA every: ${FT_PCA_EVERY} epochs"
echo ""
echo "--- Output ---"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "W&B run name: ${WANDB_RUN_NAME}"
echo "============================"

# ----------------------------
# Build command arguments
# ----------------------------
CMD_ARGS=(
  --mode "${FT_MODE}"
  --compact-data "${LOCAL_DATA}"
  --batch-size "${FT_BATCH_SIZE}"
  --pca-every "${FT_PCA_EVERY}"
  --checkpoint-dir "${CHECKPOINT_DIR}"
  --wandb-run-name "${WANDB_RUN_NAME}"
)

# SSL checkpoint or baseline mode
# supervised_baseline mode implies --no-ssl
if [[ "${FT_MODE}" == "supervised_baseline" ]] || [[ "${FT_NO_SSL}" == "true" ]]; then
  CMD_ARGS+=(--no-ssl)
else
  CMD_ARGS+=(--ssl-checkpoint "${SSL_CHECKPOINT}")
fi

# Unfreeze all parameters (CNN + all transformer + head)
if [[ "${FT_UNFREEZE_ALL}" == "true" ]]; then
  CMD_ARGS+=(--unfreeze-all)
fi

# Add optional arguments only if set
if [[ -n "${FT_EPOCHS}" ]]; then
  CMD_ARGS+=(--epochs "${FT_EPOCHS}")
fi
if [[ -n "${FT_LR}" ]]; then
  CMD_ARGS+=(--lr "${FT_LR}")
fi
if [[ -n "${FT_ENCODER_LR}" ]]; then
  CMD_ARGS+=(--encoder-lr "${FT_ENCODER_LR}")
fi
if [[ -n "${FT_PATIENCE}" ]]; then
  CMD_ARGS+=(--patience "${FT_PATIENCE}")
fi
if [[ -n "${FT_WARMUP_EPOCHS}" ]]; then
  CMD_ARGS+=(--warmup-epochs "${FT_WARMUP_EPOCHS}")
fi
if [[ "${FT_CLASS_WEIGHTS}" == "true" ]]; then
  CMD_ARGS+=(--class-weights)
fi
if [[ "${FT_ZSCORE}" == "true" ]]; then
  CMD_ARGS+=(--zscore)
fi

# ----------------------------
# Bind mounts
# ----------------------------
BIND_ARGS=(
  --bind "/scratch/${USER}:/scratch/${USER}"
  --bind "${REPO_ROOT}:${REPO_ROOT}"
)

# Add SLURM_TMPDIR bind if available
if [[ -n "${SLURM_TMPDIR:-}" ]]; then
  BIND_ARGS+=(--bind "${SLURM_TMPDIR}:${SLURM_TMPDIR}")
fi

# ----------------------------
# Launch training inside Singularity container
# ----------------------------
set -x
singularity exec --nv \
  --home "/scratch/${USER}" \
  "${BIND_ARGS[@]}" \
  --env "USER=${USER},PYTHONPATH=${PYTHONPATH},HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET},HF_HOME=${HF_HOME},HF_DATASETS_CACHE=${HF_DATASETS_CACHE},WANDB_DIR=${WANDB_DIR},WANDB_CACHE_DIR=${WANDB_CACHE_DIR},WANDB_PROJECT=${WANDB_PROJECT},WANDB_ENTITY=${WANDB_ENTITY},TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM},REPO_ROOT=${REPO_ROOT}" \
  "${IMAGE}" \
  python3 "${TRAIN_SCRIPT}" "${CMD_ARGS[@]}"
set +x

echo ""
echo "===== TRAINING COMPLETE ====="
echo "Mode: ${FT_MODE}"
echo "Checkpoints saved to: ${CHECKPOINT_DIR}"
echo "SLURM logs: ${LOGDIR}/ft_classify_${SLURM_JOB_ID}.{out,err}"
echo "W&B: project=${WANDB_PROJECT}, run=${WANDB_RUN_NAME}"
echo "============================="
