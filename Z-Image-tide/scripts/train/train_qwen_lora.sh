#!/usr/bin/env bash
# ============================================================
# Qwen-Image LoRA fine-tuning  --  single / multi GPU
# ============================================================
# Usage:
#   bash scripts/train/train_qwen_lora.sh
#   bash scripts/train/train_qwen_lora.sh 1
#   bash scripts/train/train_qwen_lora.sh 2 "4,5"
#
# You can override MODEL_PATH from the environment:
#   MODEL_PATH=/path/to/Qwen-Image bash scripts/train/train_qwen_lora.sh 1
# ============================================================
set -euo pipefail

# ---------- Environment ----------
CONDA_ENV="${CONDA_ENV:-zimage}"

# ---------- Model ----------
# Default to the ModelScope-downloaded local weights. Override with MODEL_PATH=... if needed.
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/Qwen-Image}"

# ---------- Data ----------
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
METADATA_PATH="${METADATA_PATH:-data/0428uniset_v4.jsonl}"
CAPTION_FIELD="${CAPTION_FIELD:-}"                 # empty = detailed_caption -> text -> tag_prompt fallback
CAPTION_FIELD_MIX="${CAPTION_FIELD_MIX:-structural_prompt_gpt:0.65,detailed_caption_gpt:0.15,detailed_caption:0.15,tag_prompt_gpt:0.05}"
TEXT_EMBED_CACHE_DIR="${TEXT_EMBED_CACHE_DIR:-../../data/lora_cache/qwen_0428uniset_v4_text_embeddings_bf16}"

# ---------- Training hyperparameters ----------
RESOLUTION=512
BATCH_SIZE=1
TARGET_GLOBAL_BATCH=64           # match scripts/train/train_lora.sh
TOTAL_SAMPLES=1920000            # 64 x 30000 steps
LR=1e-4
LR_SCHEDULER="constant"
LR_WARMUP=500
SEED=42
MAX_SEQUENCE_LENGTH=512

# ---------- LoRA ----------
LORA_RANK=128
LORA_ALPHA=128
LORA_DROPOUT=0.0

# ---------- Precision / performance ----------
MIXED_PRECISION="bf16"
DATALOADER_WORKERS=4
GRADIENT_CHECKPOINTING=false
ENABLE_VAE_TILING=false
ENABLE_VAE_SLICING=false
FREEZE_FINAL_TEXT_LORA="${FREEZE_FINAL_TEXT_LORA:-true}"
DDP_FIND_UNUSED_PARAMETERS="${DDP_FIND_UNUSED_PARAMETERS:-false}"

# ---------- Timestep sampling ----------
WEIGHTING_SCHEME="none"          # none | logit_normal | mode | sigma_sqrt | cosmap

# ---------- Stratified sampling ----------
STRATIFIED_SAMPLING=true
SAMPLING_ALPHA=0.5
SAMPLING_MIN_COUNT=10

# ---------- Output ----------
EXP_NAME="${EXP_NAME:-qwen_image_lora_0428uniset_v4_promptmix_v1}"
OUTPUT_DIR="./outputs/${EXP_NAME}"

# ---------- Logging ----------
REPORT_TO="${REPORT_TO:-swanlab}"
EXPERIMENT_NAME="${EXP_NAME}"
TRACKER_PROJECT="qwen_image_lora"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint / validation ----------
CKPT_SAMPLES=10000
CKPT_LIMIT=3
VALIDATION_SAMPLES=10000
RESUME=""                        # "latest", empty, or a checkpoint path

VALIDATION_RESOLUTION=512
VALIDATION_INFERENCE_STEPS=50
VALIDATION_TRUE_CFG_SCALE=4.0
# ----------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"
if [ ! -f "src/zimage/__init__.py" ]; then
    echo "ERROR: current directory $(pwd) is not the Z-Image project root" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${OUTPUT_DIR}/train_${TIMESTAMP}.log"
if [ -e "${OUTPUT_DIR}/train.log" ] && [ ! -L "${OUTPUT_DIR}/train.log" ]; then
    mv "${OUTPUT_DIR}/train.log" "${OUTPUT_DIR}/train_legacy_${TIMESTAMP}.log"
fi
ln -sfn "train_${TIMESTAMP}.log" "${OUTPUT_DIR}/train.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[$(date +%F\ %T)] logging to: ${LOG_FILE}"
echo "[$(date +%F\ %T)] symlink   : ${OUTPUT_DIR}/train.log -> train_${TIMESTAMP}.log"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"
echo "Working directory: $(pwd)"

if [ -z "${1:-}" ]; then
    NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
else
    NUM_GPUS="${1}"
fi

if [ -z "${2:-}" ]; then
    GPU_LIST=$(seq -s ',' 0 $((NUM_GPUS - 1)))
else
    GPU_LIST="${2}"
fi

export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

PER_STEP_BATCH=$(( BATCH_SIZE * NUM_GPUS ))
GRAD_ACCUM=$(( (TARGET_GLOBAL_BATCH + PER_STEP_BATCH - 1) / PER_STEP_BATCH ))
if [ "${GRAD_ACCUM}" -lt 1 ]; then GRAD_ACCUM=1; fi

EFFECTIVE_BATCH=$(( PER_STEP_BATCH * GRAD_ACCUM ))
MAX_STEPS=$(( TOTAL_SAMPLES / EFFECTIVE_BATCH ))
CKPT_STEPS=$(( CKPT_SAMPLES / EFFECTIVE_BATCH ))
VALIDATION_STEPS=$(( VALIDATION_SAMPLES / EFFECTIVE_BATCH ))
if [ "${CKPT_STEPS}" -lt 1 ]; then CKPT_STEPS=1; fi
if [ "${VALIDATION_STEPS}" -lt 1 ]; then VALIDATION_STEPS=1; fi

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi

echo "=========================================="
echo " Qwen-Image LoRA Fine-tuning"
echo " GPUs         : ${NUM_GPUS} (${GPU_LIST})"
echo " env          : ${CONDA_ENV}"
echo " model        : ${MODEL_PATH}"
echo " metadata     : ${METADATA_PATH}"
echo " caption mix  : ${CAPTION_FIELD_MIX:-<disabled>}"
echo " text cache   : ${TEXT_EMBED_CACHE_DIR:-<disabled>}"
echo " exp          : ${EXP_NAME}"
echo " output       : ${OUTPUT_DIR}"
echo " batch/gpu    : ${BATCH_SIZE} x ${GRAD_ACCUM} accum"
echo " global batch : ${EFFECTIVE_BATCH} (target ${TARGET_GLOBAL_BATCH})"
echo " max_steps    : ${MAX_STEPS}"
echo " lr           : ${LR}"
echo " lora         : rank=${LORA_RANK}, alpha=${LORA_ALPHA}"
echo " mixed_prec   : ${MIXED_PRECISION}"
echo " stratified   : ${STRATIFIED_SAMPLING} (alpha=${SAMPLING_ALPHA}, min_count=${SAMPLING_MIN_COUNT})"
echo "=========================================="

OPTIONAL_ARGS=()
if [ "${GRADIENT_CHECKPOINTING}" = "true" ]; then
    OPTIONAL_ARGS+=(--gradient_checkpointing)
fi
if [ "${ENABLE_VAE_TILING}" = "true" ]; then
    OPTIONAL_ARGS+=(--enable_vae_tiling)
fi
if [ "${ENABLE_VAE_SLICING}" = "true" ]; then
    OPTIONAL_ARGS+=(--enable_vae_slicing)
fi
if [ "${DDP_FIND_UNUSED_PARAMETERS}" = "true" ]; then
    OPTIONAL_ARGS+=(--ddp_find_unused_parameters)
fi
if [ "${FREEZE_FINAL_TEXT_LORA}" = "true" ]; then
    OPTIONAL_ARGS+=(--freeze_final_text_lora)
fi
if [ "${STRATIFIED_SAMPLING}" = "true" ]; then
    OPTIONAL_ARGS+=(--stratified_sampling --sampling_alpha "${SAMPLING_ALPHA}" --sampling_min_count "${SAMPLING_MIN_COUNT}")
fi
if [ -n "${RESUME}" ]; then
    OPTIONAL_ARGS+=(--resume_from_checkpoint "${RESUME}")
fi
if [ -n "${CAPTION_FIELD}" ]; then
    OPTIONAL_ARGS+=(--caption_field "${CAPTION_FIELD}")
fi
if [ -n "${CAPTION_FIELD_MIX}" ]; then
    OPTIONAL_ARGS+=(--caption_field_mix "${CAPTION_FIELD_MIX}")
fi
if [ -n "${TEXT_EMBED_CACHE_DIR}" ]; then
    OPTIONAL_ARGS+=(--text_embed_cache_dir "${TEXT_EMBED_CACHE_DIR}")
fi

accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    ${MULTI_GPU_FLAG} \
    --mixed_precision "${MIXED_PRECISION}" \
    --dynamo_backend no \
    src_qwen_lora/train_qwen_lora.py \
        --model_path              "${MODEL_PATH}" \
        --train_data_dir          "${DATA_ROOT}" \
        --metadata_path           "${METADATA_PATH}" \
        --resolution              "${RESOLUTION}" \
        --random_flip \
        --train_batch_size        "${BATCH_SIZE}" \
        --gradient_accumulation_steps "${GRAD_ACCUM}" \
        --max_train_steps         "${MAX_STEPS}" \
        --learning_rate           "${LR}" \
        --lr_scheduler            "${LR_SCHEDULER}" \
        --lr_warmup_steps         "${LR_WARMUP}" \
        --seed                    "${SEED}" \
        --max_sequence_length     "${MAX_SEQUENCE_LENGTH}" \
        --lora_rank               "${LORA_RANK}" \
        --lora_alpha              "${LORA_ALPHA}" \
        --lora_dropout            "${LORA_DROPOUT}" \
        --mixed_precision         "${MIXED_PRECISION}" \
        --allow_tf32 \
        --weighting_scheme        "${WEIGHTING_SCHEME}" \
        --dataloader_num_workers  "${DATALOADER_WORKERS}" \
        --output_dir              "${OUTPUT_DIR}" \
        --report_to               "${REPORT_TO}" \
        --experiment_name         "${EXPERIMENT_NAME}" \
        --tracker_project_name    "${TRACKER_PROJECT}" \
        --checkpointing_steps     "${CKPT_STEPS}" \
        --checkpoints_total_limit "${CKPT_LIMIT}" \
        --validation_steps        "${VALIDATION_STEPS}" \
        --validation_resolution   "${VALIDATION_RESOLUTION}" \
        --validation_steps_inference "${VALIDATION_INFERENCE_STEPS}" \
        --validation_true_cfg_scale "${VALIDATION_TRUE_CFG_SCALE}" \
        --validate_at_start \
        "${OPTIONAL_ARGS[@]}"
