#!/usr/bin/env bash
# ============================================================
# Z-Image fluorescence pair training
#
# Architecture:
#   one frozen 30-layer base
#   + explicit LoRA_A / LoRA_B
#   + two activation streams
#   + bidirectional pre-softmax I->T attention sharing
#   + bidirectional Pair-TAN
#
# Metadata defaults to:
#   image_a = truth
#   image_b = detection
# Both branches have equal loss weight and model capacity.
#
# Usage:
#   bash scripts/train/train_pair_fluorescence_classtag.sh
#   bash scripts/train/train_pair_fluorescence_classtag.sh 4
#   bash scripts/train/train_pair_fluorescence_classtag.sh 4 "0,1,2,3"
#
# Quick checks:
#   DATA_DRY_RUN=true bash scripts/train/train_pair_fluorescence_classtag.sh 1
#   MAX_TRAIN_STEPS=10 REPORT_TO=none \
#     bash scripts/train/train_pair_fluorescence_classtag.sh 1
#
# Disable merging the existing single-image fluorescence LoRA:
#   PRETRAINED_IMAGE_LORA="" bash ...
# ============================================================
set -euo pipefail

# ---------- Environment ----------
CONDA_ENV="${CONDA_ENV:-zimage}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-36667}"

# ---------- Base model ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"

# ---------- Pair data ----------
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/chenjiatian/data}"
METADATA_PATH="${METADATA_PATH:-/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/data_info/0730fluorescence_pairs.jsonl}"
CAPTION_FIELD="${CAPTION_FIELD:-class_tag}"
IMAGE_A_FIELD="${IMAGE_A_FIELD:-image_a}"  # truth
IMAGE_B_FIELD="${IMAGE_B_FIELD:-image_b}"  # detection

# ---------- Training ----------
RESOLUTION="${RESOLUTION:-512}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
# A raw constant 1e-4 diverged on a 24GB RTX 4090, but the prior TIDE
# 500-step warmup kept the same peak LR finite through step 650. Keep the
# post-warmup rate constant by default; set LR_SCHEDULER=linear to reproduce
# the original TIDE decay over the full training horizon.
LR="${LR:-1e-4}"
LR_SCHEDULER="${LR_SCHEDULER:-constant_with_warmup}"
LR_WARMUP="${LR_WARMUP:-500}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
SEED="${SEED:-42}"
LOSS_WEIGHT_A="${LOSS_WEIGHT_A:-1.0}"
LOSS_WEIGHT_B="${LOSS_WEIGHT_B:-1.0}"

# ---------- Pair LoRA ----------
# Pair branches have equal status, so both use the prior TIDE auxiliary-branch
# rank instead of assigning an image/condition-specific capacity.
LORA_RANK="${LORA_RANK:-64}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"

# ---------- Pair-TAN ----------
TAN_TARGET_IDS="${TAN_TARGET_IDS:-0 3 6 9 12 15 18 21 24 27}"
TAN_HIDDEN_DIM="${TAN_HIDDEN_DIM:-256}"
TAN_KERNEL_SIZE="${TAN_KERNEL_SIZE:-1}"
I2T_ATTENTION_SHARING="${I2T_ATTENTION_SHARING:-true}"

# ---------- Precision / memory ----------
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-4}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"
USE_8BIT_ADAM="${USE_8BIT_ADAM:-true}"

# ---------- Synchronized augmentation ----------
NATIVE_CROP="${NATIVE_CROP:-true}"
CENTER_CROP="${CENTER_CROP:-false}"
RANDOM_HORIZONTAL_FLIP="${RANDOM_HORIZONTAL_FLIP:-true}"
RANDOM_VERTICAL_FLIP="${RANDOM_VERTICAL_FLIP:-true}"
# false is the safe default: registration errors should fail loudly.
ALLOW_RESIZE_MISMATCH="${ALLOW_RESIZE_MISMATCH:-false}"

# ---------- Prompt cache ----------
PROPORTION_EMPTY_PROMPTS="${PROPORTION_EMPTY_PROMPTS:-0.1}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
TEXT_ENCODE_BATCH_SIZE="${TEXT_ENCODE_BATCH_SIZE:-8}"
REBUILD_PROMPT_CACHE="${REBUILD_PROMPT_CACHE:-false}"

# ---------- Noise ----------
PYRAMID_NOISE="${PYRAMID_NOISE:-false}"
NOISE_OFFSET="${NOISE_OFFSET:-0.0}"

# ---------- Output / tracking ----------
EXP_NAME="${EXP_NAME:-pair_zimage_fluorescence_classtag_v1}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/${EXP_NAME}}"
REPORT_TO="${REPORT_TO:-swanlab}"
TRACKER_PROJECT="${TRACKER_PROJECT:-z_image_pair}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${EXP_NAME}}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_MODE
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_SAMPLES="${CKPT_SAMPLES:-10000}"
# CKPT_STEPS_OVERRIDE is preferred; CKPT_STEPS remains a compatible alias.
CKPT_STEPS_OVERRIDE="${CKPT_STEPS_OVERRIDE:-${CKPT_STEPS:-}}"
CKPT_LIMIT="${CKPT_LIMIT:-3}"
RESUME="${RESUME:-}"

# ---------- Diagnostics ----------
DATA_DRY_RUN="${DATA_DRY_RUN:-false}"
SKIP_FINAL_SAVE="${SKIP_FINAL_SAVE:-false}"
STOP_AFTER_STEPS="${STOP_AFTER_STEPS:-}"

# ---------- Project root ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"
if [ ! -f "src/zimage/__init__.py" ] || [ ! -f "src_pair/train_pair.py" ]; then
    echo "ERROR: ${PROJECT_DIR} is not a complete Z-Image pair workspace." >&2
    exit 1
fi

# Use the completed single-image fluorescence adapter as the shared domain
# initialization. Parameter expansion without ':' lets an explicitly empty
# value disable the merge.
PRETRAINED_IMAGE_LORA="${PRETRAINED_IMAGE_LORA-${PROJECT_DIR}/outputs/lora_zimage_fluorescence_classtag_v1/lora_adapter}"
PROMPT_EMBEDDING_CACHE_DIR="${PROMPT_EMBEDDING_CACHE_DIR-${PROJECT_DIR}/text_embedding_cache/zimage_fluorescence_pairs}"

# ---------- Early validation ----------
if [ ! -d "${MODEL_PATH}" ]; then
    echo "ERROR: base model not found: ${MODEL_PATH}" >&2
    exit 1
fi
if [ ! -f "${METADATA_PATH}" ]; then
    echo "ERROR: pair metadata not found: ${METADATA_PATH}" >&2
    exit 1
fi
if [ ! -d "${DATA_ROOT}" ]; then
    echo "ERROR: pair DATA_ROOT not found: ${DATA_ROOT}" >&2
    exit 1
fi
if [ -n "${PRETRAINED_IMAGE_LORA}" ]; then
    if [ ! -f "${PRETRAINED_IMAGE_LORA}/adapter_config.json" ] && \
       [ ! -f "${PRETRAINED_IMAGE_LORA}/lora_adapter/adapter_config.json" ]; then
        echo "ERROR: PEFT adapter_config.json not found under: ${PRETRAINED_IMAGE_LORA}" >&2
        exit 1
    fi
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

# ---------- Conda ----------
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "/instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}"
echo "Python: $(which python)"
echo "Project: ${PROJECT_DIR}"

# Data-only dry-run deliberately avoids Accelerate/GPU/model loading.
if [ "${DATA_DRY_RUN}" = "true" ]; then
    python src_pair/train_pair.py \
        --model_path "${MODEL_PATH}" \
        --train_data_dir "${DATA_ROOT}" \
        --metadata_path "${METADATA_PATH}" \
        --caption_field "${CAPTION_FIELD}" \
        --image_a_field "${IMAGE_A_FIELD}" \
        --image_b_field "${IMAGE_B_FIELD}" \
        --resolution "${RESOLUTION}" \
        --data_dry_run \
        $([ "${NATIVE_CROP}" = "true" ] && echo "--native_crop") \
        $([ "${CENTER_CROP}" = "true" ] && echo "--center_crop") \
        $([ "${RANDOM_HORIZONTAL_FLIP}" = "true" ] && echo "--random_horizontal_flip") \
        $([ "${RANDOM_VERTICAL_FLIP}" = "true" ] && echo "--random_vertical_flip") \
        $([ "${ALLOW_RESIZE_MISMATCH}" = "true" ] && echo "--allow_resize_mismatch")
    exit 0
fi

# ---------- GPU selection ----------
if [ -z "${1:-}" ]; then
    NUM_GPUS="$(python -c 'import torch; print(torch.cuda.device_count())')"
else
    NUM_GPUS="${1}"
fi
if [ "${NUM_GPUS}" -le 0 ]; then
    echo "ERROR: no CUDA GPUs were requested or detected." >&2
    exit 1
fi
if [ -z "${2:-}" ]; then
    GPU_LIST="$(seq -s ',' 0 $((NUM_GPUS - 1)))"
else
    GPU_LIST="${2}"
fi
AVAILABLE_GPUS="$(python -c 'import torch; print(torch.cuda.device_count())')"
if [ "${NUM_GPUS}" -gt "${AVAILABLE_GPUS}" ]; then
    echo "ERROR: requested ${NUM_GPUS} GPUs, but only ${AVAILABLE_GPUS} are visible." >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# This launcher uses Accelerate/DDP, not DeepSpeed. Avoid DeepSpeed's optional
# nvcc detection from breaking accelerator.save_state on runtime-only hosts.
export DS_IGNORE_CUDA_DETECTION="${DS_IGNORE_CUDA_DETECTION:-1}"

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_ARGS=(--multi_gpu)
else
    MULTI_GPU_ARGS=()
fi

read -r -a TAN_TARGET_ID_ARRAY <<< "${TAN_TARGET_IDS}"
OPTIONAL_ARGS=()
if [ -n "${PRETRAINED_IMAGE_LORA}" ]; then
    OPTIONAL_ARGS+=(--pretrained_image_lora "${PRETRAINED_IMAGE_LORA}")
fi
if [ "${GRADIENT_CHECKPOINTING}" = "true" ]; then
    OPTIONAL_ARGS+=(--gradient_checkpointing)
fi
if [ "${USE_8BIT_ADAM}" = "true" ]; then
    OPTIONAL_ARGS+=(--use_8bit_adam)
fi
if [ "${I2T_ATTENTION_SHARING}" != "true" ]; then
    OPTIONAL_ARGS+=(--disable_i2t_attention_sharing)
fi
if [ "${NATIVE_CROP}" = "true" ]; then
    OPTIONAL_ARGS+=(--native_crop)
fi
if [ "${CENTER_CROP}" = "true" ]; then
    OPTIONAL_ARGS+=(--center_crop)
fi
if [ "${RANDOM_HORIZONTAL_FLIP}" = "true" ]; then
    OPTIONAL_ARGS+=(--random_horizontal_flip)
fi
if [ "${RANDOM_VERTICAL_FLIP}" = "true" ]; then
    OPTIONAL_ARGS+=(--random_vertical_flip)
fi
if [ "${ALLOW_RESIZE_MISMATCH}" = "true" ]; then
    OPTIONAL_ARGS+=(--allow_resize_mismatch)
fi
if [ "${REBUILD_PROMPT_CACHE}" = "true" ]; then
    OPTIONAL_ARGS+=(--rebuild_prompt_embedding_cache)
fi
if [ "${PYRAMID_NOISE}" = "true" ]; then
    OPTIONAL_ARGS+=(--pyramid_noise)
fi
if [ -n "${RESUME}" ]; then
    OPTIONAL_ARGS+=(--resume_from_checkpoint "${RESUME}")
fi
if [ "${SKIP_FINAL_SAVE}" = "true" ]; then
    OPTIONAL_ARGS+=(--skip_final_save)
fi
if [ -n "${STOP_AFTER_STEPS}" ]; then
    OPTIONAL_ARGS+=(--stop_after_steps "${STOP_AFTER_STEPS}")
fi

EFFECTIVE_BATCH=$((BATCH_SIZE * NUM_GPUS * GRAD_ACCUM))
CKPT_STEPS=$((CKPT_SAMPLES / EFFECTIVE_BATCH))
if [ -n "${CKPT_STEPS_OVERRIDE}" ]; then
    CKPT_STEPS="${CKPT_STEPS_OVERRIDE}"
fi
if [ "${MAX_TRAIN_STEPS}" -lt 1 ]; then MAX_TRAIN_STEPS=1; fi
if [ "${CKPT_STEPS}" -lt 1 ]; then CKPT_STEPS=1; fi

PAIR_COUNT="$(grep -c '[^[:space:]]' "${METADATA_PATH}")"
echo "============================================================"
echo " Shared-base Z-Image fluorescence pair training"
echo " GPUs              : ${NUM_GPUS} (${GPU_LIST})"
echo " pairs             : ${PAIR_COUNT}"
echo " A / B             : ${IMAGE_A_FIELD} / ${IMAGE_B_FIELD}"
echo " caption           : ${CAPTION_FIELD}"
echo " base              : ${MODEL_PATH}"
echo " merged image LoRA : ${PRETRAINED_IMAGE_LORA:-disabled}"
echo " output            : ${OUTPUT_DIR}"
echo " resolution/crop   : ${RESOLUTION} / native=${NATIVE_CROP}"
echo " effective batch   : ${EFFECTIVE_BATCH}"
echo " steps / LR        : ${MAX_TRAIN_STEPS} / ${LR}"
echo " scheduler/warmup  : ${LR_SCHEDULER} / ${LR_WARMUP}"
echo " max grad norm     : ${MAX_GRAD_NORM}"
echo " Pair LoRA         : rank=${LORA_RANK}, alpha=${LORA_ALPHA}"
echo " Pair-TAN          : hidden=${TAN_HIDDEN_DIM}, layers=${TAN_TARGET_IDS}"
echo " bidirectional I2T : ${I2T_ATTENTION_SHARING}"
echo " loss A/B          : ${LOSS_WEIGHT_A} / ${LOSS_WEIGHT_B}"
echo " grad checkpoint   : ${GRADIENT_CHECKPOINTING}"
echo " 8-bit Adam        : ${USE_8BIT_ADAM}"
echo " precision         : ${MIXED_PRECISION}"
echo " checkpoint        : every ${CKPT_STEPS} steps (~${CKPT_SAMPLES} samples)"
echo "============================================================"
echo "NOTE: base weights are stored once, but each layer still runs twice."

accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    --main_process_port "${MAIN_PROCESS_PORT}" \
    "${MULTI_GPU_ARGS[@]}" \
    --mixed_precision "${MIXED_PRECISION}" \
    --dynamo_backend no \
    src_pair/train_pair.py \
        --model_path "${MODEL_PATH}" \
        --train_data_dir "${DATA_ROOT}" \
        --metadata_path "${METADATA_PATH}" \
        --caption_field "${CAPTION_FIELD}" \
        --image_a_field "${IMAGE_A_FIELD}" \
        --image_b_field "${IMAGE_B_FIELD}" \
        --resolution "${RESOLUTION}" \
        --prompt_embedding_cache_dir "${PROMPT_EMBEDDING_CACHE_DIR}" \
        --max_sequence_length "${MAX_SEQUENCE_LENGTH}" \
        --text_encode_batch_size "${TEXT_ENCODE_BATCH_SIZE}" \
        --proportion_empty_prompts "${PROPORTION_EMPTY_PROMPTS}" \
        --train_batch_size "${BATCH_SIZE}" \
        --gradient_accumulation_steps "${GRAD_ACCUM}" \
        --max_train_steps "${MAX_TRAIN_STEPS}" \
        --learning_rate "${LR}" \
        --max_grad_norm "${MAX_GRAD_NORM}" \
        --lr_scheduler "${LR_SCHEDULER}" \
        --lr_warmup_steps "${LR_WARMUP}" \
        --seed "${SEED}" \
        --lora_rank "${LORA_RANK}" \
        --lora_alpha "${LORA_ALPHA}" \
        --lora_dropout "${LORA_DROPOUT}" \
        --tan_target_ids "${TAN_TARGET_ID_ARRAY[@]}" \
        --tan_hidden_dim "${TAN_HIDDEN_DIM}" \
        --tan_kernel_size "${TAN_KERNEL_SIZE}" \
        --loss_weights "${LOSS_WEIGHT_A}" "${LOSS_WEIGHT_B}" \
        --noise_offset "${NOISE_OFFSET}" \
        --mixed_precision "${MIXED_PRECISION}" \
        --allow_tf32 \
        --dataloader_num_workers "${DATALOADER_WORKERS}" \
        --output_dir "${OUTPUT_DIR}" \
        --report_to "${REPORT_TO}" \
        --tracker_project_name "${TRACKER_PROJECT}" \
        --experiment_name "${EXPERIMENT_NAME}" \
        --checkpointing_steps "${CKPT_STEPS}" \
        --checkpoints_total_limit "${CKPT_LIMIT}" \
        "${OPTIONAL_ARGS[@]}"
