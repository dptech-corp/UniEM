#!/usr/bin/env bash
# Generate 8 fluorescence conditions x 10 random truth/detection pairs from
# the final (100k) Pair-ZImage checkpoint.
#
# This script intentionally runs in the foreground so a cluster/custom task
# runner can own the process and collect its stdout/stderr. It does not invoke
# nohup or choose a physical GPU unless GPU_ID is explicitly provided.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

# Runtime. A scheduler-provided CUDA_VISIBLE_DEVICES is respected by default.
PYTHON_BIN="${PYTHON_BIN:-/instrument/micro_img/users/wanghuihan/envs/zimage/bin/python}"
if [[ -n "${GPU_ID:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU_ID}"
fi
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Model and data.
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${PROJECT_DIR}/outputs/pair_zimage_fluorescence_classtag_v1}"
PRETRAINED_IMAGE_LORA="${PRETRAINED_IMAGE_LORA:-${PROJECT_DIR}/outputs/lora_zimage_fluorescence_classtag_v1/lora_adapter}"
JSONL_PATH="${JSONL_PATH:-/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/data_info/0730fluorescence_pairs.jsonl}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/chenjiatian/data}"

# Sampling. The metadata contains 8 unique prompts, so 10 samples per prompt
# produces 80 generated truth/detection pairs (160 generated PNG files).
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs/pair_fluorescence_100k_random80}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-10}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"
RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-4.0}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-low quality, blurry, distorted, watermark, text overlay}"
CONTACT_SHEET_THUMB="${CONTACT_SHEET_THUMB:-224}"

# A negative value asks the sampler to draw an independent seed for every pair
# from system entropy. Seeds are only recorded in sampling_plan.json so an
# interrupted custom task can resume; a new OUTPUT_DIR creates a fresh draw.
SEED="${SEED:--1}"
SHARE_INITIAL_NOISE="${SHARE_INITIAL_NOISE:-false}"
TAN_TARGET_IDS="${TAN_TARGET_IDS:-0 3 6 9 12 15 18 21 24 27}"
read -r -a TAN_TARGET_ID_ARRAY <<< "${TAN_TARGET_IDS}"

for required_path in \
    "${PYTHON_BIN}" \
    "${JSONL_PATH}" \
    "${CHECKPOINT_PATH}/pair_lora_config.json" \
    "${CHECKPOINT_PATH}/transformer_a_lora/lora_weights.pth" \
    "${CHECKPOINT_PATH}/transformer_b_lora/lora_weights.pth" \
    "${CHECKPOINT_PATH}/pair_tans/config.json" \
    "${CHECKPOINT_PATH}/pair_tans/pair_tans.pth" \
    "${PRETRAINED_IMAGE_LORA}/adapter_config.json"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "ERROR: required path does not exist: ${required_path}" >&2
        exit 1
    fi
done

echo "============================================================"
echo "Pair-ZImage final-checkpoint random generation"
echo "checkpoint          : ${CHECKPOINT_PATH}"
echo "output              : ${OUTPUT_DIR}"
echo "prompts x samples   : all(${MAX_PROMPTS}) x ${SAMPLES_PER_PROMPT}"
echo "resolution / steps  : ${RESOLUTION} / ${NUM_INFERENCE_STEPS}"
echo "guidance scale      : ${GUIDANCE_SCALE}"
echo "seed mode           : $([[ "${SEED}" -lt 0 ]] && echo system-random || echo fixed-${SEED})"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<managed by runtime>}"
echo "============================================================"

SAMPLER_ARGS=(
    --model_path "${MODEL_PATH}"
    --checkpoint_path "${CHECKPOINT_PATH}"
    --pretrained_image_lora "${PRETRAINED_IMAGE_LORA}"
    --jsonl_path "${JSONL_PATH}"
    --data_root "${DATA_ROOT}"
    --caption_field class_tag
    --image_a_field image_a
    --image_b_field image_b
    --branch_a_label truth
    --branch_b_label detection
    --output_dir "${OUTPUT_DIR}"
    --tan_target_ids "${TAN_TARGET_ID_ARRAY[@]}"
    --samples_per_prompt "${SAMPLES_PER_PROMPT}"
    --max_prompts "${MAX_PROMPTS}"
    --resolution "${RESOLUTION}"
    --num_inference_steps "${NUM_INFERENCE_STEPS}"
    --guidance_scale "${GUIDANCE_SCALE}"
    --negative_prompt "${NEGATIVE_PROMPT}"
    --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
    --seed "${SEED}"
    --contact_sheet_thumb "${CONTACT_SHEET_THUMB}"
)

if [[ "${SHARE_INITIAL_NOISE}" == "true" || "${SHARE_INITIAL_NOISE}" == "1" ]]; then
    SAMPLER_ARGS+=(--share_initial_noise)
fi

exec "${PYTHON_BIN}" scripts/sample/sample_pair_fluorescence.py "${SAMPLER_ARGS[@]}"
