#!/usr/bin/env bash
# ============================================================
# Qwen-Image text embedding cache precomputation
# ============================================================
# Usage:
#   bash scripts/precompute/precompute_qwen_text_embedding_cache.sh              # auto-detect all GPUs
#   bash scripts/precompute/precompute_qwen_text_embedding_cache.sh 1            # force single GPU 0
#   bash scripts/precompute/precompute_qwen_text_embedding_cache.sh 2 "4,5"      # use GPU 4,5
# ============================================================
set -euo pipefail

# ---------- Environment ----------
CONDA_ENV="${CONDA_ENV:-zimage}"

# ---------- Model / data ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/Qwen-Image}"
METADATA_PATH="${METADATA_PATH:-data/0428uniset_v4.jsonl}"

# ---------- Cache ----------
CACHE_ROOT="${CACHE_ROOT:-../../data/lora_cache}"
CACHE_NAME="${CACHE_NAME:-qwen_0428uniset_v4_text_embeddings_bf16}"
PROMPT_FIELDS="${PROMPT_FIELDS:-structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt}"

# ---------- Encode settings ----------
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
DTYPE="${DTYPE:-bf16}"
LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-false}"
INCLUDE_EMPTY_PROMPT="${INCLUDE_EMPTY_PROMPT:-false}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"
if [ ! -f "src/zimage/__init__.py" ]; then
    echo "ERROR: current directory $(pwd) is not the Z-Image project root" >&2
    exit 1
fi

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}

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
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

OPTIONAL_ARGS=()
if [ -n "${LIMIT}" ]; then
    OPTIONAL_ARGS+=(--limit "${LIMIT}")
fi
if [ "${OVERWRITE}" = "true" ]; then
    OPTIONAL_ARGS+=(--overwrite)
fi
if [ "${INCLUDE_EMPTY_PROMPT}" = "true" ]; then
    OPTIONAL_ARGS+=(--include_empty_prompt)
fi

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi
if [ "${DTYPE}" = "fp32" ]; then
    ACCELERATE_MIXED_PRECISION="no"
else
    ACCELERATE_MIXED_PRECISION="${DTYPE}"
fi

echo "=========================================="
echo " Qwen Text Embedding Cache"
echo " GPUs         : ${NUM_GPUS} (${GPU_LIST})"
echo " model        : ${MODEL_PATH}"
echo " metadata     : ${METADATA_PATH}"
echo " cache        : ${CACHE_ROOT}/${CACHE_NAME}"
echo " prompt fields: ${PROMPT_FIELDS}"
echo " batch size   : ${BATCH_SIZE}"
echo " dtype        : ${DTYPE}"
echo "=========================================="

accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    ${MULTI_GPU_FLAG} \
    --mixed_precision "${ACCELERATE_MIXED_PRECISION}" \
    --dynamo_backend no \
    -m src_qwen_lora.precompute_text_embedding_cache \
        --model_path "${MODEL_PATH}" \
        --metadata_path "${METADATA_PATH}" \
        --cache_root "${CACHE_ROOT}" \
        --cache_name "${CACHE_NAME}" \
        --prompt_fields "${PROMPT_FIELDS}" \
        --max_sequence_length "${MAX_SEQUENCE_LENGTH}" \
        --batch_size "${BATCH_SIZE}" \
        --dtype "${DTYPE}" \
        "${OPTIONAL_ARGS[@]}"
