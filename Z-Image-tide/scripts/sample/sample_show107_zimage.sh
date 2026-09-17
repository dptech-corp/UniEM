#!/usr/bin/env bash
# ============================================================
# Z-Image + LoRA sampling for the 107 `show/` images.
#
# Prompts come from data/filelist_show107.txt matched against the Uni JSONLs
# (see scripts/sample/show107_plan.py). One image per prompt by default.
#
# Usage:
#   bash scripts/sample/sample_show107_zimage.sh
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/sample/sample_show107_zimage.sh
#
# Useful overrides:
#   PROMPT_FIELD=detailed_caption_gpt bash scripts/sample/sample_show107_zimage.sh
#   SAMPLES_PER_PROMPT=4 bash scripts/sample/sample_show107_zimage.sh
#   LORA_PATH="" bash scripts/sample/sample_show107_zimage.sh      # base model, no LoRA
#   OUTPUT_DIR=./outputs/show107_zimage_v2 bash scripts/sample/sample_show107_zimage.sh
#   RESOLUTION=1024 NUM_INFERENCE_STEPS=50 bash scripts/sample/sample_show107_zimage.sh
#   SEED=-1 bash scripts/sample/sample_show107_zimage.sh            # unfixed seeds
# ============================================================
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/instrument/micro_img/users/wanghuihan/code/Z-Image}"
cd "${PROJECT_DIR}"

# ---------- Environment ----------
CONDA_ENV="${CONDA_ENV:-zimage}"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}

# ---------- Model / LoRA ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"
LORA_PATH="${LORA_PATH-outputs/lora_zimage_base_v2_stratified/lora_adapter}"

# ---------- Prompt plan ----------
FILELIST="${FILELIST:-data/filelist_show107.txt}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_FALLBACK_FIELDS="${PROMPT_FALLBACK_FIELDS:-structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt,tag_prompt,text}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-1}"

# ---------- Sampling ----------
RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-4.0}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-low quality, blurry, distorted, watermark, text overlay}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
SEED="${SEED:-42}"
NO_CPU_OFFLOAD="${NO_CPU_OFFLOAD:-false}"

# ---------- Output ----------
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/show107_zimage_lora}"
LOG_DIR="${LOG_DIR:-./logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_show107_zimage_${RUN_ID}.log}"

detect_num_gpus() {
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c '[0-9]'
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l
    return
  fi
  echo 0
}

NUM_GPUS="$(detect_num_gpus | tr -d '[:space:]')"
if [ -z "${NUM_GPUS}" ] || [ "${NUM_GPUS}" -lt 1 ]; then
  echo "ERROR: no GPU detected. Set CUDA_VISIBLE_DEVICES explicitly." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "$(dirname "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================"
echo "Z-Image show107 sampling"
echo "start time          : $(date '+%F %T')"
echo "python              : $(which python)  (env: ${CONDA_DEFAULT_ENV:-?})"
echo "project dir         : ${PROJECT_DIR}"
echo "model               : ${MODEL_PATH}"
echo "lora                : ${LORA_PATH:-<none, base model>}"
echo "filelist            : ${FILELIST}"
echo "prompt field        : ${PROMPT_FIELD}"
echo "samples per prompt  : ${SAMPLES_PER_PROMPT}"
echo "resolution          : ${RESOLUTION}"
echo "steps / guidance    : ${NUM_INFERENCE_STEPS} / ${GUIDANCE_SCALE}"
echo "seed                : ${SEED}"
echo "output dir          : ${OUTPUT_DIR}"
echo "log file            : ${LOG_FILE}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<all visible>}"
echo "num_processes       : ${NUM_GPUS}"
echo "============================================================"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

EXTRA_ARGS=()
if [ "${NO_CPU_OFFLOAD}" = "true" ] || [ "${NO_CPU_OFFLOAD}" = "1" ]; then
  EXTRA_ARGS+=(--no_cpu_offload)
fi

MASTER_PORT="${MASTER_PORT:-$(( 31000 + ($$ % 10000) ))}"

accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend no \
  --main_process_port "${MASTER_PORT}" \
  scripts/sample/sample_show107_zimage.py \
    --model_path "${MODEL_PATH}" \
    --lora_path "${LORA_PATH}" \
    --filelist "${FILELIST}" \
    --data_root "${DATA_ROOT}" \
    --prompt_field "${PROMPT_FIELD}" \
    --prompt_fallback_fields "${PROMPT_FALLBACK_FIELDS}" \
    --samples_per_prompt "${SAMPLES_PER_PROMPT}" \
    --output_dir "${OUTPUT_DIR}" \
    --resolution "${RESOLUTION}" \
    --num_inference_steps "${NUM_INFERENCE_STEPS}" \
    --guidance_scale "${GUIDANCE_SCALE}" \
    --negative_prompt "${NEGATIVE_PROMPT}" \
    --max_sequence_length "${MAX_SEQUENCE_LENGTH}" \
    --seed "${SEED}" \
    "${EXTRA_ARGS[@]}"

echo "[$(date '+%F %T')] done -> ${OUTPUT_DIR}/images"
