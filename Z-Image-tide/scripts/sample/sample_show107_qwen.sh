#!/usr/bin/env bash
# ============================================================
# Qwen-Image + LoRA sampling for the 107 `show/` images.
#
# Uses the same prompt plan as sample_show107_zimage.sh, so the two output
# trees line up file-for-file for side-by-side comparison.
#
# Usage:
#   bash scripts/sample/sample_show107_qwen.sh
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/sample/sample_show107_qwen.sh
#
# Useful overrides:
#   LORA_PATH=outputs/qwen_image_lora_0428uniset_v4_promptmix_v1/checkpoint-29640 \
#     bash scripts/sample/sample_show107_qwen.sh
#   LORA_PATH="" bash scripts/sample/sample_show107_qwen.sh        # base model, no LoRA
#   PROMPT_FIELD=detailed_caption_gpt bash scripts/sample/sample_show107_qwen.sh
#   SAMPLES_PER_PROMPT=4 bash scripts/sample/sample_show107_qwen.sh
#   CPU_OFFLOAD=true bash scripts/sample/sample_show107_qwen.sh     # low-VRAM
#   SEED=-1 bash scripts/sample/sample_show107_qwen.sh              # unfixed seeds
# ============================================================
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/instrument/micro_img/users/wanghuihan/code/Z-Image}"
cd "${PROJECT_DIR}"

# ---------- Environment ----------
CONDA_ENV="${CONDA_ENV:-zimage}"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}

# ---------- Model / LoRA ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/Qwen-Image}"
LORA_PATH="${LORA_PATH-outputs/qwen_image_lora_0428uniset_v4_promptmix_v1/checkpoint-29952}"

# ---------- Prompt plan ----------
FILELIST="${FILELIST:-data/filelist_show107.txt}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_FALLBACK_FIELDS="${PROMPT_FALLBACK_FIELDS:-structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt,tag_prompt,text}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-1}"

# ---------- Sampling ----------
RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
TRUE_CFG_SCALE="${TRUE_CFG_SCALE:-4.0}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:- }"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
SEED="${SEED:-42}"
TORCH_DTYPE="${TORCH_DTYPE:-bf16}"
ENABLE_VAE_TILING="${ENABLE_VAE_TILING:-false}"
ENABLE_VAE_SLICING="${ENABLE_VAE_SLICING:-false}"

# Qwen-Image's transformer alone is ~39GB in bf16, so pipe.to(device) needs a
# big card. Auto-enable model CPU offload on anything under 48GB (a 24GB 4090
# OOMs without it). Same idiom as _auto_detect_low_vram in
# scripts/sample/sample_uni_post_zimage.sh. Override with CPU_OFFLOAD=false.
_auto_detect_cpu_offload() {
  python - <<'PY'
import torch
if torch.cuda.is_available():
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("true" if mem_gb < 48 else "false")
else:
    print("true")
PY
}
CPU_OFFLOAD="${CPU_OFFLOAD:-$(_auto_detect_cpu_offload)}"

# ---------- Output ----------
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/show107_qwen_lora}"
LOG_DIR="${LOG_DIR:-./logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_show107_qwen_${RUN_ID}.log}"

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
echo "Qwen-Image show107 sampling"
echo "start time          : $(date '+%F %T')"
echo "python              : $(which python)  (env: ${CONDA_DEFAULT_ENV:-?})"
echo "project dir         : ${PROJECT_DIR}"
echo "model               : ${MODEL_PATH}"
echo "lora                : ${LORA_PATH:-<none, base model>}"
echo "filelist            : ${FILELIST}"
echo "prompt field        : ${PROMPT_FIELD}"
echo "samples per prompt  : ${SAMPLES_PER_PROMPT}"
echo "resolution          : ${RESOLUTION}"
echo "steps / true_cfg    : ${NUM_INFERENCE_STEPS} / ${TRUE_CFG_SCALE}"
echo "cpu_offload         : ${CPU_OFFLOAD}"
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
if [ "${ENABLE_VAE_TILING}" = "true" ] || [ "${ENABLE_VAE_TILING}" = "1" ]; then
  EXTRA_ARGS+=(--enable_vae_tiling)
fi
if [ "${ENABLE_VAE_SLICING}" = "true" ] || [ "${ENABLE_VAE_SLICING}" = "1" ]; then
  EXTRA_ARGS+=(--enable_vae_slicing)
fi
if [ "${CPU_OFFLOAD}" = "true" ] || [ "${CPU_OFFLOAD}" = "1" ]; then
  EXTRA_ARGS+=(--cpu_offload)
fi

MASTER_PORT="${MASTER_PORT:-$(( 32000 + ($$ % 10000) ))}"

accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend no \
  --main_process_port "${MASTER_PORT}" \
  scripts/sample/sample_show107_qwen.py \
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
    --true_cfg_scale "${TRUE_CFG_SCALE}" \
    --negative_prompt "${NEGATIVE_PROMPT}" \
    --max_sequence_length "${MAX_SEQUENCE_LENGTH}" \
    --seed "${SEED}" \
    --torch_dtype "${TORCH_DTYPE}" \
    "${EXTRA_ARGS[@]}"

echo "[$(date '+%F %T')] done -> ${OUTPUT_DIR}/images"
