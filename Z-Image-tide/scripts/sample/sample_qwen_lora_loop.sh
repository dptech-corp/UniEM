#!/usr/bin/env bash
# ============================================================
# Qwen-Image LoRA sampling loop.
#
# Watches the Qwen LoRA training output directory. Whenever a newer
# checkpoint appears, snapshots its LoRA weights and samples one Uni prompt
# per leaf folder. This does not generate base images and does not fix the
# generation seed unless SEED is explicitly provided.
#
# Usage:
#   bash scripts/sample/sample_qwen_lora_loop.sh
#   bash scripts/sample/sample_qwen_lora_loop.sh "0,1"
#
# Useful overrides:
#   TRAIN_OUTPUT_DIR=./outputs/qwen_image_lora_xxx bash scripts/sample/sample_qwen_lora_loop.sh
#   MAX_PROMPT_FOLDERS=16 bash scripts/sample/sample_qwen_lora_loop.sh 0
#   PROMPT_PICK_SEED=random bash scripts/sample/sample_qwen_lora_loop.sh 0
#   SEED=42 bash scripts/sample/sample_qwen_lora_loop.sh 0
# ============================================================
set -euo pipefail

# ---------- Environment ----------
CONDA_ENV="${CONDA_ENV:-zimage}"

# ---------- Model / data ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/Qwen-Image}"
JSONL_PATH="${JSONL_PATH:-data/0428uniset_v4.jsonl}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_FALLBACK_FIELDS="${PROMPT_FALLBACK_FIELDS:-structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt}"
MAX_PROMPT_FOLDERS="${MAX_PROMPT_FOLDERS:-0}"
PROMPTS_PER_LEAF="${PROMPTS_PER_LEAF:-1}"
PROMPT_PICK_SEED="${PROMPT_PICK_SEED:-}"  # Empty means first prompt per leaf folder.

# ---------- Sampling ----------
RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
TRUE_CFG_SCALE="${TRUE_CFG_SCALE:-4.0}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:- }"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
SEED="${SEED:-}"  # Empty means no fixed generation seed.
TORCH_DTYPE="${TORCH_DTYPE:-bf16}"
ENABLE_VAE_TILING="${ENABLE_VAE_TILING:-false}"
ENABLE_VAE_SLICING="${ENABLE_VAE_SLICING:-false}"
CPU_OFFLOAD="${CPU_OFFLOAD:-false}"

# ---------- Loop ----------
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-./outputs/qwen_image_lora_0428uniset_v4_promptmix_v1}"
SAMPLE_LOOP_DIR="${SAMPLE_LOOP_DIR:-./outputs/qwen_lora_sample_loop}"
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-300}"
IDLE_TIMEOUT_HOURS="${IDLE_TIMEOUT_HOURS:-6}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-30000}"
GPU_FREE_MEM_THRESHOLD_MIB="${GPU_FREE_MEM_THRESHOLD_MIB:-1024}"
CLEANUP_LORA_SNAPSHOT="${CLEANUP_LORA_SNAPSHOT:-true}"
LORA_WEIGHT_NAME="${LORA_WEIGHT_NAME:-pytorch_lora_weights.safetensors}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

if [ ! -f "scripts/sample/sample_qwen_lora_from_plan.py" ]; then
    echo "ERROR: current directory $(pwd) is not the Z-Image project root" >&2
    exit 1
fi

mkdir -p "${SAMPLE_LOOP_DIR}"
LOOP_LOG="${SAMPLE_LOOP_DIR}/sample_loop.log"
exec > >(tee -a "${LOOP_LOG}") 2>&1

echo "============================================================"
echo "[$(date +%F\ %T)] qwen_lora_sample_loop start, pid=$$"
echo " train output dir : ${TRAIN_OUTPUT_DIR}"
echo " sample loop dir  : ${SAMPLE_LOOP_DIR}"
echo " model path       : ${MODEL_PATH}"
echo " jsonl            : ${JSONL_PATH}"
echo " max folders      : ${MAX_PROMPT_FOLDERS}"
echo " prompt pick seed : ${PROMPT_PICK_SEED:-<first-per-leaf>}"
echo " generation seed  : ${SEED:-<unfixed>}"
echo " sample base      : false"
echo " poll interval    : ${POLL_INTERVAL_SEC}s"
echo " idle timeout     : ${IDLE_TIMEOUT_HOURS}h"
echo " max train steps  : ${MAX_TRAIN_STEPS}"
echo "============================================================"

exec 200>"${SAMPLE_LOOP_DIR}/.loop.lock"
if ! flock -n 200; then
    echo "[$(date +%F\ %T)] another qwen_lora_sample_loop is already running, exit."
    exit 1
fi

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"

GPU_OVERRIDE="${1:-}"
if [ -n "${GPU_OVERRIDE}" ]; then
    export CUDA_VISIBLE_DEVICES="${GPU_OVERRIDE}"
    echo "[GPU] using user-specified GPUs: ${CUDA_VISIBLE_DEVICES}"
else
    mapfile -t FREE_GPUS < <(nvidia-smi --query-gpu=index,memory.used \
                             --format=csv,noheader,nounits 2>/dev/null \
                             | awk -F', *' -v th="${GPU_FREE_MEM_THRESHOLD_MIB}" \
                                 '$2 < th {print $1}')
    if [ "${#FREE_GPUS[@]}" -eq 0 ]; then
        echo "[GPU] no free GPU detected at startup, will keep polling..."
        export CUDA_VISIBLE_DEVICES=""
    else
        export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${FREE_GPUS[*]}")"
        echo "[GPU] auto-detected free GPUs: ${CUDA_VISIBLE_DEVICES}"
    fi
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

get_latest_step() {
    ls -d "${TRAIN_OUTPUT_DIR}"/checkpoint-* 2>/dev/null \
        | awk -F'checkpoint-' '{print $2}' \
        | grep -E '^[0-9]+$' \
        | sort -n \
        | tail -n 1 \
        || true
}

refresh_visible_gpus() {
    if [ -n "${GPU_OVERRIDE}" ]; then
        return
    fi
    mapfile -t FREE_GPUS < <(nvidia-smi --query-gpu=index,memory.used \
                             --format=csv,noheader,nounits 2>/dev/null \
                             | awk -F', *' -v th="${GPU_FREE_MEM_THRESHOLD_MIB}" \
                                 '$2 < th {print $1}')
    export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${FREE_GPUS[*]}")"
}

visible_gpu_count() {
    if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
        echo 0
        return
    fi
    python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0
}

find_lora_weight() {
    local ckpt_dir="$1"
    if [ -f "${ckpt_dir}/${LORA_WEIGHT_NAME}" ]; then
        echo "${ckpt_dir}/${LORA_WEIGHT_NAME}"
        return 0
    fi
    if [ -f "${ckpt_dir}/pytorch_lora_weights.safetensors" ]; then
        echo "${ckpt_dir}/pytorch_lora_weights.safetensors"
        return 0
    fi
    if [ -f "${ckpt_dir}/pytorch_lora_weights.bin" ]; then
        echo "${ckpt_dir}/pytorch_lora_weights.bin"
        return 0
    fi
    return 1
}

last_active_ts=$(date +%s)

while true; do
    refresh_visible_gpus
    NUM_GPUS="$(visible_gpu_count)"
    if [ "${NUM_GPUS}" -lt 1 ]; then
        echo "[$(date +%F\ %T)] no GPU available (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}'), wait ${POLL_INTERVAL_SEC}s..."
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    latest_step="$(get_latest_step)"
    last_done="$(cat "${SAMPLE_LOOP_DIR}/.last_sampled" 2>/dev/null || echo 0)"
    last_done="${last_done:-0}"

    if [ -z "${latest_step}" ] || [ "${latest_step}" -le "${last_done}" ]; then
        if [ -n "${latest_step}" ] && [ "${last_done}" -ge "${MAX_TRAIN_STEPS}" ]; then
            echo "[$(date +%F\ %T)] reached MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS}, exit."
            break
        fi
        idle_sec=$(( $(date +%s) - last_active_ts ))
        if [ "${idle_sec}" -gt $(( IDLE_TIMEOUT_HOURS * 3600 )) ]; then
            echo "[$(date +%F\ %T)] idle for $(( idle_sec / 60 )) min, exit."
            break
        fi
        echo "[$(date +%F\ %T)] latest=${latest_step:-<none>} last_done=${last_done}, sleep ${POLL_INTERVAL_SEC}s..."
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    ckpt_name="checkpoint-${latest_step}"
    ckpt_dir="${TRAIN_OUTPUT_DIR}/${ckpt_name}"
    if ! lora_weight="$(find_lora_weight "${ckpt_dir}")"; then
        echo "[$(date +%F\ %T)] ${ckpt_dir}/${LORA_WEIGHT_NAME} not ready yet, wait 30s..."
        sleep 30
        continue
    fi

    last_active_ts=$(date +%s)
    sample_dir="${SAMPLE_LOOP_DIR}/${ckpt_name}"
    snapshot_lora="${sample_dir}/_lora_snapshot"
    mkdir -p "${sample_dir}"
    rm -rf "${snapshot_lora}"
    mkdir -p "${snapshot_lora}"
    if ! cp -L "${lora_weight}" "${snapshot_lora}/$(basename "${lora_weight}")" 2>/dev/null; then
        echo "[$(date +%F\ %T)] WARN: failed to snapshot ${lora_weight}; skip this round"
        rm -rf "${snapshot_lora}"
        sleep 30
        continue
    fi

    SAMPLE_ARGS=(
        --model_path "${MODEL_PATH}"
        --lora_path "${snapshot_lora}"
        --jsonl_path "${JSONL_PATH}"
        --data_root "${DATA_ROOT}"
        --output_dir "${sample_dir}"
        --prompt_field "${PROMPT_FIELD}"
        --prompt_fallback_fields "${PROMPT_FALLBACK_FIELDS}"
        --max_prompt_folders "${MAX_PROMPT_FOLDERS}"
        --prompts_per_leaf "${PROMPTS_PER_LEAF}"
        --resolution "${RESOLUTION}"
        --num_inference_steps "${NUM_INFERENCE_STEPS}"
        --true_cfg_scale "${TRUE_CFG_SCALE}"
        --negative_prompt "${NEGATIVE_PROMPT}"
        --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
        --torch_dtype "${TORCH_DTYPE}"
    )
    if [ -n "${PROMPT_PICK_SEED}" ]; then
        SAMPLE_ARGS+=(--prompt_pick_seed "${PROMPT_PICK_SEED}")
    fi
    if [ -n "${SEED}" ]; then
        SAMPLE_ARGS+=(--seed "${SEED}")
    fi
    if [ "${ENABLE_VAE_TILING}" = "true" ] || [ "${ENABLE_VAE_TILING}" = "1" ]; then
        SAMPLE_ARGS+=(--enable_vae_tiling)
    fi
    if [ "${ENABLE_VAE_SLICING}" = "true" ] || [ "${ENABLE_VAE_SLICING}" = "1" ]; then
        SAMPLE_ARGS+=(--enable_vae_slicing)
    fi
    if [ "${CPU_OFFLOAD}" = "true" ] || [ "${CPU_OFFLOAD}" = "1" ]; then
        SAMPLE_ARGS+=(--cpu_offload)
    fi

    MASTER_PORT=$(( 31000 + ($$ % 10000) ))

    echo "============================================================"
    echo "[$(date +%F\ %T)] === Sampling ${ckpt_name} ==="
    echo " lora source   : ${lora_weight}"
    echo " lora snapshot : ${snapshot_lora}"
    echo " output_dir    : ${sample_dir}"
    echo " visible GPUs  : ${CUDA_VISIBLE_DEVICES}  (NUM=${NUM_GPUS})"
    echo " master_port   : ${MASTER_PORT}"
    echo "============================================================"

    set +e
    accelerate launch \
        --num_processes "${NUM_GPUS}" \
        --num_machines 1 \
        --mixed_precision bf16 \
        --dynamo_backend no \
        --main_process_port "${MASTER_PORT}" \
        scripts/sample/sample_qwen_lora_from_plan.py \
            "${SAMPLE_ARGS[@]}" \
            2>&1 | tee "${sample_dir}/sample.log"
    sample_rc=${PIPESTATUS[0]}
    set -e

    if [ "${sample_rc}" -ne 0 ]; then
        echo "[$(date +%F\ %T)] sample FAILED (rc=${sample_rc}) on ${ckpt_name}; retry next round"
        if [ "${CLEANUP_LORA_SNAPSHOT}" = "true" ]; then
            rm -rf "${snapshot_lora}"
        fi
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    echo "${latest_step}" > "${SAMPLE_LOOP_DIR}/.last_sampled"
    if [ "${CLEANUP_LORA_SNAPSHOT}" = "true" ]; then
        rm -rf "${snapshot_lora}"
    fi
    echo "[$(date +%F\ %T)] === Done ${ckpt_name} ==="

    if [ "${latest_step}" -ge "${MAX_TRAIN_STEPS}" ]; then
        echo "[$(date +%F\ %T)] reached MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS} after sampling, exit."
        break
    fi
done

echo "[$(date +%F\ %T)] qwen_lora_sample_loop exited gracefully."
