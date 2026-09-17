#!/usr/bin/env bash
# ============================================================
# Local-4090 qualitative loop eval for fluorescence pair training.
#
# Watches the shared training output for a new compact pair checkpoint, copies
# only A-LoRA/B-LoRA/Pair-TAN into a stable snapshot, and generates diverse
# truth/detection pairs on one idle local GPU. Seeds are random per checkpoint
# and persisted in sampling_plan.json for resumable retries.
#
# Usage:
#   nohup bash scripts/sample/sample_pair_fluorescence_loop.sh > /dev/null 2>&1 &
#   disown
#   nohup bash scripts/sample/sample_pair_fluorescence_loop.sh "0" > /dev/null 2>&1 &
#
# Logs/results:
#   tail -f outputs/pair_fluorescence_eval_loop/eval_loop.log
#   column -t outputs/pair_fluorescence_eval_loop/summary.tsv
# ============================================================
set -euo pipefail

# ---------- Environment ----------
CONDA_ENV="${CONDA_ENV:-zimage}"

# ---------- Model / paired data ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/chenjiatian/data}"
JSONL_PATH="${JSONL_PATH:-/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/data_info/0730fluorescence_pairs.jsonl}"
CAPTION_FIELD="${CAPTION_FIELD:-class_tag}"
IMAGE_A_FIELD="${IMAGE_A_FIELD:-image_a}"
IMAGE_B_FIELD="${IMAGE_B_FIELD:-image_b}"
BRANCH_A_LABEL="${BRANCH_A_LABEL:-truth}"
BRANCH_B_LABEL="${BRANCH_B_LABEL:-detection}"
PRETRAINED_IMAGE_LORA="${PRETRAINED_IMAGE_LORA-/instrument/micro_img/users/wanghuihan/code/Z-Image/outputs/lora_zimage_fluorescence_classtag_v1/lora_adapter}"
TAN_TARGET_IDS="${TAN_TARGET_IDS:-0 3 6 9 12 15 18 21 24 27}"

# ---------- Qualitative eval ----------
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-2}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"
RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-4.0}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-low quality, blurry, distorted, watermark, text overlay}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
# -1 means fresh system-random seeds in every new checkpoint round.
SEED="${SEED:--1}"
CONTACT_SHEET_THUMB="${CONTACT_SHEET_THUMB:-224}"
SHARE_INITIAL_NOISE="${SHARE_INITIAL_NOISE:-false}"

# ---------- Watch loop ----------
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-./outputs/pair_zimage_fluorescence_classtag_v1}"
EVAL_LOOP_DIR="${EVAL_LOOP_DIR:-./outputs/pair_fluorescence_eval_loop}"
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-300}"
CHECKPOINT_SETTLE_SEC="${CHECKPOINT_SETTLE_SEC:-20}"
IDLE_TIMEOUT_HOURS="${IDLE_TIMEOUT_HOURS:-12}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
GPU_FREE_MEM_THRESHOLD_MIB="${GPU_FREE_MEM_THRESHOLD_MIB:-1024}"
CLEANUP_PAIR_SNAPSHOT="${CLEANUP_PAIR_SNAPSHOT:-true}"
DRY_RUN="${DRY_RUN:-false}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

SAMPLER="scripts/sample/sample_pair_fluorescence.py"
if [ ! -f "${SAMPLER}" ]; then
    echo "ERROR: sampler not found: ${PROJECT_DIR}/${SAMPLER}" >&2
    exit 1
fi
if [ ! -d "${MODEL_PATH}" ]; then
    echo "ERROR: model not found: ${MODEL_PATH}" >&2
    exit 1
fi
if [ ! -f "${JSONL_PATH}" ]; then
    echo "ERROR: pair metadata not found: ${JSONL_PATH}" >&2
    exit 1
fi
if [ -n "${PRETRAINED_IMAGE_LORA}" ] \
   && [ ! -f "${PRETRAINED_IMAGE_LORA}/adapter_config.json" ] \
   && [ ! -f "${PRETRAINED_IMAGE_LORA}/lora_adapter/adapter_config.json" ]; then
    echo "ERROR: shared image LoRA is incomplete: ${PRETRAINED_IMAGE_LORA}" >&2
    exit 1
fi

mkdir -p "${EVAL_LOOP_DIR}"
LOOP_LOG="${EVAL_LOOP_DIR}/eval_loop.log"
exec > >(tee -a "${LOOP_LOG}") 2>&1

echo "============================================================"
echo "[$(date +%F\ %T)] pair fluorescence loop eval start, pid=$$"
echo " train output      : ${TRAIN_OUTPUT_DIR}"
echo " eval output       : ${EVAL_LOOP_DIR}"
echo " pair metadata     : ${JSONL_PATH}"
echo " prompts x samples : all(${MAX_PROMPTS}) x ${SAMPLES_PER_PROMPT}"
echo " generation        : ${RESOLUTION}px, ${NUM_INFERENCE_STEPS} steps, CFG ${GUIDANCE_SCALE}"
echo " seed mode         : $([ "${SEED}" -lt 0 ] && echo random-diverse || echo fixed-${SEED})"
echo " poll / idle       : ${POLL_INTERVAL_SEC}s / ${IDLE_TIMEOUT_HOURS}h"
echo " max train steps   : ${MAX_TRAIN_STEPS}"
echo "============================================================"

exec 200>"${EVAL_LOOP_DIR}/.loop.lock"
if ! flock -n 200; then
    echo "[$(date +%F\ %T)] another pair eval loop is already running, exit."
    exit 1
fi

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "/instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}"
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"

GPU_OVERRIDE="${1:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

SUMMARY_TSV="${EVAL_LOOP_DIR}/summary.tsv"
if [ ! -s "${SUMMARY_TSV}" ]; then
    printf "step\ttimestamp\tnum_pairs\telapsed_sec\toutput_dir\n" > "${SUMMARY_TSV}"
fi

read -r -a TAN_TARGET_ID_ARRAY <<< "${TAN_TARGET_IDS}"

get_latest_step() {
    ls -d "${TRAIN_OUTPUT_DIR}"/checkpoint-* 2>/dev/null \
        | awk -F'checkpoint-' '{print $2}' \
        | grep -E '^[0-9]+$' \
        | sort -n \
        | tail -n 1 \
        || true
}

refresh_eval_gpu() {
    if [ -n "${GPU_OVERRIDE}" ]; then
        export CUDA_VISIBLE_DEVICES="${GPU_OVERRIDE}"
        return
    fi
    local selected
    selected="$(nvidia-smi --query-gpu=index,memory.used \
        --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', *' -v threshold="${GPU_FREE_MEM_THRESHOLD_MIB}" \
            '$2 < threshold {print $1; exit}')"
    export CUDA_VISIBLE_DEVICES="${selected}"
}

gpu_is_available() {
    [ -n "${CUDA_VISIBLE_DEVICES:-}" ] \
        && python -c 'import torch,sys; sys.exit(0 if torch.cuda.device_count() == 1 else 1)' \
            >/dev/null 2>&1
}

checkpoint_ready() {
    local checkpoint_dir="$1"
    local relative_path
    for relative_path in \
        pair_lora_config.json \
        transformer_a_lora/lora_weights.pth \
        transformer_b_lora/lora_weights.pth \
        pair_tans/config.json \
        pair_tans/pair_tans.pth \
        optimizer.bin \
        scheduler.bin; do
        if [ ! -s "${checkpoint_dir}/${relative_path}" ]; then
            return 1
        fi
    done
    return 0
}

snapshot_pair_checkpoint() {
    local checkpoint_dir="$1"
    local snapshot_dir="$2"
    rm -rf -- "${snapshot_dir}"
    mkdir -p "${snapshot_dir}"
    cp -L "${checkpoint_dir}/pair_lora_config.json" "${snapshot_dir}/"
    cp -rL "${checkpoint_dir}/transformer_a_lora" "${snapshot_dir}/"
    cp -rL "${checkpoint_dir}/transformer_b_lora" "${snapshot_dir}/"
    cp -rL "${checkpoint_dir}/pair_tans" "${snapshot_dir}/"

    local relative_path
    for relative_path in \
        pair_lora_config.json \
        transformer_a_lora/lora_weights.pth \
        transformer_b_lora/lora_weights.pth \
        pair_tans/config.json \
        pair_tans/pair_tans.pth; do
        if [ ! -s "${snapshot_dir}/${relative_path}" ]; then
            echo "[$(date +%F\ %T)] snapshot is incomplete: ${relative_path}"
            rm -rf -- "${snapshot_dir}"
            return 1
        fi
    done
}

build_sampler_args() {
    local checkpoint_path="$1"
    local output_dir="$2"
    SAMPLER_ARGS=(
        --model_path "${MODEL_PATH}"
        --checkpoint_path "${checkpoint_path}"
        --pretrained_image_lora "${PRETRAINED_IMAGE_LORA}"
        --jsonl_path "${JSONL_PATH}"
        --data_root "${DATA_ROOT}"
        --caption_field "${CAPTION_FIELD}"
        --image_a_field "${IMAGE_A_FIELD}"
        --image_b_field "${IMAGE_B_FIELD}"
        --branch_a_label "${BRANCH_A_LABEL}"
        --branch_b_label "${BRANCH_B_LABEL}"
        --output_dir "${output_dir}"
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
    if [ "${SHARE_INITIAL_NOISE}" = "true" ] || [ "${SHARE_INITIAL_NOISE}" = "1" ]; then
        SAMPLER_ARGS+=(--share_initial_noise)
    fi
}

append_summary() {
    local step="$1"
    local output_dir="$2"
    local elapsed="$3"
    local image_count pair_count
    image_count="$(find "${output_dir}/images" -type f -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
    pair_count=$(( image_count / 2 ))
    printf "%s\t%s\t%s\t%s\t%s\n" \
        "${step}" "$(date +%FT%T)" "${pair_count}" "${elapsed}" "${output_dir}" \
        >> "${SUMMARY_TSV}"
    echo "[summary] step=${step} pairs=${pair_count} elapsed=${elapsed}s"
}

if [ "${DRY_RUN}" = "true" ] || [ "${DRY_RUN}" = "1" ]; then
    refresh_eval_gpu
    echo "[dry-run] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<none>}"
    echo "[dry-run] latest checkpoint=$(get_latest_step)"
    echo "[dry-run] validation complete; loop not started."
    exit 0
fi

last_active_ts="$(date +%s)"
while true; do
    refresh_eval_gpu
    if ! gpu_is_available; then
        echo "[$(date +%F\ %T)] no idle local GPU, wait ${POLL_INTERVAL_SEC}s..."
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    latest_step="$(get_latest_step)"
    last_done="$(cat "${EVAL_LOOP_DIR}/.last_evaluated" 2>/dev/null || echo 0)"
    last_done="${last_done:-0}"
    if [ -z "${latest_step}" ] || [ "${latest_step}" -le "${last_done}" ]; then
        if [ -n "${latest_step}" ] \
           && [ "${last_done}" -ge "${MAX_TRAIN_STEPS}" ]; then
            echo "[$(date +%F\ %T)] evaluated MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS}, exit."
            break
        fi
        idle_sec=$(( $(date +%s) - last_active_ts ))
        if [ "${idle_sec}" -gt $(( IDLE_TIMEOUT_HOURS * 3600 )) ]; then
            echo "[$(date +%F\ %T)] no new checkpoint for $(( idle_sec / 60 )) min, exit."
            break
        fi
        echo "[$(date +%F\ %T)] latest=${latest_step:-<none>} last_done=${last_done}; sleep ${POLL_INTERVAL_SEC}s..."
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    checkpoint_name="checkpoint-${latest_step}"
    checkpoint_dir="${TRAIN_OUTPUT_DIR}/${checkpoint_name}"
    if ! checkpoint_ready "${checkpoint_dir}"; then
        echo "[$(date +%F\ %T)] ${checkpoint_name} is still being written; wait 30s..."
        sleep 30
        continue
    fi
    echo "[$(date +%F\ %T)] ${checkpoint_name} complete; settling ${CHECKPOINT_SETTLE_SEC}s..."
    sleep "${CHECKPOINT_SETTLE_SEC}"
    if ! checkpoint_ready "${checkpoint_dir}"; then
        echo "[$(date +%F\ %T)] ${checkpoint_name} changed/disappeared; retry scan."
        continue
    fi

    last_active_ts="$(date +%s)"
    eval_dir="${EVAL_LOOP_DIR}/${checkpoint_name}"
    if [ -f "${eval_dir}/_SUCCESS" ]; then
        echo "${latest_step}" > "${EVAL_LOOP_DIR}/.last_evaluated"
        echo "[$(date +%F\ %T)] ${checkpoint_name} already has _SUCCESS; state advanced."
        continue
    fi
    mkdir -p "${eval_dir}"
    snapshot_dir="${eval_dir}/_pair_snapshot"
    if ! snapshot_pair_checkpoint "${checkpoint_dir}" "${snapshot_dir}"; then
        echo "[$(date +%F\ %T)] failed to snapshot ${checkpoint_name}; retry later."
        sleep 30
        continue
    fi

    build_sampler_args "${snapshot_dir}" "${eval_dir}"
    echo "============================================================"
    echo "[$(date +%F\ %T)] evaluating ${checkpoint_name}"
    echo " GPU physical id : ${CUDA_VISIBLE_DEVICES}"
    echo " pair snapshot   : ${snapshot_dir}"
    echo " output          : ${eval_dir}"
    echo " seed mode       : $([ "${SEED}" -lt 0 ] && echo 'random diverse (recorded per sample)' || echo "fixed ${SEED}")"
    echo "============================================================"
    start_ts="$(date +%s)"
    set +e
    python "${SAMPLER}" "${SAMPLER_ARGS[@]}" 2>&1 | tee "${eval_dir}/eval.log"
    eval_rc=${PIPESTATUS[0]}
    set -e
    elapsed=$(( $(date +%s) - start_ts ))

    if [ "${eval_rc}" -ne 0 ] || [ ! -f "${eval_dir}/_SUCCESS" ]; then
        echo "[$(date +%F\ %T)] eval failed (rc=${eval_rc}) on ${checkpoint_name}; retry next scan."
        if [ "${CLEANUP_PAIR_SNAPSHOT}" = "true" ]; then
            rm -rf -- "${snapshot_dir}"
        fi
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    append_summary "${latest_step}" "${eval_dir}" "${elapsed}"
    echo "${latest_step}" > "${EVAL_LOOP_DIR}/.last_evaluated"
    if [ "${CLEANUP_PAIR_SNAPSHOT}" = "true" ]; then
        rm -rf -- "${snapshot_dir}"
    fi
    echo "[$(date +%F\ %T)] done ${checkpoint_name} in ${elapsed}s"

    if [ "${latest_step}" -ge "${MAX_TRAIN_STEPS}" ]; then
        echo "[$(date +%F\ %T)] evaluated final checkpoint, exit."
        break
    fi
done

echo "[$(date +%F\ %T)] pair fluorescence loop eval exited gracefully."
