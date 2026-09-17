#!/usr/bin/env bash
# ============================================================
# Qwen-Image Mini Transformer sampling loop.
#
# Watches the Qwen mini transformer training output directory.
# Whenever a newer checkpoint appears, snapshots its weights
# and samples one prompt per leaf folder using the LoRA + mini
# transformer pipeline.
#
# Usage:
#   bash scripts/sample/sample_qwen_mini_transformer_loop.sh
#   bash scripts/sample/sample_qwen_mini_transformer_loop.sh "0,1"
#
# Useful overrides:
#   TRAIN_OUTPUT_DIR=./outputs/qwen_mini_xxx bash scripts/sample/sample_qwen_mini_transformer_loop.sh
#   MAX_PROMPT_FOLDERS=16 bash scripts/sample/sample_qwen_mini_transformer_loop.sh 0
# ============================================================
set -euo pipefail

# ---------- Environment ----------
CONDA_ENV="${CONDA_ENV:-zimage}"

# ---------- Model / data ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/Qwen-Image}"
PRETRAINED_LORA_PATH="${PRETRAINED_LORA_PATH:-./outputs/qwen_image_lora_0428uniset_v4_promptmix_v1/checkpoint-29952}"
JSONL_PATH="${JSONL_PATH:-data/0428uniset_v4.jsonl}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_FALLBACK_FIELDS="${PROMPT_FALLBACK_FIELDS:-structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt}"
MAX_PROMPT_FOLDERS="${MAX_PROMPT_FOLDERS:-0}"
PROMPTS_PER_LEAF="${PROMPTS_PER_LEAF:-1}"
PROMPT_PICK_SEED="${PROMPT_PICK_SEED:-}"

# ---------- Sampling ----------
RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
TRUE_CFG_SCALE="${TRUE_CFG_SCALE:-4.0}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:- }"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
SEED="${SEED:-}"
TORCH_DTYPE="${TORCH_DTYPE:-bf16}"
ENABLE_VAE_TILING="${ENABLE_VAE_TILING:-false}"
ENABLE_VAE_SLICING="${ENABLE_VAE_SLICING:-false}"
CPU_OFFLOAD="${CPU_OFFLOAD:-false}"

# ---------- Loop ----------
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-./outputs/qwen_mini_transformer_from_lora_fullft_zero2_stable_v1}"
SAMPLE_LOOP_DIR="${SAMPLE_LOOP_DIR:-./outputs/qwen_mini_transformer_sample_loop}"
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-300}"
IDLE_TIMEOUT_HOURS="${IDLE_TIMEOUT_HOURS:-6}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-0}"
GPU_FREE_MEM_THRESHOLD_MIB="${GPU_FREE_MEM_THRESHOLD_MIB:-1024}"
CLEANUP_MINI_SNAPSHOT="${CLEANUP_MINI_SNAPSHOT:-true}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

if [ ! -f "scripts/sample/sample_qwen_mini_from_plan.py" ]; then
    echo "ERROR: current directory $(pwd) is not the Z-Image project root, or sample_qwen_mini_from_plan.py is missing" >&2
    exit 1
fi

mkdir -p "${SAMPLE_LOOP_DIR}"
LOOP_LOG="${SAMPLE_LOOP_DIR}/sample_loop.log"
exec > >(tee -a "${LOOP_LOG}") 2>&1

echo "============================================================"
echo "[$(date +%F\ %T)] qwen_mini_transformer_sample_loop start, pid=$$"
echo " train output dir  : ${TRAIN_OUTPUT_DIR}"
echo " sample loop dir   : ${SAMPLE_LOOP_DIR}"
echo " model path        : ${MODEL_PATH}"
echo " pretrained lora   : ${PRETRAINED_LORA_PATH}"
echo " jsonl             : ${JSONL_PATH}"
echo " max folders       : ${MAX_PROMPT_FOLDERS}"
echo " prompt pick seed  : ${PROMPT_PICK_SEED:-<first-per-leaf>}"
echo " generation seed   : ${SEED:-<unfixed>}"
echo " poll interval     : ${POLL_INTERVAL_SEC}s"
echo " idle timeout      : ${IDLE_TIMEOUT_HOURS}h"
echo " max train steps   : ${MAX_TRAIN_STEPS}"
echo "============================================================"

LOCK_DIR="${SAMPLE_LOOP_DIR}/.loop.lockdir"

# Paths removed by the EXIT trap so a killed loop never leaves a half-written
# snapshot or a held sample lock for the next run to trip over.
CURRENT_SNAPSHOT=""
CURRENT_SAMPLE_LOCK=""
cleanup_on_exit() {
    [ -n "${CURRENT_SNAPSHOT}" ] && rm -rf "${CURRENT_SNAPSHOT}"
    [ -n "${CURRENT_SAMPLE_LOCK}" ] && rm -rf "${CURRENT_SAMPLE_LOCK}"
    rm -rf "${LOCK_DIR}"
}

# This output tree lives on a shared (GPFS) filesystem that several containers
# mount, so a bare pid is ambiguous: kill -0 only means anything on the pid's
# own host / PID namespace. Every lock therefore records host + pid.
MYHOST="$(hostname)"

write_lock_owner() {
    # host first, then pid: readers gate on pid, so a readable pid implies the
    # host is already recorded (no "owner not yet written" window).
    echo "${MYHOST}" > "$1/host"
    echo "$$" > "$1/pid"
}

# Is an mkdir-based lock dir still held?
#   same host  -> authoritative kill -0 on the recorded pid
#   other host -> we cannot inspect its processes, so treat it as held and
#                 never steal it (that is what let two loops run at once and
#                 race-delete each other's mini snapshot). LOOP_LOCK_TAKEOVER=1
#                 overrides, for when the other container is known to be gone.
# The pid read is retried so a just-created lock is not mistaken for free.
lock_is_held() {
    local lock="$1" pid="" host="" tries=0
    while [ "${tries}" -lt 10 ]; do
        pid="$(cat "${lock}/pid" 2>/dev/null || true)"
        [ -n "${pid}" ] && break
        tries=$((tries + 1))
        sleep 0.2
    done
    [ -n "${pid}" ] || return 1
    host="$(cat "${lock}/host" 2>/dev/null || true)"
    if [ "${host}" = "${MYHOST}" ]; then
        kill -0 "${pid}" 2>/dev/null
    else
        [ -z "${LOOP_LOCK_TAKEOVER:-}" ]
    fi
}

acquire_loop_lock() {
    if mkdir "${LOCK_DIR}" 2>/dev/null; then
        write_lock_owner "${LOCK_DIR}"
        trap cleanup_on_exit EXIT
        return
    fi

    if lock_is_held "${LOCK_DIR}"; then
        echo "[$(date +%F\ %T)] another qwen_mini_transformer_sample_loop holds the lock (host=$(cat "${LOCK_DIR}/host" 2>/dev/null), pid=$(cat "${LOCK_DIR}/pid" 2>/dev/null)), exit."
        echo "    if that container is gone, remove ${LOCK_DIR} or rerun with LOOP_LOCK_TAKEOVER=1."
        exit 1
    fi

    echo "[$(date +%F\ %T)] removing stale loop lock: ${LOCK_DIR}"
    rm -rf "${LOCK_DIR}"
    if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
        echo "[$(date +%F\ %T)] another qwen_mini_transformer_sample_loop acquired the lock, exit."
        exit 1
    fi
    write_lock_owner "${LOCK_DIR}"
    trap cleanup_on_exit EXIT
}
acquire_loop_lock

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
        if [ "${MAX_TRAIN_STEPS}" -gt 0 ] \
           && [ -n "${latest_step}" ] \
           && [ "${last_done}" -ge "${MAX_TRAIN_STEPS}" ]; then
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
    ckpt_weight="${ckpt_dir}/mini_transformer.pth"
    ckpt_config="${ckpt_dir}/mini_transformer_config.json"

    if [ ! -f "${ckpt_weight}" ] || [ ! -f "${ckpt_config}" ]; then
        echo "[$(date +%F\ %T)] ${ckpt_name} mini_transformer artifacts not ready yet, wait 30s..."
        sleep 30
        continue
    fi

    last_active_ts=$(date +%s)
    sample_dir="${SAMPLE_LOOP_DIR}/${ckpt_name}"
    # Snapshot dir tagged by host AND pid: two samplers (two loops, possibly in
    # different containers on the shared FS) must never share the same path, or
    # one's cleanup `rm -rf` deletes the weights the other is still loading ->
    # FileNotFoundError: No mini_transformer.pth found.
    snapshot_mini="${sample_dir}/_mini_snapshot.${MYHOST}.$$"
    mkdir -p "${sample_dir}"
    sample_lock_dir="${sample_dir}/.sample.lockdir"
    if ! mkdir "${sample_lock_dir}" 2>/dev/null; then
        if lock_is_held "${sample_lock_dir}"; then
            echo "[$(date +%F\ %T)] ${ckpt_name} is already being sampled (host=$(cat "${sample_lock_dir}/host" 2>/dev/null), pid=$(cat "${sample_lock_dir}/pid" 2>/dev/null)), wait ${POLL_INTERVAL_SEC}s..."
            sleep "${POLL_INTERVAL_SEC}"
            continue
        fi
        echo "[$(date +%F\ %T)] removing stale sample lock for ${ckpt_name}: ${sample_lock_dir}"
        rm -rf "${sample_lock_dir}"
        if ! mkdir "${sample_lock_dir}" 2>/dev/null; then
            echo "[$(date +%F\ %T)] ${ckpt_name} lock was acquired by another process, wait ${POLL_INTERVAL_SEC}s..."
            sleep "${POLL_INTERVAL_SEC}"
            continue
        fi
    fi
    write_lock_owner "${sample_lock_dir}"
    CURRENT_SAMPLE_LOCK="${sample_lock_dir}"

    # Drop snapshots left by *this host's* dead loops for this checkpoint, so a
    # hard kill cannot pile up multi-GB temp dirs. Only this host's pids are
    # checkable with kill -0, so never touch another container's snapshots.
    for stale_snap in "${sample_dir}"/_mini_snapshot."${MYHOST}".*; do
        [ -e "${stale_snap}" ] || continue
        stale_pid="${stale_snap##*.}"
        if [ "${stale_pid}" != "$$" ] && ! kill -0 "${stale_pid}" 2>/dev/null; then
            rm -rf "${stale_snap}"
        fi
    done

    CURRENT_SNAPSHOT="${snapshot_mini}"
    rm -rf "${snapshot_mini}"
    mkdir -p "${snapshot_mini}"
    if ! cp -L "${ckpt_weight}" "${snapshot_mini}/mini_transformer.pth" \
       || ! cp -L "${ckpt_config}" "${snapshot_mini}/mini_transformer_config.json"; then
        echo "[$(date +%F\ %T)] WARN: failed to snapshot ${ckpt_name}; skip this round"
        rm -rf "${snapshot_mini}" "${sample_lock_dir}"
        CURRENT_SNAPSHOT=""; CURRENT_SAMPLE_LOCK=""
        sleep 30
        continue
    fi

    SAMPLE_ARGS=(
        --model_path "${MODEL_PATH}"
        --lora_path "${PRETRAINED_LORA_PATH}"
        --mini_transformer_path "${snapshot_mini}"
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
    echo " mini source    : ${ckpt_dir}"
    echo " mini snapshot  : ${snapshot_mini}"
    echo " lora path      : ${PRETRAINED_LORA_PATH}"
    echo " output_dir     : ${sample_dir}"
    echo " visible GPUs   : ${CUDA_VISIBLE_DEVICES}  (NUM=${NUM_GPUS})"
    echo " master_port    : ${MASTER_PORT}"
    echo "============================================================"

    set +e
    accelerate launch \
        --num_processes "${NUM_GPUS}" \
        --num_machines 1 \
        --mixed_precision bf16 \
        --dynamo_backend no \
        --main_process_port "${MASTER_PORT}" \
        scripts/sample/sample_qwen_mini_from_plan.py \
            "${SAMPLE_ARGS[@]}" \
            2>&1 | tee "${sample_dir}/sample.log"
    sample_rc=${PIPESTATUS[0]}
    set -e

    if [ "${sample_rc}" -ne 0 ]; then
        echo "[$(date +%F\ %T)] sample FAILED (rc=${sample_rc}) on ${ckpt_name}; retry next round"
        if [ "${CLEANUP_MINI_SNAPSHOT}" = "true" ]; then
            rm -rf "${snapshot_mini}"
        fi
        rm -rf "${sample_lock_dir}"
        CURRENT_SNAPSHOT=""; CURRENT_SAMPLE_LOCK=""
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    echo "${latest_step}" > "${SAMPLE_LOOP_DIR}/.last_sampled"
    if [ "${CLEANUP_MINI_SNAPSHOT}" = "true" ]; then
        rm -rf "${snapshot_mini}"
    fi
    rm -rf "${sample_lock_dir}"
    CURRENT_SNAPSHOT=""; CURRENT_SAMPLE_LOCK=""
    echo "[$(date +%F\ %T)] === Done ${ckpt_name} ==="

    if [ "${MAX_TRAIN_STEPS}" -gt 0 ] && [ "${latest_step}" -ge "${MAX_TRAIN_STEPS}" ]; then
        echo "[$(date +%F\ %T)] reached MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS} after sampling, exit."
        break
    fi
done

echo "[$(date +%F\ %T)] qwen_mini_transformer_sample_loop exited gracefully."
