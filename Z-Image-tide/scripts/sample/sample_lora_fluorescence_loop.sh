#!/usr/bin/env bash
# ============================================================
# 荧光 LoRA 验证采样循环
#
# 监测 train_lora_fluorescence_classtag.sh 的输出目录，一旦出现更新的
# checkpoint，就快照它的 LoRA adapter 并跑一轮采样：把 jsonl 里 16 种
# class_tag 各采 N 张，拼成 contact_sheet.png。
#
# 训练脚本里 validation 是关掉的（验证会把 text encoder 搬回 GPU，24GB 装不下），
# 本脚本就是那个功能的旁路替代：独立进程、独立显存、不干扰训练。
#
# ⚠️ 需要一张【空闲】GPU。本脚本把「已用显存 < GPU_FREE_MEM_THRESHOLD_MIB」视为空闲，
#    训练占满所有卡时它只会一直轮询等待，不会去抢卡。典型用法是留一张卡给它：
#      bash scripts/train/train_lora_fluorescence_classtag.sh 3 "0,1,2"   # 训练用 0-2
#      bash scripts/sample/sample_lora_fluorescence_loop.sh   "3"          # 采样用 3
#    单卡机器上无法与训练并行，可在训练结束后再跑（会把所有留存的 ckpt 补采一遍）。
#
# Usage:
#   nohup bash scripts/sample/sample_lora_fluorescence_loop.sh > /dev/null 2>&1 &
#   disown
#   nohup bash scripts/sample/sample_lora_fluorescence_loop.sh "3" > /dev/null 2>&1 &
#
#   tail -f outputs/lora_fluorescence_sample_loop/sample_loop.log
#   column -t outputs/lora_fluorescence_sample_loop/summary.tsv
#
# 常用覆盖:
#   SAMPLES_PER_PROMPT=4 bash scripts/sample/sample_lora_fluorescence_loop.sh 3
#   POLL_INTERVAL_SEC=60 SAMPLE_BASE=false bash scripts/sample/sample_lora_fluorescence_loop.sh 3
#   TRAIN_OUTPUT_DIR=./outputs/xxx bash scripts/sample/sample_lora_fluorescence_loop.sh 3
#
# 输出布局:
#   outputs/lora_fluorescence_sample_loop/
#     ├── sample_loop.log        # 整个 loop 的总日志
#     ├── summary.tsv            # step / 时间 / 图数 / 耗时
#     ├── .last_sampled          # 最近采样完成的 step
#     ├── .loop.lock             # flock 防双开
#     ├── base/                  # 基座模型参考（SAMPLE_BASE=true 时，只跑一次）
#     └── checkpoint-XXXX/
#         ├── images/<slug>/NN.png
#         ├── contact_sheet.png  # 16 行 x N 列，左侧标注 class_tag
#         ├── prompts.json
#         ├── _lora_snapshot/    # 采样期间的 adapter 快照（成功后清理）
#         └── sample.log
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="${CONDA_ENV:-zimage}"

# ---------- 模型 / 数据 ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"
JSONL_PATH="${JSONL_PATH:-/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/data_info/0727fluorescence.jsonl}"
CAPTION_FIELD="${CAPTION_FIELD:-class_tag}"

# ---------- 采样超参（与训练/推理默认对齐）----------
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-2}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"          # 0 = 全部 16 种
RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-4.0}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-low quality, blurry, distorted, watermark, text overlay}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
# 固定 seed：同一 prompt 在不同 checkpoint 之间用同一批噪声，
# 这样 contact sheet 逐张翻过去，变化的只有模型本身。
SEED="${SEED:-42}"
CONTACT_SHEET_THUMB="${CONTACT_SHEET_THUMB:-256}"
# false = 顺序 offload，峰值约 12GB（默认，能塞进任何空闲的 24GB 卡）
# true  = 全部常驻显存，更快但要 ~20GB
NO_CPU_OFFLOAD="${NO_CPU_OFFLOAD:-false}"

# ---------- 循环 ----------
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-./outputs/lora_zimage_fluorescence_classtag_v1}"
SAMPLE_LOOP_DIR="${SAMPLE_LOOP_DIR:-./outputs/lora_fluorescence_sample_loop}"
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-300}"
IDLE_TIMEOUT_HOURS="${IDLE_TIMEOUT_HOURS:-6}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
GPU_FREE_MEM_THRESHOLD_MIB="${GPU_FREE_MEM_THRESHOLD_MIB:-1024}"
CLEANUP_LORA_SNAPSHOT="${CLEANUP_LORA_SNAPSHOT:-true}"
# 先采一轮基座模型作为对照（只跑一次，已有 _SUCCESS 则跳过）
SAMPLE_BASE="${SAMPLE_BASE:-true}"

# ============================================================
# 准备
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

SAMPLER="scripts/sample/sample_fluorescence_classtag.py"
if [ ! -f "${SAMPLER}" ]; then
    echo "ERROR: 找不到 ${SAMPLER}，当前目录 $(pwd) 可能不是项目根目录" >&2
    exit 1
fi
if [ ! -f "${JSONL_PATH}" ]; then
    echo "ERROR: 找不到 jsonl: ${JSONL_PATH}" >&2
    exit 1
fi

mkdir -p "${SAMPLE_LOOP_DIR}"
LOOP_LOG="${SAMPLE_LOOP_DIR}/sample_loop.log"
exec > >(tee -a "${LOOP_LOG}") 2>&1

echo "============================================================"
echo "[$(date +%F\ %T)] lora_fluorescence_sample_loop start, pid=$$"
echo " train output dir : ${TRAIN_OUTPUT_DIR}"
echo " sample loop dir  : ${SAMPLE_LOOP_DIR}"
echo " jsonl            : ${JSONL_PATH}  (caption=${CAPTION_FIELD})"
echo " samples/prompt   : ${SAMPLES_PER_PROMPT}"
echo " generation seed  : ${SEED}"
echo " sample base      : ${SAMPLE_BASE}"
echo " poll interval    : ${POLL_INTERVAL_SEC}s"
echo " idle timeout     : ${IDLE_TIMEOUT_HOURS}h"
echo " max train steps  : ${MAX_TRAIN_STEPS}"
echo "============================================================"

# 防双开
exec 200>"${SAMPLE_LOOP_DIR}/.loop.lock"
if ! flock -n 200; then
    echo "[$(date +%F\ %T)] another sample loop is already running, exit."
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

SUMMARY_TSV="${SAMPLE_LOOP_DIR}/summary.tsv"
if [ ! -s "${SUMMARY_TSV}" ]; then
    printf "step\ttimestamp\tnum_images\telapsed_sec\toutput_dir\n" > "${SUMMARY_TSV}"
fi

# ============================================================
# 工具函数
# ============================================================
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

build_sample_args() {
    # $1 = lora_path ("" 表示基座), $2 = output_dir
    SAMPLE_ARGS=(
        --model_path          "${MODEL_PATH}"
        --lora_path           "$1"
        --jsonl_path          "${JSONL_PATH}"
        --caption_field       "${CAPTION_FIELD}"
        --output_dir          "$2"
        --samples_per_prompt  "${SAMPLES_PER_PROMPT}"
        --max_prompts         "${MAX_PROMPTS}"
        --resolution          "${RESOLUTION}"
        --num_inference_steps "${NUM_INFERENCE_STEPS}"
        --guidance_scale      "${GUIDANCE_SCALE}"
        --negative_prompt     "${NEGATIVE_PROMPT}"
        --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
        --seed                "${SEED}"
        --contact_sheet_thumb "${CONTACT_SHEET_THUMB}"
    )
    if [ "${NO_CPU_OFFLOAD}" = "true" ] || [ "${NO_CPU_OFFLOAD}" = "1" ]; then
        SAMPLE_ARGS+=(--no_cpu_offload)
    fi
}

# 跑一轮采样；返回子进程 rc。$1=lora_path $2=output_dir $3=标签
run_sample_round() {
    local lora_path="$1" out_dir="$2" label="$3"
    local num_gpus master_port t0 t1
    num_gpus="$(visible_gpu_count)"
    master_port=$(( 32000 + ($$ % 10000) ))
    mkdir -p "${out_dir}"
    build_sample_args "${lora_path}" "${out_dir}"

    echo "============================================================"
    echo "[$(date +%F\ %T)] === Sampling ${label} ==="
    echo " lora_path    : ${lora_path:-<base model>}"
    echo " output_dir   : ${out_dir}"
    echo " visible GPUs : ${CUDA_VISIBLE_DEVICES}  (NUM=${num_gpus})"
    echo "============================================================"

    t0=$(date +%s)
    set +e
    accelerate launch \
        --num_processes "${num_gpus}" \
        --num_machines 1 \
        --mixed_precision bf16 \
        --dynamo_backend no \
        --main_process_port "${master_port}" \
        "${SAMPLER}" "${SAMPLE_ARGS[@]}" \
        2>&1 | tee "${out_dir}/sample.log"
    local rc=${PIPESTATUS[0]}
    set -e
    t1=$(date +%s)
    LAST_ROUND_ELAPSED=$(( t1 - t0 ))
    return ${rc}
}

append_summary() {
    local step="$1" out_dir="$2" elapsed="$3"
    local n
    n=$(find "${out_dir}/images" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')
    printf "%s\t%s\t%s\t%s\t%s\n" \
        "${step}" "$(date +%FT%T)" "${n}" "${elapsed}" "${out_dir}" >> "${SUMMARY_TSV}"
    echo "[summary] step=${step} images=${n} elapsed=${elapsed}s"
}

# ============================================================
# 基座参考（只跑一次）
# ============================================================
if [ "${SAMPLE_BASE}" = "true" ] && [ ! -f "${SAMPLE_LOOP_DIR}/base/_SUCCESS" ]; then
    refresh_visible_gpus
    if [ "$(visible_gpu_count)" -ge 1 ]; then
        if run_sample_round "" "${SAMPLE_LOOP_DIR}/base" "BASE (no LoRA)"; then
            append_summary "base" "${SAMPLE_LOOP_DIR}/base" "${LAST_ROUND_ELAPSED}"
        else
            echo "[$(date +%F\ %T)] WARN: base sampling failed, continue to checkpoint loop"
        fi
    else
        echo "[$(date +%F\ %T)] no free GPU for base sampling, skip (will not retry)"
    fi
fi

# ============================================================
# 主循环
# ============================================================
last_active_ts=$(date +%s)

while true; do
    refresh_visible_gpus
    NUM_GPUS="$(visible_gpu_count)"
    if [ "${NUM_GPUS}" -lt 1 ]; then
        echo "[$(date +%F\ %T)] no free GPU (训练可能占满了), wait ${POLL_INTERVAL_SEC}s..."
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
    ckpt_lora="${TRAIN_OUTPUT_DIR}/${ckpt_name}/lora_adapter"

    # 训练侧可能还在写盘，等 adapter 落地
    if [ ! -f "${ckpt_lora}/adapter_model.safetensors" ]; then
        echo "[$(date +%F\ %T)] ${ckpt_lora}/adapter_model.safetensors not ready yet, wait 30s..."
        sleep 30
        continue
    fi

    last_active_ts=$(date +%s)
    sample_dir="${SAMPLE_LOOP_DIR}/${ckpt_name}"
    snapshot_lora="${sample_dir}/_lora_snapshot"
    mkdir -p "${sample_dir}"

    # 快照 adapter：训练侧 CKPT_LIMIT 会删旧 checkpoint，采样耗时可能跨过删除窗口
    rm -rf "${snapshot_lora}"
    if ! cp -rL "${ckpt_lora}" "${snapshot_lora}" 2>/dev/null; then
        echo "[$(date +%F\ %T)] WARN: snapshot ${ckpt_lora} 失败（可能已被训练侧删除）；跳过本轮"
        rm -rf "${snapshot_lora}"
        sleep 30
        continue
    fi
    if [ ! -f "${snapshot_lora}/adapter_config.json" ] \
       || [ ! -f "${snapshot_lora}/adapter_model.safetensors" ]; then
        echo "[$(date +%F\ %T)] WARN: ${ckpt_lora} 快照不完整；跳过本轮"
        rm -rf "${snapshot_lora}"
        sleep 30
        continue
    fi

    set +e
    run_sample_round "${snapshot_lora}" "${sample_dir}" "${ckpt_name}"
    sample_rc=$?
    set -e

    if [ "${sample_rc}" -ne 0 ]; then
        echo "[$(date +%F\ %T)] sample FAILED (rc=${sample_rc}) on ${ckpt_name}; 下轮重试"
        if [ "${CLEANUP_LORA_SNAPSHOT}" = "true" ]; then
            rm -rf "${snapshot_lora}"
        fi
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    append_summary "${latest_step}" "${sample_dir}" "${LAST_ROUND_ELAPSED}"
    echo "${latest_step}" > "${SAMPLE_LOOP_DIR}/.last_sampled"
    if [ "${CLEANUP_LORA_SNAPSHOT}" = "true" ]; then
        rm -rf "${snapshot_lora}"
    fi
    echo "[$(date +%F\ %T)] === Done ${ckpt_name} (${LAST_ROUND_ELAPSED}s) ==="

    if [ "${latest_step}" -ge "${MAX_TRAIN_STEPS}" ]; then
        echo "[$(date +%F\ %T)] reached MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS} after sampling, exit."
        break
    fi
done

echo "[$(date +%F\ %T)] lora_fluorescence_sample_loop exited gracefully."
