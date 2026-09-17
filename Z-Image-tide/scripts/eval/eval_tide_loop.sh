#!/usr/bin/env bash
# ============================================================
# Z-Image TIDE 验证循环脚本
# 监测 TIDE 训练输出目录，发现新 checkpoint 即用 torchrun/DDP
# 跑 eval_tide.py。
#
# 指标只使用 TIDE 生成的 image；depth/flow 和 mask 仅保存并拼接成
# image_ori | image | depth | mask 可视化图。
#
# Usage:
#   nohup bash scripts/eval/eval_tide_loop.sh > /dev/null 2>&1 &
#   disown
#
#   nohup bash scripts/eval/eval_tide_loop.sh "0,1,2,3" > /dev/null 2>&1 &
#
#   tail -f outputs/eval_tide_loop/eval_loop.log
#   column -t outputs/eval_tide_loop/summary.tsv
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 / 数据 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"
PRETRAINED_LORA_PATH="./outputs/lora_zimage_base_v2_stratified"
MINI_TRANSFORMER_PATH="./checkpoint-286500"
JSONL_PATH="data/g3_combined_v4.jsonl"
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
CLIP_MODEL_PATH="/instrument/micro_img/users/chenjiatian/code/PathDiff-main/clip-vit-large-patch14"
# 用 eval_common.py 生成：python eval_common.py --jsonl_path <数据.jsonl> --output ./outputs/sampling_plan.json
SAMPLING_PLAN="${SAMPLING_PLAN:-./outputs/sampling_plan.json}"

# ---------- 评估超参 ----------
RESOLUTION=512
NUM_INFERENCE_STEPS=50
GUIDANCE_SCALE=4.0
SEED=42
FID_BATCH_SIZE=64
CLIP_BATCH_SIZE=32
MIN_IMAGES_FOR_FID=8

# ---------- TIDE 结构参数（与 train_tide_mini_base_golden_fullcond.sh 对齐） ----------
LORA_RANK_IMAGE=32
LORA_RANK_DEPTH=64
LORA_RANK_MASK=64

# ---------- 监测 / 循环 ----------
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-./outputs/tide_zimage_image_lora_mini_base_golden_fullcond_v1}"
EVAL_LOOP_DIR="${EVAL_LOOP_DIR:-./outputs/eval_tide_loop}"
POLL_INTERVAL_SEC=300
IDLE_TIMEOUT_HOURS=6
# 0 表示不按 step 自动退出，只按 idle timeout 退出。
MAX_TRAIN_STEPS=0
GPU_FREE_MEM_THRESHOLD_MIB=1024
CLEANUP_TIDE_SNAPSHOT=true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

if [ ! -f "eval_tide.py" ]; then
    echo "ERROR: 当前目录 $(pwd) 不是 Z-Image 项目根目录" >&2
    exit 1
fi

if [ ! -f "${SAMPLING_PLAN}" ]; then
    echo "ERROR: sampling plan 不存在: ${SAMPLING_PLAN}" >&2
    exit 1
fi

mkdir -p "${EVAL_LOOP_DIR}"
LOOP_LOG="${EVAL_LOOP_DIR}/eval_loop.log"
exec > >(tee -a "${LOOP_LOG}") 2>&1

echo "============================================================"
echo "[$(date +%F\ %T)] eval_tide_loop start, pid=$$"
echo " train output dir : ${TRAIN_OUTPUT_DIR}"
echo " eval output dir  : ${EVAL_LOOP_DIR}"
echo " sampling plan    : ${SAMPLING_PLAN}"
echo " poll interval    : ${POLL_INTERVAL_SEC}s"
echo " idle timeout     : ${IDLE_TIMEOUT_HOURS}h"
echo " max train steps  : ${MAX_TRAIN_STEPS}"
echo "============================================================"

exec 200>"${EVAL_LOOP_DIR}/.loop.lock"
if ! flock -n 200; then
    echo "[$(date +%F\ %T)] another eval_tide_loop is already running, exit."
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

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

SUMMARY_TSV="${EVAL_LOOP_DIR}/summary.tsv"
SUMMARY_HEADER=$'step\ttimestamp\tfid_overall_tide\tclip_overall_tide'
if [ ! -s "${SUMMARY_TSV}" ]; then
    printf "%s\n" "${SUMMARY_HEADER}" > "${SUMMARY_TSV}"
elif ! python - "${SUMMARY_TSV}" "${SUMMARY_HEADER}" <<'PY'
import sys
path, expected = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as file:
    first = file.readline().rstrip("\n")
sys.exit(0 if first == expected else 1)
PY
then
    backup_path="${SUMMARY_TSV}.bak_$(date +%Y%m%d_%H%M%S)"
    mv "${SUMMARY_TSV}" "${backup_path}"
    printf "%s\n" "${SUMMARY_HEADER}" > "${SUMMARY_TSV}"
    echo "[init] backed up old summary schema to ${backup_path}"
fi

get_latest_step() {
    ls -d "${TRAIN_OUTPUT_DIR}"/checkpoint-* 2>/dev/null \
        | awk -F'checkpoint-' '{print $2}' \
        | grep -E '^[0-9]+$' \
        | sort -n \
        | tail -n 1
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

append_summary() {
    local step="$1"
    local results_path="$2"
    python - "$step" "$results_path" "${SUMMARY_TSV}" <<'PY'
import datetime
import json
import sys

step, results_path, out_tsv = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    with open(results_path, "r", encoding="utf-8") as file:
        overall = json.load(file).get("overall", {})
except Exception as exc:
    print(f"[summary] failed to read {results_path}: {exc}", flush=True)
    sys.exit(0)

def fmt(value):
    return "NA" if value is None else f"{value:.4f}"

row = "\t".join([
    str(step),
    datetime.datetime.now().isoformat(timespec="seconds"),
    fmt(overall.get("fid_tide")),
    fmt(overall.get("clip_tide")),
])
with open(out_tsv, "a", encoding="utf-8") as file:
    file.write(row + "\n")
print(f"[summary] appended: {row}", flush=True)
PY
}

snapshot_tide_checkpoint() {
    local ckpt_dir="$1"
    local snapshot_dir="$2"

    rm -rf "${snapshot_dir}"
    mkdir -p "${snapshot_dir}"

    for subdir in image_transformer_lora depth_transformer_lora mask_transformer_lora tan_modules; do
        if [ ! -d "${ckpt_dir}/${subdir}" ]; then
            echo "[$(date +%F\ %T)] ${ckpt_dir}/${subdir} not ready yet"
            rm -rf "${snapshot_dir}"
            return 1
        fi
        if ! cp -rL "${ckpt_dir}/${subdir}" "${snapshot_dir}/${subdir}" 2>/dev/null; then
            echo "[$(date +%F\ %T)] WARN: failed to copy ${ckpt_dir}/${subdir}"
            rm -rf "${snapshot_dir}"
            return 1
        fi
    done

    for path in \
        "${snapshot_dir}/image_transformer_lora/lora_weights.pth" \
        "${snapshot_dir}/depth_transformer_lora/lora_weights.pth" \
        "${snapshot_dir}/mask_transformer_lora/lora_weights.pth" \
        "${snapshot_dir}/tan_modules/tan_modules.pth"; do
        if [ ! -f "${path}" ]; then
            echo "[$(date +%F\ %T)] snapshot missing ${path}"
            rm -rf "${snapshot_dir}"
            return 1
        fi
    done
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
    last_done="$(cat "${EVAL_LOOP_DIR}/.last_evaluated" 2>/dev/null || echo 0)"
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
    last_active_ts=$(date +%s)

    eval_dir="${EVAL_LOOP_DIR}/${ckpt_name}"
    mkdir -p "${eval_dir}"
    snapshot_dir="${eval_dir}/_tide_snapshot"
    if ! snapshot_tide_checkpoint "${ckpt_dir}" "${snapshot_dir}"; then
        echo "[$(date +%F\ %T)] ${ckpt_name} TIDE artifacts not ready, wait 30s..."
        sleep 30
        continue
    fi

    MASTER_PORT=$(( 32000 + ($$ % 10000) ))

    echo "============================================================"
    echo "[$(date +%F\ %T)] === Evaluating ${ckpt_name} ==="
    echo " tide_path     : ${snapshot_dir}  (snapshot of ${ckpt_dir})"
    echo " output_dir    : ${eval_dir}"
    echo " sampling_plan : ${SAMPLING_PLAN}"
    echo " visible GPUs  : ${CUDA_VISIBLE_DEVICES}  (NUM=${NUM_GPUS})"
    echo " master_port   : ${MASTER_PORT}"
    echo "============================================================"

    set +e
    if [ "${NUM_GPUS}" -gt 1 ]; then
        torchrun \
            --standalone \
            --nproc_per_node="${NUM_GPUS}" \
            --master_port="${MASTER_PORT}" \
            eval_tide.py \
                --model_path             "${MODEL_PATH}" \
                --tide_checkpoint        "${snapshot_dir}" \
                --pretrained_lora_path   "${PRETRAINED_LORA_PATH}" \
                --mini_transformer_path  "${MINI_TRANSFORMER_PATH}" \
                --jsonl_path             "${JSONL_PATH}" \
                --data_root              "${DATA_ROOT}" \
                --sampling_plan          "${SAMPLING_PLAN}" \
                --output_dir             "${eval_dir}" \
                --clip_model_path        "${CLIP_MODEL_PATH}" \
                --resolution             "${RESOLUTION}" \
                --num_inference_steps    "${NUM_INFERENCE_STEPS}" \
                --guidance_scale         "${GUIDANCE_SCALE}" \
                --seed                   "${SEED}" \
                --phase                  all \
                --fid_batch_size         "${FID_BATCH_SIZE}" \
                --clip_batch_size        "${CLIP_BATCH_SIZE}" \
                --min_images_for_fid     "${MIN_IMAGES_FOR_FID}" \
                --lora_rank_image        "${LORA_RANK_IMAGE}" \
                --lora_rank_depth        "${LORA_RANK_DEPTH}" \
                --lora_rank_mask         "${LORA_RANK_MASK}" \
                2>&1 | tee "${eval_dir}/eval.log"
        eval_rc=${PIPESTATUS[0]}
    else
        python eval_tide.py \
            --model_path             "${MODEL_PATH}" \
            --tide_checkpoint        "${snapshot_dir}" \
            --pretrained_lora_path   "${PRETRAINED_LORA_PATH}" \
            --mini_transformer_path  "${MINI_TRANSFORMER_PATH}" \
            --jsonl_path             "${JSONL_PATH}" \
            --data_root              "${DATA_ROOT}" \
            --sampling_plan          "${SAMPLING_PLAN}" \
            --output_dir             "${eval_dir}" \
            --clip_model_path        "${CLIP_MODEL_PATH}" \
            --resolution             "${RESOLUTION}" \
            --num_inference_steps    "${NUM_INFERENCE_STEPS}" \
            --guidance_scale         "${GUIDANCE_SCALE}" \
            --seed                   "${SEED}" \
            --phase                  all \
            --fid_batch_size         "${FID_BATCH_SIZE}" \
            --clip_batch_size        "${CLIP_BATCH_SIZE}" \
            --min_images_for_fid     "${MIN_IMAGES_FOR_FID}" \
            --lora_rank_image        "${LORA_RANK_IMAGE}" \
            --lora_rank_depth        "${LORA_RANK_DEPTH}" \
            --lora_rank_mask         "${LORA_RANK_MASK}" \
            2>&1 | tee "${eval_dir}/eval.log"
        eval_rc=${PIPESTATUS[0]}
    fi
    set -e

    if [ "${eval_rc}" -ne 0 ]; then
        echo "[$(date +%F\ %T)] eval FAILED (rc=${eval_rc}) on ${ckpt_name}; sleep ${POLL_INTERVAL_SEC}s and retry next round"
        if [ "${CLEANUP_TIDE_SNAPSHOT}" = "true" ]; then
            rm -rf "${snapshot_dir}"
        fi
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    if [ -f "${eval_dir}/results.json" ]; then
        append_summary "${latest_step}" "${eval_dir}/results.json"
    else
        echo "[$(date +%F\ %T)] WARN: ${eval_dir}/results.json missing, skip summary append"
    fi
    echo "${latest_step}" > "${EVAL_LOOP_DIR}/.last_evaluated"

    if [ "${CLEANUP_TIDE_SNAPSHOT}" = "true" ]; then
        rm -rf "${snapshot_dir}"
    fi

    echo "[$(date +%F\ %T)] === Done ${ckpt_name} ==="

    if [ "${MAX_TRAIN_STEPS}" -gt 0 ] && [ "${latest_step}" -ge "${MAX_TRAIN_STEPS}" ]; then
        echo "[$(date +%F\ %T)] reached MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS} after eval, exit."
        break
    fi
done

echo "[$(date +%F\ %T)] eval_tide_loop exited gracefully."
