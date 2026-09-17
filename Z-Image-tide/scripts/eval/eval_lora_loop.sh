#!/usr/bin/env bash
# ============================================================
# Z-Image LoRA 验证循环脚本
# 监测 train_lora 输出目录，发现新 checkpoint 即用 torchrun + DDP
# 在所有可用 GPU 上跑一轮 eval_lora.py。
#
# Usage:
#   # 自动选空闲 GPU + 后台运行
#   nohup bash scripts/eval/eval_lora_loop.sh > /dev/null 2>&1 &
#   disown
#
#   # 显式指定 GPU
#   nohup bash scripts/eval/eval_lora_loop.sh "0,1,2,3" > /dev/null 2>&1 &
#
#   # 实时看日志
#   tail -f outputs/eval_lora_loop/eval_loop.log
#
#   # 看跨 checkpoint 趋势
#   column -t outputs/eval_lora_loop/summary.tsv
#
# 输出布局:
#   outputs/eval_lora/gen_base/    # 共享 base 图池（与 eval_lora.sh 共用）
#   outputs/eval_lora_loop/
#     ├── eval_loop.log            # 整个 loop 的总日志（tee 写入）
#     ├── summary.tsv              # 跨 checkpoint 汇总 (step / fid / clip)
#     ├── .last_evaluated          # 最近评估完成的 step
#     ├── .loop.lock               # flock 防双开
#     └── checkpoint-XXXX/
#         ├── gen_base -> ../../eval_lora/gen_base   (软链共享池)
#         ├── gen_lora/
#         ├── _lora_snapshot/      # eval 期间的 LoRA 快照（成功后清理）
#         ├── results.json
#         ├── sampling_plan.json
#         └── eval.log
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 / 数据（与 eval_lora.sh 对齐）----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"
JSONL_PATH="data/g3_combined_v4.jsonl"
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
CLIP_MODEL_PATH="/instrument/micro_img/users/chenjiatian/code/PathDiff-main/clip-vit-large-patch14"

# ---------- 评估超参（与 eval_lora.sh 对齐）----------
RESOLUTION=512
MAX_PER_SUBCAT=10
NUM_INFERENCE_STEPS=50
GUIDANCE_SCALE=4.0
SEED=42
FID_BATCH_SIZE=64
CLIP_BATCH_SIZE=32
MIN_IMAGES_FOR_FID=8

# ---------- 监测 / 循环 ----------
TRAIN_OUTPUT_DIR="./outputs/lora_zimage_base_v2_stratified"
EVAL_LOOP_DIR="./outputs/eval_lora_loop"
# 共享 base 图池：所有 checkpoint 评估时直接软链到这里。
# 必须保证此目录的图与 (model_path, jsonl, seed, max_per_subcat) 一致；
# 若目录不存在或为空，首轮 eval 会写入这里，后续轮自动复用。
SHARED_BASE_DIR="./outputs/eval_lora/gen_base"
POLL_INTERVAL_SEC=300            # 每 5 min 扫一次新 checkpoint
IDLE_TIMEOUT_HOURS=6             # 连续 6h 无新 checkpoint 自动退出
MAX_TRAIN_STEPS=30000            # 训练目标步数；评估到此后退出
GPU_FREE_MEM_THRESHOLD_MIB=1024  # 已用 < 1 GiB 视为空闲
# 评估完后是否清理 LoRA snapshot（节省磁盘）。设为 false 则保留以便复现。
CLEANUP_LORA_SNAPSHOT=true

# ============================================================
# 准备工作
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

if [ ! -f "eval_lora.py" ]; then
    echo "ERROR: 当前目录 $(pwd) 不是 Z-Image 项目根目录" >&2
    exit 1
fi

mkdir -p "${EVAL_LOOP_DIR}"

# 把 stdout/stderr 同时写入终端 + EVAL_LOOP_DIR/eval_loop.log
LOOP_LOG="${EVAL_LOOP_DIR}/eval_loop.log"
exec > >(tee -a "${LOOP_LOG}") 2>&1

echo "============================================================"
echo "[$(date +%F\ %T)] eval_lora_loop start, pid=$$"
echo " train output dir : ${TRAIN_OUTPUT_DIR}"
echo " eval output dir  : ${EVAL_LOOP_DIR}"
echo " poll interval    : ${POLL_INTERVAL_SEC}s"
echo " idle timeout     : ${IDLE_TIMEOUT_HOURS}h"
echo " max train steps  : ${MAX_TRAIN_STEPS}"
echo "============================================================"

# 防双开：拿不到锁就退出
exec 200>"${EVAL_LOOP_DIR}/.loop.lock"
if ! flock -n 200; then
    echo "[$(date +%F\ %T)] another eval_lora_loop is already running, exit."
    exit 1
fi

# ---------- conda ----------
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"

# ---------- GPU 选择（参数优先 + 自动检测空闲卡）----------
GPU_OVERRIDE="${1:-}"
if [ -n "${GPU_OVERRIDE}" ]; then
    export CUDA_VISIBLE_DEVICES="${GPU_OVERRIDE}"
    echo "[GPU] using user-specified GPUs: ${CUDA_VISIBLE_DEVICES}"
else
    # 已用显存 < 阈值的视为空闲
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

# 初始化 summary.tsv 表头（仅第一次）
SUMMARY_TSV="${EVAL_LOOP_DIR}/summary.tsv"
if [ ! -s "${SUMMARY_TSV}" ]; then
    printf "step\ttimestamp\tfid_overall_base\tfid_overall_lora\tclip_overall_base\tclip_overall_lora\n" > "${SUMMARY_TSV}"
fi

# 共享 base 池准备：不存在就 mkdir，存在就直接复用。
mkdir -p "${SHARED_BASE_DIR}"
shared_base_count=$(ls -1 "${SHARED_BASE_DIR}" 2>/dev/null | grep -c '\.png$' || true)
echo "[init] SHARED_BASE_DIR=${SHARED_BASE_DIR} (existing png=${shared_base_count})"

# ============================================================
# 工具函数
# ============================================================

# 返回最新 checkpoint 的 step（仅数字，找不到时返回空字符串）
get_latest_step() {
    ls -d "${TRAIN_OUTPUT_DIR}"/checkpoint-* 2>/dev/null \
        | awk -F'checkpoint-' '{print $2}' \
        | grep -E '^[0-9]+$' \
        | sort -n \
        | tail -n 1
}

# 重新检测可用 GPU 数（每轮调用前刷新一次，因为训练可能释放 / 占用卡）
refresh_visible_gpus() {
    if [ -n "${GPU_OVERRIDE}" ]; then
        # 显式指定模式不动，原样保留
        return
    fi
    mapfile -t FREE_GPUS < <(nvidia-smi --query-gpu=index,memory.used \
                             --format=csv,noheader,nounits 2>/dev/null \
                             | awk -F', *' -v th="${GPU_FREE_MEM_THRESHOLD_MIB}" \
                                 '$2 < th {print $1}')
    export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${FREE_GPUS[*]}")"
}

# 当前对 torch 可见的 GPU 数；CUDA_VISIBLE_DEVICES 为空时直接返回 0
visible_gpu_count() {
    if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
        echo 0
        return
    fi
    python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0
}

# 在 results.json 上追加一行 summary.tsv
append_summary() {
    local step="$1"
    local results_path="$2"
    python - "$step" "$results_path" "${SUMMARY_TSV}" <<'PY'
import json, sys, datetime
step, results_path, out_tsv = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    with open(results_path, "r", encoding="utf-8") as f:
        overall = json.load(f).get("overall", {})
except Exception as e:
    print(f"[summary] failed to read {results_path}: {e}", flush=True)
    sys.exit(0)

def fmt(x):
    return "NA" if x is None else f"{x:.4f}"

row = "\t".join([
    str(step),
    datetime.datetime.now().isoformat(timespec="seconds"),
    fmt(overall.get("fid_base")),
    fmt(overall.get("fid_lora")),
    fmt(overall.get("clip_base")),
    fmt(overall.get("clip_lora")),
])
with open(out_tsv, "a", encoding="utf-8") as f:
    f.write(row + "\n")
print(f"[summary] appended: {row}", flush=True)
PY
}

# ============================================================
# 主循环
# ============================================================

last_active_ts=$(date +%s)

while true; do
    # ---- 0) 刷新可用 GPU ----
    refresh_visible_gpus
    NUM_GPUS="$(visible_gpu_count)"
    if [ "${NUM_GPUS}" -lt 1 ]; then
        echo "[$(date +%F\ %T)] no GPU available (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}'), wait ${POLL_INTERVAL_SEC}s..."
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    # ---- 1) 找最新 checkpoint ----
    latest_step="$(get_latest_step)"
    last_done="$(cat "${EVAL_LOOP_DIR}/.last_evaluated" 2>/dev/null || echo 0)"
    last_done="${last_done:-0}"

    # ---- 2) 没有新 checkpoint -> 检查超时 -> 等待 ----
    if [ -z "${latest_step}" ] || [ "${latest_step}" -le "${last_done}" ]; then
        # 训练已到目标步数，且最新的也评估过 -> 收工退出
        if [ -n "${latest_step}" ] \
           && [ "${last_done}" -ge "${MAX_TRAIN_STEPS}" ]; then
            echo "[$(date +%F\ %T)] reached MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS}, exit."
            break
        fi
        # 长时间无变化 -> 退出
        idle_sec=$(( $(date +%s) - last_active_ts ))
        if [ "${idle_sec}" -gt $(( IDLE_TIMEOUT_HOURS * 3600 )) ]; then
            echo "[$(date +%F\ %T)] idle for $(( idle_sec / 60 )) min, exit."
            break
        fi
        echo "[$(date +%F\ %T)] latest=${latest_step:-<none>} last_done=${last_done}, sleep ${POLL_INTERVAL_SEC}s..."
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    # ---- 3) 有新 checkpoint -> 准备评估目录 + 快照 LoRA ----
    ckpt_name="checkpoint-${latest_step}"
    ckpt_lora="${TRAIN_OUTPUT_DIR}/${ckpt_name}/lora_adapter"

    # 训练侧可能仍在写入；等 adapter_model 安全着陆
    if [ ! -f "${ckpt_lora}/adapter_model.safetensors" ]; then
        echo "[$(date +%F\ %T)] ${ckpt_lora}/adapter_model.safetensors not ready yet, wait 30s..."
        sleep 30
        continue
    fi

    last_active_ts=$(date +%s)
    eval_dir="${EVAL_LOOP_DIR}/${ckpt_name}"
    mkdir -p "${eval_dir}"

    # 把 eval_dir/gen_base 软链到共享池：
    # - 若共享池已有完整 base 图 -> eval_lora.py 在 base phase 全部 skip
    # - 若共享池为空（首轮且用户没预先准备）-> 写入会落到共享池，后续轮自动复用
    ln -sfn "$(realpath "${SHARED_BASE_DIR}")" "${eval_dir}/gen_base"

    # 关键：把 lora_adapter 整个快照到 eval_dir/_lora_snapshot/，
    # 这样即使训练侧的 CKPT_LIMIT 把原 checkpoint 删了（长 eval 期间可能发生），
    # 我们仍能稳定读到 adapter_config.json + adapter_model.safetensors。
    snapshot_lora="${eval_dir}/_lora_snapshot"
    rm -rf "${snapshot_lora}"
    if ! cp -rL "${ckpt_lora}" "${snapshot_lora}" 2>/dev/null; then
        echo "[$(date +%F\ %T)] WARN: failed to snapshot ${ckpt_lora} (likely deleted by trainer); skip this round"
        rm -rf "${snapshot_lora}"
        sleep 30
        continue
    fi
    if [ ! -f "${snapshot_lora}/adapter_config.json" ] \
       || [ ! -f "${snapshot_lora}/adapter_model.safetensors" ]; then
        echo "[$(date +%F\ %T)] WARN: snapshot of ${ckpt_lora} incomplete; skip this round"
        rm -rf "${snapshot_lora}"
        sleep 30
        continue
    fi

    # 用 PID 派生端口避免和其他 torchrun 任务撞 master_port
    MASTER_PORT=$(( 30000 + ($$ % 10000) ))

    echo "============================================================"
    echo "[$(date +%F\ %T)] === Evaluating ${ckpt_name} ==="
    echo " lora_path     : ${snapshot_lora}  (snapshot of ${ckpt_lora})"
    echo " output_dir    : ${eval_dir}"
    echo " visible GPUs  : ${CUDA_VISIBLE_DEVICES}  (NUM=${NUM_GPUS})"
    echo " master_port   : ${MASTER_PORT}"
    echo "============================================================"

    # ---- 4) torchrun + DDP 启动评估 ----
    # 注意：用 set +e 兜住失败，避免 set -euo pipefail 让整个 loop 直接挂掉
    set +e
    if [ "${NUM_GPUS}" -gt 1 ]; then
        torchrun \
            --standalone \
            --nproc_per_node="${NUM_GPUS}" \
            --master_port="${MASTER_PORT}" \
            eval_lora.py \
                --model_path         "${MODEL_PATH}" \
                --lora_path          "${snapshot_lora}" \
                --jsonl_path         "${JSONL_PATH}" \
                --data_root          "${DATA_ROOT}" \
                --output_dir         "${eval_dir}" \
                --clip_model_path    "${CLIP_MODEL_PATH}" \
                --resolution         "${RESOLUTION}" \
                --max_per_subcat     "${MAX_PER_SUBCAT}" \
                --num_inference_steps "${NUM_INFERENCE_STEPS}" \
                --guidance_scale     "${GUIDANCE_SCALE}" \
                --seed               "${SEED}" \
                --phase              all \
                --fid_batch_size     "${FID_BATCH_SIZE}" \
                --clip_batch_size    "${CLIP_BATCH_SIZE}" \
                --min_images_for_fid "${MIN_IMAGES_FOR_FID}" \
                --no_cpu_offload \
                2>&1 | tee "${eval_dir}/eval.log"
        eval_rc=${PIPESTATUS[0]}
    else
        python eval_lora.py \
            --model_path         "${MODEL_PATH}" \
            --lora_path          "${snapshot_lora}" \
            --jsonl_path         "${JSONL_PATH}" \
            --data_root          "${DATA_ROOT}" \
            --output_dir         "${eval_dir}" \
            --clip_model_path    "${CLIP_MODEL_PATH}" \
            --resolution         "${RESOLUTION}" \
            --max_per_subcat     "${MAX_PER_SUBCAT}" \
            --num_inference_steps "${NUM_INFERENCE_STEPS}" \
            --guidance_scale     "${GUIDANCE_SCALE}" \
            --seed               "${SEED}" \
            --phase              all \
            --fid_batch_size     "${FID_BATCH_SIZE}" \
            --clip_batch_size    "${CLIP_BATCH_SIZE}" \
            --min_images_for_fid "${MIN_IMAGES_FOR_FID}" \
            --no_cpu_offload \
            2>&1 | tee "${eval_dir}/eval.log"
        eval_rc=${PIPESTATUS[0]}
    fi
    set -e

    if [ "${eval_rc}" -ne 0 ]; then
        echo "[$(date +%F\ %T)] eval FAILED (rc=${eval_rc}) on ${ckpt_name}; sleep ${POLL_INTERVAL_SEC}s and retry next round"
        # 失败时也清理 snapshot 释放磁盘
        if [ "${CLEANUP_LORA_SNAPSHOT}" = "true" ]; then
            rm -rf "${snapshot_lora}"
        fi
        sleep "${POLL_INTERVAL_SEC}"
        continue
    fi

    # ---- 5) 写 summary + 更新状态 + 清理 snapshot ----
    if [ -f "${eval_dir}/results.json" ]; then
        append_summary "${latest_step}" "${eval_dir}/results.json"
    else
        echo "[$(date +%F\ %T)] WARN: ${eval_dir}/results.json missing, skip summary append"
    fi
    echo "${latest_step}" > "${EVAL_LOOP_DIR}/.last_evaluated"

    if [ "${CLEANUP_LORA_SNAPSHOT}" = "true" ]; then
        rm -rf "${snapshot_lora}"
    fi

    echo "[$(date +%F\ %T)] === Done ${ckpt_name} ==="

    # 训练已到顶 -> 退出（最后一次评估已经做完，干净收工）
    if [ "${latest_step}" -ge "${MAX_TRAIN_STEPS}" ]; then
        echo "[$(date +%F\ %T)] reached MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS} after eval, exit."
        break
    fi
done

echo "[$(date +%F\ %T)] eval_lora_loop exited gracefully."
