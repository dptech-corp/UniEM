#!/usr/bin/env bash
# ============================================================
# Precompute VAE latents + text embeddings  ——  单卡 / 多卡通用
# ============================================================
# Usage:
#   bash scripts/precompute/precompute_multigpu.sh              # 自动检测所有可用 GPU
#   bash scripts/precompute/precompute_multigpu.sh 1            # 强制单卡（GPU 0）
#   bash scripts/precompute/precompute_multigpu.sh 4            # 使用 GPU 0,1,2,3
#   bash scripts/precompute/precompute_multigpu.sh 2 "4,5"      # 使用 GPU 4,5
# ============================================================
set -euo pipefail

# ---------- 可根据实际情况修改 ----------
CONDA_ENV="zimage"
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
METADATA_PATHS=(
    "data/g3_golden_subset_v4_converted.jsonl"
    "data/g3_0303uniset_v3_minus_golden_subset_v4_converted.jsonl"
)
CACHE_ROOT="/instrument/micro_img/users/wanghuihan/data/tide_cache"
RESOLUTION=512
SAVE_DTYPE="bf16"
MAX_SEQ_LEN=512
LOG_DIR="./logs"
# ----------------------------------------

# ---- 激活 conda 环境 ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"

# ---------- GPU 配置 ----------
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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

echo "=========================================="
echo " Precompute data  [${NUM_GPUS} GPU(s) — ${GPU_LIST}]"
echo " env        : ${CONDA_ENV}"
echo " cache_root : ${CACHE_ROOT}"
echo " resolution : ${RESOLUTION}"
echo " save_dtype : ${SAVE_DTYPE}"
echo "=========================================="

META_ARGS=()
for m in "${METADATA_PATHS[@]}"; do
    META_ARGS+=("${m}")
done

# 单卡不加 --multi_gpu，多卡才加
if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi

accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    ${MULTI_GPU_FLAG} \
    --mixed_precision bf16 \
    --dynamo_backend no \
    src_tide/precompute_data.py \
        --model_path          "${MODEL_PATH}" \
        --train_data_dir      "${DATA_ROOT}" \
        --metadata_paths      "${META_ARGS[@]}" \
        --cache_root          "${CACHE_ROOT}" \
        --resolution          "${RESOLUTION}" \
        --save_dtype          "${SAVE_DTYPE}" \
        --max_sequence_length "${MAX_SEQ_LEN}" \
        --multi_condition \
        --log_dir             "${LOG_DIR}"
