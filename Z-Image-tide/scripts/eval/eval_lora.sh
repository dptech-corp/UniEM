#!/usr/bin/env bash
# ============================================================
# Z-Image LoRA 评估脚本
# 对比 base model 与 LoRA model 的 gFID / CLIPScore
# ============================================================
# Usage:
#   bash scripts/eval/eval_lora.sh                        # 默认参数
#   bash scripts/eval/eval_lora.sh  metrics               # 仅计算指标（图已生成）
#   bash scripts/eval/eval_lora.sh  all  "0"              # 指定 GPU
# ============================================================
set -euo pipefail

PHASE="${1:-all}"          # all | generate | metrics
GPU="${2:-0}"

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"
LORA_PATH="./outputs/lora_zimage_base_v1/lora_adapter"

# ---------- 数据 ----------
JSONL_PATH="data/g3_combined_v4.jsonl"
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"

# ---------- CLIP ----------
CLIP_MODEL_PATH="/instrument/micro_img/users/chenjiatian/code/PathDiff-main/clip-vit-large-patch14"

# ---------- 评估参数 ----------
RESOLUTION=512
MAX_PER_SUBCAT=10
NUM_INFERENCE_STEPS=50
GUIDANCE_SCALE=4.0
SEED=42

# ---------- 输出 ----------
OUTPUT_DIR="./outputs/eval_lora"

# ---------- FID ----------
FID_BATCH_SIZE=64
CLIP_BATCH_SIZE=32
MIN_IMAGES_FOR_FID=8

# ---- 激活 conda 环境 ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

echo "=========================================="
echo " Z-Image LoRA Evaluation"
echo " phase       : ${PHASE}"
echo " GPU         : ${GPU}"
echo " model       : ${MODEL_PATH}"
echo " lora        : ${LORA_PATH}"
echo " resolution  : ${RESOLUTION}"
echo " max/subcat  : ${MAX_PER_SUBCAT}"
echo " output      : ${OUTPUT_DIR}"
echo "=========================================="

python eval_lora.py \
    --model_path         "${MODEL_PATH}" \
    --lora_path          "${LORA_PATH}" \
    --jsonl_path         "${JSONL_PATH}" \
    --data_root          "${DATA_ROOT}" \
    --output_dir         "${OUTPUT_DIR}" \
    --clip_model_path    "${CLIP_MODEL_PATH}" \
    --resolution         "${RESOLUTION}" \
    --max_per_subcat     "${MAX_PER_SUBCAT}" \
    --num_inference_steps "${NUM_INFERENCE_STEPS}" \
    --guidance_scale     "${GUIDANCE_SCALE}" \
    --seed               "${SEED}" \
    --phase              "${PHASE}" \
    --fid_batch_size     "${FID_BATCH_SIZE}" \
    --clip_batch_size    "${CLIP_BATCH_SIZE}" \
    --min_images_for_fid "${MIN_IMAGES_FOR_FID}" \
    --no_cpu_offload
