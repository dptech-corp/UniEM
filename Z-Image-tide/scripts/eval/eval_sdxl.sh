#!/usr/bin/env bash
# ============================================================
# SDXL 评估脚本  —  pretrained vs LoRA
# 复用 eval_lora 的采样计划，保证 prompt 完全一致
# ============================================================
# Usage:
#   bash scripts/eval/eval_sdxl.sh                  # 全流程
#   bash scripts/eval/eval_sdxl.sh  metrics         # 仅算指标
#   bash scripts/eval/eval_sdxl.sh  all  "0"        # 指定 GPU
# ============================================================
set -euo pipefail

PHASE="${1:-all}"
GPU="${2:-0}"

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- SDXL 模型 ----------
SDXL_MODEL_PATH="/instrument/micro_img/users/wn/checkpoint/sdxl"
SDXL_LORA_PATH="/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260317_pretrain_lora/sdxl_lora_img_p512_v3_detailed_caption_round2"
SDXL_VAE_PATH="/instrument/micro_img/users/wn/checkpoint/sdxl-vae-fp16-fix"

# ---------- 数据 ----------
JSONL_PATH="data/g3_combined_v4.jsonl"
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"

# ---------- 采样计划（复用 eval_lora 的） ----------
SAMPLING_PLAN="./outputs/eval_lora/sampling_plan.json"

# ---------- CLIP ----------
CLIP_MODEL_PATH="/instrument/micro_img/users/chenjiatian/code/PathDiff-main/clip-vit-large-patch14"

# ---------- 生成参数 ----------
RESOLUTION=512
NUM_INFERENCE_STEPS=50
GUIDANCE_SCALE=7.5
GUIDANCE_RESCALE=0.7
GEN_BATCH_SIZE=8
SEED=42

# ---------- 输出 ----------
OUTPUT_DIR="./outputs/eval_sdxl"

# ---- 激活 conda ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

echo "=========================================="
echo " SDXL Evaluation  (base vs LoRA)"
echo " phase       : ${PHASE}"
echo " GPU         : ${GPU}"
echo " SDXL model  : ${SDXL_MODEL_PATH}"
echo " SDXL LoRA   : ${SDXL_LORA_PATH}"
echo " resolution  : ${RESOLUTION}"
echo " output      : ${OUTPUT_DIR}"
echo "=========================================="

python eval_sdxl.py \
    --sdxl_model_path    "${SDXL_MODEL_PATH}" \
    --sdxl_lora_path     "${SDXL_LORA_PATH}" \
    --sdxl_vae_path      "${SDXL_VAE_PATH}" \
    --jsonl_path         "${JSONL_PATH}" \
    --data_root          "${DATA_ROOT}" \
    --output_dir         "${OUTPUT_DIR}" \
    --sampling_plan      "${SAMPLING_PLAN}" \
    --clip_model_path    "${CLIP_MODEL_PATH}" \
    --resolution         "${RESOLUTION}" \
    --num_inference_steps "${NUM_INFERENCE_STEPS}" \
    --guidance_scale     "${GUIDANCE_SCALE}" \
    --guidance_rescale   "${GUIDANCE_RESCALE}" \
    --gen_batch_size     "${GEN_BATCH_SIZE}" \
    --seed               "${SEED}" \
    --phase              "${PHASE}"
