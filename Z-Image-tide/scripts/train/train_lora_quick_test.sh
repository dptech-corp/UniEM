#!/usr/bin/env bash
# ============================================================
# Z-Image LoRA 快速验证脚本
# 训练前验证一次 → 训 200 步 → 再验证一次 → 停止
# 用于确认 flow matching 修复是否正确
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"

# ---------- 数据 ----------
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
METADATA_PATH="data/g3_0316uniset_v3.jsonl"

# ---------- 训练超参（短测试） ----------
RESOLUTION=512
BATCH_SIZE=6
GRAD_ACCUM=1
MAX_STEPS=200
LR=1e-4
LR_SCHEDULER="constant"
LR_WARMUP=0
SEED=42

# ---------- LoRA ----------
LORA_RANK=128
LORA_ALPHA=128

# ---------- 精度 / 性能 ----------
MIXED_PRECISION="bf16"
DATALOADER_WORKERS=4

# ---------- 输出 ----------
EXP_NAME="lora_quick_test"
OUTPUT_DIR="./outputs/${EXP_NAME}"

# ---------- 日志 ----------
REPORT_TO="swanlab"
EXPERIMENT_NAME="${EXP_NAME}"
TRACKER_PROJECT="z_image_lora"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_STEPS=9999999
CKPT_LIMIT=1

# ---------- 验证 ----------
VALIDATION_STEPS=200
VALIDATION_RESOLUTION=512
VALIDATION_INFERENCE_STEPS=50
VALIDATION_GUIDANCE_SCALE=4.0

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
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"
if [ ! -f "src/zimage/__init__.py" ]; then
    echo "ERROR: 当前目录 $(pwd) 不是 Z-Image 项目根目录，请检查脚本路径" >&2
    exit 1
fi
echo "Working directory: $(pwd)"

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi

echo "=========================================="
echo " Z-Image LoRA Quick Test"
echo " GPUs        : ${NUM_GPUS} (${GPU_LIST})"
echo " max_steps   : ${MAX_STEPS}"
echo " validate at : step 0 (before training) + step ${VALIDATION_STEPS}"
echo " output      : ${OUTPUT_DIR}"
echo "=========================================="

accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    ${MULTI_GPU_FLAG} \
    --mixed_precision "${MIXED_PRECISION}" \
    --dynamo_backend no \
    src_lora/train_lora.py \
        --model_path              "${MODEL_PATH}" \
        --train_data_dir          "${DATA_ROOT}" \
        --metadata_path           "${METADATA_PATH}" \
        --resolution              "${RESOLUTION}" \
        --random_flip \
        --train_batch_size        "${BATCH_SIZE}" \
        --gradient_accumulation_steps "${GRAD_ACCUM}" \
        --max_train_steps         "${MAX_STEPS}" \
        --learning_rate           "${LR}" \
        --lr_scheduler            "${LR_SCHEDULER}" \
        --lr_warmup_steps         "${LR_WARMUP}" \
        --seed                    "${SEED}" \
        --lora_rank               "${LORA_RANK}" \
        --lora_alpha              "${LORA_ALPHA}" \
        --noise_offset            0.0 \
        --mixed_precision         "${MIXED_PRECISION}" \
        --allow_tf32 \
        --dataloader_num_workers  "${DATALOADER_WORKERS}" \
        --output_dir              "${OUTPUT_DIR}" \
        --report_to               "${REPORT_TO}" \
        --experiment_name         "${EXPERIMENT_NAME}" \
        --tracker_project_name    "${TRACKER_PROJECT}" \
        --checkpointing_steps     "${CKPT_STEPS}" \
        --checkpoints_total_limit "${CKPT_LIMIT}" \
        --validation_steps        "${VALIDATION_STEPS}" \
        --validation_resolution   "${VALIDATION_RESOLUTION}" \
        --validation_steps_inference "${VALIDATION_INFERENCE_STEPS}" \
        --validation_guidance_scale "${VALIDATION_GUIDANCE_SCALE}" \
        --validate_at_start

echo ""
echo "=========================================="
echo " 快速测试完成！检查验证图片："
echo "   step 0  :  ${OUTPUT_DIR}/validation-0/"
echo "   step 200:  ${OUTPUT_DIR}/validation-${VALIDATION_STEPS}/"
echo "=========================================="
