#!/usr/bin/env bash
# ============================================================
# Z-Image TIDE Training (image=LoRA, mini=base) —— 单卡 / 多卡通用
# ============================================================
# Usage:
#   bash scripts/train/train_tide_mini_base.sh              # 自动检测所有可用 GPU
#   bash scripts/train/train_tide_mini_base.sh 1            # 强制单卡（GPU 0）
#   bash scripts/train/train_tide_mini_base.sh 4            # 使用 GPU 0,1,2,3
#   bash scripts/train/train_tide_mini_base.sh 2 "4,5"      # 使用 GPU 4,5
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"
PRETRAINED_LORA_REL="outputs/lora_zimage_base_v2_stratified"
MINI_INIT_SOURCE="base"

# ---------- 数据 ----------
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
META_A="data/g3_golden_subset_v4_converted.jsonl"
META_B="data/g3_0303uniset_v3_minus_golden_subset_v4_converted.jsonl"

# ---------- 缓存（须先用 precompute_multigpu.sh 生成） ----------
CACHE_ROOT="/instrument/micro_img/users/wanghuihan/data/tide_cache"

# ---------- 训练超参 ----------
RESOLUTION=512
BATCH_SIZE=2
TARGET_GLOBAL_BATCH=64
TOTAL_SAMPLES=1920000
LR=1e-4
LR_SCHEDULER="constant_with_warmup"
LR_WARMUP=500
P_SPLIT=0.5
SEED=42

# ---------- LoRA ranks ----------
LORA_RANK_IMAGE=64
LORA_RANK_DEPTH=128
LORA_RANK_MASK=128

# ---------- TAN ----------
NUM_TAN_LAYERS=10

# ---------- 精度 / 性能 ----------
MIXED_PRECISION="bf16"
DATALOADER_WORKERS=4
GRADIENT_CHECKPOINTING=false
USE_VAE_CACHE=false

# ---------- 噪声 ----------
PYRAMID_NOISE=""
NOISE_OFFSET=0.0

# ---------- 输出 ----------
EXP_NAME="tide_zimage_image_lora_mini_base_v2"

# ---------- 日志 ----------
REPORT_TO="swanlab"
EXPERIMENT_NAME="${EXP_NAME}"
TRACKER_PROJECT="z_image_tide"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_SAMPLES=10000
CKPT_LIMIT=3
VALIDATION_SAMPLES=10000
RESUME=""

# ---------- 验证 ----------
VALIDATION_RESOLUTION=512
VALIDATION_INFERENCE_STEPS=50
VALIDATION_GUIDANCE_SCALE=4.0
VALIDATE_AT_START=true
# ----------------------------------------

# ---- 切到项目根目录 & 准备日志 ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"
if [ ! -f "src/zimage/__init__.py" ]; then
    echo "ERROR: 当前目录 $(pwd) 不是 Z-Image 项目根目录，请检查脚本路径" >&2
    exit 1
fi

PRETRAINED_LORA_PATH="${PROJECT_DIR}/${PRETRAINED_LORA_REL}"
OUTPUT_DIR="${PROJECT_DIR}/outputs/${EXP_NAME}"

if [ ! -d "${PRETRAINED_LORA_PATH}" ] && [ ! -f "${PRETRAINED_LORA_PATH}" ]; then
    echo "ERROR: 预训练 LoRA 路径不存在: ${PRETRAINED_LORA_PATH}" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${OUTPUT_DIR}/train_${TIMESTAMP}.log"

if [ -e "${OUTPUT_DIR}/train.log" ] && [ ! -L "${OUTPUT_DIR}/train.log" ]; then
    mv "${OUTPUT_DIR}/train.log" "${OUTPUT_DIR}/train_legacy_${TIMESTAMP}.log"
fi
ln -sfn "train_${TIMESTAMP}.log" "${OUTPUT_DIR}/train.log"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[$(date +%F\ %T)] logging to: ${LOG_FILE}"
echo "[$(date +%F\ %T)] symlink   : ${OUTPUT_DIR}/train.log -> train_${TIMESTAMP}.log"

# ---- 激活 conda 环境 ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"
echo "Working directory: $(pwd)"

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
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# ---------- 根据 GPU 数量动态计算 grad_accum & steps ----------
# 目标：有效全局 batch ≈ TARGET_GLOBAL_BATCH
#   effective_batch = BATCH_SIZE * NUM_GPUS * GRAD_ACCUM
PER_STEP_BATCH=$(( BATCH_SIZE * NUM_GPUS ))
GRAD_ACCUM=$(( (TARGET_GLOBAL_BATCH + PER_STEP_BATCH - 1) / PER_STEP_BATCH ))
if [ "${GRAD_ACCUM}" -lt 1 ]; then GRAD_ACCUM=1; fi

EFFECTIVE_BATCH=$(( PER_STEP_BATCH * GRAD_ACCUM ))
MAX_STEPS=$(( TOTAL_SAMPLES / EFFECTIVE_BATCH ))
CKPT_STEPS=$(( CKPT_SAMPLES / EFFECTIVE_BATCH ))
VALIDATION_STEPS=$(( VALIDATION_SAMPLES / EFFECTIVE_BATCH ))

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi

echo "=========================================="
echo " Z-Image TIDE Training"
echo " GPUs          : ${NUM_GPUS} (${GPU_LIST})"
echo " env           : ${CONDA_ENV}"
echo " exp           : ${EXP_NAME}"
echo " output        : ${OUTPUT_DIR}"
echo " cache_root    : ${CACHE_ROOT}"
echo " pretrained_lora: ${PRETRAINED_LORA_PATH}"
echo " mini_init     : ${MINI_INIT_SOURCE}"
echo " batch/gpu     : ${BATCH_SIZE}  x ${GRAD_ACCUM} accum"
echo " global batch  : ${EFFECTIVE_BATCH}  (target ${TARGET_GLOBAL_BATCH})"
echo " total samples : ${TOTAL_SAMPLES}"
echo " max_steps     : ${MAX_STEPS}"
echo " lr            : ${LR}"
echo " p_split       : ${P_SPLIT}"
echo " mixed_prec    : ${MIXED_PRECISION}"
echo "=========================================="

# ---- 构建可选参数 ----
OPTIONAL_ARGS=""

if [ "${GRADIENT_CHECKPOINTING}" = "true" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --gradient_checkpointing"
fi

if [ -n "${PYRAMID_NOISE}" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --pyramid_noise"
fi

if [ -n "${RESUME}" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --resume_from_checkpoint ${RESUME}"
fi

if [ "${USE_VAE_CACHE}" = "true" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --use_vae_cache"
fi

if [ "${VALIDATE_AT_START}" = "true" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --validate_at_start"
fi

# ---- 启动训练 ----
accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    ${MULTI_GPU_FLAG} \
    --mixed_precision "${MIXED_PRECISION}" \
    --dynamo_backend no \
    src_tide/train_tide.py \
        --model_path              "${MODEL_PATH}" \
        --pretrained_lora_path    "${PRETRAINED_LORA_PATH}" \
        --mini_init_source        "${MINI_INIT_SOURCE}" \
        --train_data_dir          "${DATA_ROOT}" \
        --metadata_root_a         "${META_A}" \
        --metadata_root_b         "${META_B}" \
        --cache_root              "${CACHE_ROOT}" \
        --resolution              "${RESOLUTION}" \
        --multi_condition \
        --train_batch_size        "${BATCH_SIZE}" \
        --gradient_accumulation_steps "${GRAD_ACCUM}" \
        --max_train_steps         "${MAX_STEPS}" \
        --learning_rate           "${LR}" \
        --lr_scheduler            "${LR_SCHEDULER}" \
        --lr_warmup_steps         "${LR_WARMUP}" \
        --p_split                 "${P_SPLIT}" \
        --seed                    "${SEED}" \
        --lora_rank_image         "${LORA_RANK_IMAGE}" \
        --lora_rank_depth         "${LORA_RANK_DEPTH}" \
        --lora_rank_mask          "${LORA_RANK_MASK}" \
        --num_tan_layers          "${NUM_TAN_LAYERS}" \
        --noise_offset            "${NOISE_OFFSET}" \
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
        ${OPTIONAL_ARGS}
