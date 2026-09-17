#!/usr/bin/env bash
# ============================================================
# Z-Image Mini Transformer Full FT (init from trained LoRA)
# ============================================================
# Usage:
#   bash scripts/train/train_mini_transformer_from_lora.sh              # 自动检测所有可用 GPU
#   bash scripts/train/train_mini_transformer_from_lora.sh 1            # 强制单卡（GPU 0）
#   bash scripts/train/train_mini_transformer_from_lora.sh 2 "4,5"      # 使用 GPU 4,5
#
# 产物：
#   输出目录下会保存 mini_transformer.pth，可直接给后续
#   src_tide/train_tide.py 的 --mini_transformer_path 使用。
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"
PRETRAINED_LORA_REL="outputs/lora_zimage_base_v2_stratified"

# ---------- 数据 ----------
# jsonl 中 images 字段为绝对路径时，DATA_ROOT 仅作为后备
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
METADATA_PATH="data/g3_0316uniset_v3.jsonl"

# ---------- 训练超参 ----------
RESOLUTION=512
BATCH_SIZE=1
TARGET_GLOBAL_BATCH=1
# 续训/固定 step 模式：非空时直接作为 --max_train_steps。
# 留空则按 TOTAL_SAMPLES / effective_batch 自动换算 step。
TARGET_TOTAL_STEPS=500000
TOTAL_SAMPLES=60000
LR=1e-4
LR_SCHEDULER="constant"
LR_WARMUP=500
SEED=42

# ---------- Mini transformer ----------
NUM_MINI_LAYERS=10
MINI_TARGET_LAYER_IDS=(0 1 2 3 4 5 6 7 8 9)

# ---------- 精度 / 性能 ----------
MIXED_PRECISION="bf16"
DATALOADER_WORKERS=4
GRADIENT_CHECKPOINTING=true
USE_8BIT_ADAM=true

# ---------- 噪声 ----------
PYRAMID_NOISE=""
NOISE_OFFSET=0.0

# ---------- 分层采样（按 subcategory 加权） ----------
STRATIFIED_SAMPLING=true
SAMPLING_ALPHA=0.5
SAMPLING_MIN_COUNT=10

# ---------- 输出 ----------
EXP_NAME="mini_transformer_from_lora_front10_fullft_v1"

# ---------- 日志 ----------
REPORT_TO="swanlab"
EXPERIMENT_NAME="${EXP_NAME}"
TRACKER_PROJECT="z_image_mini"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_SAMPLES=1000
CKPT_LIMIT=3
VALIDATION_SAMPLES=1000
RESUME="latest"

# ---------- 验证 ----------
ENABLE_VALIDATION=false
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

# ---------- 多卡稳定性环境变量 ----------
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# ---------- 根据 GPU 数量动态计算 grad_accum ----------
# 目标：有效全局 batch ≈ TARGET_GLOBAL_BATCH
#   effective_batch = BATCH_SIZE * NUM_GPUS * GRAD_ACCUM
PER_STEP_BATCH=$(( BATCH_SIZE * NUM_GPUS ))
GRAD_ACCUM=$(( (TARGET_GLOBAL_BATCH + PER_STEP_BATCH - 1) / PER_STEP_BATCH ))
if [ "${GRAD_ACCUM}" -lt 1 ]; then GRAD_ACCUM=1; fi

EFFECTIVE_BATCH=$(( PER_STEP_BATCH * GRAD_ACCUM ))
if [ -n "${TARGET_TOTAL_STEPS}" ]; then
    TARGET_MODE="steps"
    MAX_STEPS="${TARGET_TOTAL_STEPS}"
else
    TARGET_MODE="samples"
    MAX_STEPS=$(( (TOTAL_SAMPLES + EFFECTIVE_BATCH - 1) / EFFECTIVE_BATCH ))
fi
PLANNED_SAMPLES=$(( MAX_STEPS * EFFECTIVE_BATCH ))
CKPT_STEPS=$(( CKPT_SAMPLES / EFFECTIVE_BATCH ))
VALIDATION_STEPS=$(( VALIDATION_SAMPLES / EFFECTIVE_BATCH ))
if [ "${CKPT_STEPS}" -lt 1 ]; then CKPT_STEPS=1; fi
if [ "${VALIDATION_STEPS}" -lt 1 ]; then VALIDATION_STEPS=1; fi
if [ "${ENABLE_VALIDATION}" != "true" ]; then
    VALIDATION_STEPS=0
    VALIDATE_AT_START=false
fi

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi

echo "=========================================="
echo " Z-Image Mini Transformer Full FT"
echo " GPUs          : ${NUM_GPUS} (${GPU_LIST})"
echo " env           : ${CONDA_ENV}"
echo " exp           : ${EXP_NAME}"
echo " output        : ${OUTPUT_DIR}"
echo " pretrained_lora: ${PRETRAINED_LORA_PATH}"
echo " mini layers   : ${NUM_MINI_LAYERS}  (${MINI_TARGET_LAYER_IDS[*]})"
echo " batch/gpu     : ${BATCH_SIZE}  x ${GRAD_ACCUM} accum"
echo " global batch  : ${EFFECTIVE_BATCH}  (target ${TARGET_GLOBAL_BATCH})"
echo " target mode   : ${TARGET_MODE}"
echo " total samples : ${PLANNED_SAMPLES}"
echo " max_steps     : ${MAX_STEPS}"
echo " resume        : ${RESUME:-<none>}"
echo " lr            : ${LR}"
echo " mixed_prec    : ${MIXED_PRECISION}"
echo " grad_ckpt     : ${GRADIENT_CHECKPOINTING}"
echo " 8bit_adam     : ${USE_8BIT_ADAM}"
echo " validation    : ${ENABLE_VALIDATION}  (steps=${VALIDATION_STEPS}, at_start=${VALIDATE_AT_START})"
echo " stratified    : ${STRATIFIED_SAMPLING}  (alpha=${SAMPLING_ALPHA}, min_count=${SAMPLING_MIN_COUNT})"
echo "=========================================="

# ---- 构建可选参数 ----
OPTIONAL_ARGS=""

if [ "${GRADIENT_CHECKPOINTING}" = "true" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --gradient_checkpointing"
fi

if [ "${USE_8BIT_ADAM}" = "true" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --use_8bit_adam"
fi

if [ -n "${PYRAMID_NOISE}" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --pyramid_noise"
fi

if [ "${STRATIFIED_SAMPLING}" = "true" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --stratified_sampling --sampling_alpha ${SAMPLING_ALPHA} --sampling_min_count ${SAMPLING_MIN_COUNT}"
fi

if [ -n "${RESUME}" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --resume_from_checkpoint ${RESUME}"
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
    src_tide/train_mini_transformer.py \
        --model_path              "${MODEL_PATH}" \
        --pretrained_lora_path    "${PRETRAINED_LORA_PATH}" \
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
        --num_mini_layers         "${NUM_MINI_LAYERS}" \
        --mini_target_layer_ids   "${MINI_TARGET_LAYER_IDS[@]}" \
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
