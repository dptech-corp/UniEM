#!/usr/bin/env bash
# ============================================================
# Z-Image TIDE Training  ——  单卡 / 多卡通用
# ============================================================
# Usage:
#   bash scripts/train/train_tide.sh              # 自动检测所有可用 GPU
#   bash scripts/train/train_tide.sh 1            # 强制单卡（GPU 0）
#   bash scripts/train/train_tide.sh 4            # 使用 GPU 0,1,2,3
#   bash scripts/train/train_tide.sh 2 "4,5"      # 使用 GPU 4,5
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"

# ---------- 数据 ----------
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
META_A="data/g3_golden_subset_v4_converted.jsonl"
META_B="data/g3_0303uniset_v3_minus_golden_subset_v4_converted.jsonl"

# ---------- 缓存（须先用 precompute_multigpu.sh 生成） ----------
CACHE_ROOT="/instrument/micro_img/users/wanghuihan/data/tide_cache"

# ---------- 训练超参 ----------
RESOLUTION=512
BATCH_SIZE=2
GRAD_ACCUM=1
TOTAL_SAMPLES=200000          # 总样本数（不随 batch_size 变化）
MAX_STEPS=$(( TOTAL_SAMPLES / (BATCH_SIZE * GRAD_ACCUM) ))
LR=1e-4
LR_SCHEDULER="linear"
LR_WARMUP=500
P_SPLIT=0.5
SEED=42

# ---------- LoRA ranks ----------
LORA_RANK_IMAGE=32
LORA_RANK_DEPTH=64
LORA_RANK_MASK=64

# ---------- TAN ----------
NUM_TAN_LAYERS=10

# ---------- 精度 / 性能 ----------
MIXED_PRECISION="bf16"
DATALOADER_WORKERS=4
GRADIENT_CHECKPOINTING=false  # A100-80G 显存充裕，关闭以加速 ~20-30%
USE_VAE_CACHE=false            # true: 用预算好的 latent cache (快但丢失随机缩放/裁剪增强)
                               # false: 在线 VAE 编码 (保留全部数据增强)

# ---------- 噪声 ----------
PYRAMID_NOISE=""          # 加 "--pyramid_noise" 启用
NOISE_OFFSET=0.0

# ---------- 输出 ----------
EXP_NAME="tide_zimage_v1"
OUTPUT_DIR="./outputs/${EXP_NAME}"

# ---------- 日志 ----------
REPORT_TO="swanlab"
EXPERIMENT_NAME="${EXP_NAME}"
TRACKER_PROJECT="z_image_tide"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_STEPS=50000
CKPT_LIMIT=3              # 最多保留几个 checkpoint
VALIDATION_STEPS=10000
RESUME=""                  # 填 "latest" 或具体 checkpoint 路径以断点续训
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
echo " Z-Image TIDE Training"
echo " GPUs        : ${NUM_GPUS} (${GPU_LIST})"
echo " env         : ${CONDA_ENV}"
echo " exp         : ${EXP_NAME}"
echo " output      : ${OUTPUT_DIR}"
echo " cache_root  : ${CACHE_ROOT}"
echo " batch/gpu   : ${BATCH_SIZE}  x ${GRAD_ACCUM} accum"
echo " max_steps   : ${MAX_STEPS}"
echo " lr          : ${LR}"
echo " p_split     : ${P_SPLIT}"
echo " mixed_prec  : ${MIXED_PRECISION}"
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

# ---- 启动训练 ----
accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    ${MULTI_GPU_FLAG} \
    --mixed_precision "${MIXED_PRECISION}" \
    --dynamo_backend no \
    src_tide/train_tide.py \
        --model_path              "${MODEL_PATH}" \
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
        ${OPTIONAL_ARGS}
