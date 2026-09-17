#!/usr/bin/env bash
# ============================================================
# Z-Image Base LoRA Fine-tuning  ——  单卡 / 多卡通用
# ============================================================
# Usage:
#   bash scripts/train/train_lora.sh              # 自动检测所有可用 GPU
#   bash scripts/train/train_lora.sh 1            # 强制单卡（GPU 0）
#   bash scripts/train/train_lora.sh 2 "4,5"      # 使用 GPU 4,5
#
# 日志：脚本自动把 stdout/stderr 同时输出到终端 + ${OUTPUT_DIR}/train_<时间戳>.log，
#       无需再配合 nohup > log 2>&1；后台运行用 `bash scripts/train/train_lora.sh ... &`。
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"

# ---------- 数据 ----------
# jsonl 中 images 字段为绝对路径，DATA_ROOT 仅作为后备（相对路径时使用）
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
METADATA_PATH="data/g3_0316uniset_v3.jsonl"

# ---------- 训练超参 ----------
RESOLUTION=512
BATCH_SIZE=4
TARGET_GLOBAL_BATCH=64        # 期望全局 batch（≈ SDXL LoRA 的 4×2×8=64）
TOTAL_SAMPLES=1920000         # 总样本数，对齐 SDXL LoRA（64 × 30000 steps）
LR=1e-4
LR_SCHEDULER="constant"       # LoRA 长训练更稳，避免 linear 后期 lr 过小
LR_WARMUP=500
SEED=42

# ---------- LoRA ----------
LORA_RANK=128
LORA_ALPHA=128                 # 通常设为与 rank 相同

# ---------- 精度 / 性能 ----------
MIXED_PRECISION="bf16"
DATALOADER_WORKERS=4
GRADIENT_CHECKPOINTING=false  # A100-80G 显存充裕，可关闭加速

# ---------- 噪声 ----------
PYRAMID_NOISE=""              # 加 "--pyramid_noise" 启用
NOISE_OFFSET=0.0

# ---------- 分层采样（按 subcategory 加权） ----------
STRATIFIED_SAMPLING=true      # true 启用，false 退回普通随机
SAMPLING_ALPHA=0.5            # 0=原始分布, 0.5=sqrt 平滑, 1.0=完全均衡
SAMPLING_MIN_COUNT=10         # 防止极少数类（1~3 条）被过度上采样

# ---------- 输出 ----------
EXP_NAME="lora_zimage_base_v2_stratified"
OUTPUT_DIR="./outputs/${EXP_NAME}"

# ---------- 日志 ----------
REPORT_TO="swanlab"
EXPERIMENT_NAME="${EXP_NAME}"
TRACKER_PROJECT="z_image_lora"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_SAMPLES=10000            # 每看过这么多样本保存一次
CKPT_LIMIT=3
VALIDATION_SAMPLES=10000      # 每看过这么多样本验证一次
RESUME=""                     # "latest" 自动续最新 ckpt；"" 表示从头；也可填具体路径

# ---------- 验证 ----------
VALIDATION_RESOLUTION=512
VALIDATION_INFERENCE_STEPS=50
VALIDATION_GUIDANCE_SCALE=4.0
# ----------------------------------------

# ---- 切到项目根目录 & 准备日志 ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"
if [ ! -f "src/zimage/__init__.py" ]; then
    echo "ERROR: 当前目录 $(pwd) 不是 Z-Image 项目根目录，请检查脚本路径" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${OUTPUT_DIR}/train_${TIMESTAMP}.log"

# 如果以前存在 train.log 普通文件（历史 nohup 留下的），改名保留再创建新 symlink
if [ -e "${OUTPUT_DIR}/train.log" ] && [ ! -L "${OUTPUT_DIR}/train.log" ]; then
    mv "${OUTPUT_DIR}/train.log" "${OUTPUT_DIR}/train_legacy_${TIMESTAMP}.log"
fi
ln -sfn "train_${TIMESTAMP}.log" "${OUTPUT_DIR}/train.log"

# ---- 关键：把本脚本的 stdout/stderr 同时导到日志文件和终端 ----
# 用 exec + tee 的方式，整个脚本（含子进程 accelerate/python）的输出都会被捕获。
# 之后 ctrl-c 仍可正常 SIGINT；后台运行用 `bash scripts/train/train_lora.sh ... &`。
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
# 行缓冲 stdout，避免 tqdm 进度条堆积后才落盘
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# NCCL：出错立即终止而不是 hang 到 30min 超时；调试时可改成 INFO
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# 某些多卡节点上 IB / P2P 会触发卡顿，如出现 hang 可尝试打开下面几行
# export NCCL_P2P_DISABLE=1
# export NCCL_IB_DISABLE=1

# ---------- 根据 GPU 数量动态计算 grad_accum & steps ----------
# 目标：有效全局 batch ≈ TARGET_GLOBAL_BATCH
#   effective_batch = BATCH_SIZE * NUM_GPUS * GRAD_ACCUM
PER_STEP_BATCH=$(( BATCH_SIZE * NUM_GPUS ))
GRAD_ACCUM=$(( (TARGET_GLOBAL_BATCH + PER_STEP_BATCH - 1) / PER_STEP_BATCH ))  # ceil div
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
echo " Z-Image Base LoRA Fine-tuning"
echo " GPUs        : ${NUM_GPUS} (${GPU_LIST})"
echo " env         : ${CONDA_ENV}"
echo " exp         : ${EXP_NAME}"
echo " output      : ${OUTPUT_DIR}"
echo " batch/gpu   : ${BATCH_SIZE}  x ${GRAD_ACCUM} accum"
echo " global batch: ${EFFECTIVE_BATCH}  (target ${TARGET_GLOBAL_BATCH})"
echo " total samples: ${TOTAL_SAMPLES}"
echo " max_steps   : ${MAX_STEPS}"
echo " lr          : ${LR}"
echo " lora_rank   : ${LORA_RANK}"
echo " lora_alpha  : ${LORA_ALPHA}"
echo " mixed_prec  : ${MIXED_PRECISION}"
echo " stratified  : ${STRATIFIED_SAMPLING}  (alpha=${SAMPLING_ALPHA}, min_count=${SAMPLING_MIN_COUNT})"
echo "=========================================="

# ---- 构建可选参数 ----
OPTIONAL_ARGS=""

if [ "${GRADIENT_CHECKPOINTING}" = "true" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --gradient_checkpointing"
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

# ---- 启动训练 ----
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
        --validate_at_start \
        ${OPTIONAL_ARGS}
