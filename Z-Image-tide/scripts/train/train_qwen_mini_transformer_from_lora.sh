#!/usr/bin/env bash
# ============================================================
# Qwen-Image Mini Transformer Full FT (init from trained LoRA)
# ============================================================
# Usage:
#   bash scripts/train/train_qwen_mini_transformer_from_lora.sh
#   bash scripts/train/train_qwen_mini_transformer_from_lora.sh 1
#   bash scripts/train/train_qwen_mini_transformer_from_lora.sh 2 "4,5"
#
# 产物：
#   输出目录下会保存 mini_transformer.pth，可直接给后续
#   src_qwen_tide/train_qwen_tide.py 的 depth/mask 分支使用。
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/Qwen-Image}"
PRETRAINED_LORA_REL="${PRETRAINED_LORA_REL:-outputs/qwen_image_lora_0428uniset_v4_promptmix_v1/checkpoint-29952}"

# ---------- 数据 ----------
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
METADATA_PATH="${METADATA_PATH:-data/0428uniset_v4.jsonl}"
CAPTION_FIELD="${CAPTION_FIELD:-}"
CAPTION_FIELD_MIX="${CAPTION_FIELD_MIX:-structural_prompt_gpt:0.65,detailed_caption_gpt:0.15,detailed_caption:0.15,tag_prompt_gpt:0.05}"
TEXT_EMBED_CACHE_DIR="${TEXT_EMBED_CACHE_DIR:-../../data/lora_cache/qwen_0428uniset_v4_text_embeddings_bf16}"

# ---------- 训练超参 ----------
RESOLUTION=512
BATCH_SIZE=1
TARGET_GLOBAL_BATCH=1
TARGET_TOTAL_STEPS=500000
TOTAL_SAMPLES=60000
LR=5e-5
LR_SCHEDULER="constant"
LR_WARMUP=500
SEED=42
MAX_SEQUENCE_LENGTH=512
MAX_GRAD_NORM=0.5

# ---------- Mini transformer ----------
# Qwen-Image 60 blocks, 均匀取 10 层
NUM_MINI_LAYERS=10
MINI_TARGET_LAYER_IDS=(0 6 12 18 24 30 36 42 48 54)

# ---------- 精度 / 性能 ----------
MIXED_PRECISION="bf16"
DATALOADER_WORKERS=4
GRADIENT_CHECKPOINTING=true
USE_8BIT_ADAM="${USE_8BIT_ADAM:-true}"
USE_DEEPSPEED_ZERO2="${USE_DEEPSPEED_ZERO2:-true}"

# ---------- 时间步采样 ----------
WEIGHTING_SCHEME="none"

# ---------- 分层采样（按 subcategory 加权） ----------
STRATIFIED_SAMPLING=true
SAMPLING_ALPHA=0.5
SAMPLING_MIN_COUNT=10

# ---------- 输出 ----------
EXP_NAME="${EXP_NAME:-qwen_mini_transformer_from_lora_fullft_zero2_stable_v1}"

# ---------- 日志 ----------
REPORT_TO="swanlab"
EXPERIMENT_NAME="${EXP_NAME}"
TRACKER_PROJECT="qwen_image_mini"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_SAMPLES=1000
CKPT_LIMIT=3
VALIDATION_SAMPLES=1000
RESUME="${RESUME:-}"

# ---------- 验证 ----------
ENABLE_VALIDATION=false
VALIDATION_RESOLUTION=512
VALIDATION_INFERENCE_STEPS=50
VALIDATION_TRUE_CFG_SCALE=4.0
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

if [[ "${PRETRAINED_LORA_REL}" = /* ]]; then
    PRETRAINED_LORA_PATH="${PRETRAINED_LORA_REL}"
else
    PRETRAINED_LORA_PATH="${PROJECT_DIR}/${PRETRAINED_LORA_REL}"
fi
OUTPUT_DIR="${PROJECT_DIR}/outputs/${EXP_NAME}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${PROJECT_DIR}/configs/deepspeed_zero2_bf16.json}"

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

if [ -z "${CUDA_HOME:-}" ]; then
    if [ -x "/usr/local/cuda/bin/nvcc" ]; then
        export CUDA_HOME="/usr/local/cuda"
    else
        CUDA_HOME_FROM_NVCC="$(dirname "$(dirname "$(command -v nvcc 2>/dev/null || true)")")"
        if [ -n "${CUDA_HOME_FROM_NVCC}" ] && [ -x "${CUDA_HOME_FROM_NVCC}/bin/nvcc" ]; then
            export CUDA_HOME="${CUDA_HOME_FROM_NVCC}"
        fi
    fi
fi
if [ -z "${CUDA_HOME:-}" ]; then
    export CUDA_HOME="/usr/local/cuda"
fi
if [ -n "${CUDA_HOME:-}" ]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
    export CUDACXX="${CUDA_HOME}/bin/nvcc"
fi
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/deepspeed_triton_cache_${USER:-root}}"
mkdir -p "${TRITON_CACHE_DIR}"

echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"
echo "CUDA_HOME: ${CUDA_HOME:-<unset>}"
echo "NVCC: $(command -v nvcc || true)"
echo "TRITON_CACHE_DIR: ${TRITON_CACHE_DIR}"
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

ACCELERATE_ARGS=(
    --num_processes "${NUM_GPUS}"
    --num_machines 1
)

if [ "${NUM_GPUS}" -gt 1 ] && [ "${USE_DEEPSPEED_ZERO2}" = "true" ]; then
    if [ ! -f "${DEEPSPEED_CONFIG}" ]; then
        echo "ERROR: DeepSpeed ZeRO-2 配置不存在: ${DEEPSPEED_CONFIG}" >&2
        exit 1
    fi
    python - <<'PY'
import importlib.util
import sys

if importlib.util.find_spec("deepspeed") is None:
    print("ERROR: USE_DEEPSPEED_ZERO2=true 但当前环境没有安装 deepspeed", file=sys.stderr)
    sys.exit(1)
PY
    DIST_BACKEND="deepspeed_zero2"
    USE_8BIT_ADAM="${USE_8BIT_ADAM_WITH_DEEPSPEED:-false}"
    ACCELERATE_ARGS+=(--use_deepspeed --deepspeed_config_file "${DEEPSPEED_CONFIG}")
elif [ "${NUM_GPUS}" -gt 1 ]; then
    DIST_BACKEND="ddp"
    ACCELERATE_ARGS+=(--multi_gpu)
else
    DIST_BACKEND="single_gpu"
fi

ACCELERATE_ARGS+=(
    --mixed_precision "${MIXED_PRECISION}"
    --dynamo_backend no
)

echo "=========================================="
echo " Qwen-Image Mini Transformer Full FT"
echo " GPUs          : ${NUM_GPUS} (${GPU_LIST})"
echo " env           : ${CONDA_ENV}"
echo " exp           : ${EXP_NAME}"
echo " output        : ${OUTPUT_DIR}"
echo " model         : ${MODEL_PATH}"
echo " pretrained_lora: ${PRETRAINED_LORA_PATH}"
echo " dist backend  : ${DIST_BACKEND}"
if [ "${DIST_BACKEND}" = "deepspeed_zero2" ]; then
    echo " deepspeed cfg : ${DEEPSPEED_CONFIG}"
fi
echo " mini layers   : ${NUM_MINI_LAYERS}  (${MINI_TARGET_LAYER_IDS[*]})"
echo " batch/gpu     : ${BATCH_SIZE}  x ${GRAD_ACCUM} accum"
echo " global batch  : ${EFFECTIVE_BATCH}  (target ${TARGET_GLOBAL_BATCH})"
echo " target mode   : ${TARGET_MODE}"
echo " total samples : ${PLANNED_SAMPLES}"
echo " max_steps     : ${MAX_STEPS}"
echo " resume        : ${RESUME:-<none>}"
echo " lr            : ${LR}"
echo " max_grad_norm : ${MAX_GRAD_NORM}"
echo " mixed_prec    : ${MIXED_PRECISION}"
echo " grad_ckpt     : ${GRADIENT_CHECKPOINTING}"
echo " 8bit_adam     : ${USE_8BIT_ADAM}"
echo " text cache    : ${TEXT_EMBED_CACHE_DIR:-<disabled>}"
echo " caption mix   : ${CAPTION_FIELD_MIX:-<disabled>}"
echo " validation    : ${ENABLE_VALIDATION}  (steps=${VALIDATION_STEPS})"
echo " stratified    : ${STRATIFIED_SAMPLING}  (alpha=${SAMPLING_ALPHA}, min_count=${SAMPLING_MIN_COUNT})"
echo "=========================================="

# ---- 构建可选参数 ----
OPTIONAL_ARGS=()

if [ "${GRADIENT_CHECKPOINTING}" = "true" ]; then
    OPTIONAL_ARGS+=(--gradient_checkpointing)
fi

if [ "${USE_8BIT_ADAM}" = "true" ]; then
    OPTIONAL_ARGS+=(--use_8bit_adam)
fi

if [ "${STRATIFIED_SAMPLING}" = "true" ]; then
    OPTIONAL_ARGS+=(--stratified_sampling --sampling_alpha "${SAMPLING_ALPHA}" --sampling_min_count "${SAMPLING_MIN_COUNT}")
fi

if [ -n "${RESUME}" ]; then
    OPTIONAL_ARGS+=(--resume_from_checkpoint "${RESUME}")
fi

if [ "${VALIDATE_AT_START}" = "true" ]; then
    OPTIONAL_ARGS+=(--validate_at_start)
fi

if [ -n "${CAPTION_FIELD}" ]; then
    OPTIONAL_ARGS+=(--caption_field "${CAPTION_FIELD}")
fi

if [ -n "${CAPTION_FIELD_MIX}" ]; then
    OPTIONAL_ARGS+=(--caption_field_mix "${CAPTION_FIELD_MIX}")
fi

if [ -n "${TEXT_EMBED_CACHE_DIR}" ]; then
    OPTIONAL_ARGS+=(--text_embed_cache_dir "${TEXT_EMBED_CACHE_DIR}")
fi

# ---- 启动训练 ----
accelerate launch \
    "${ACCELERATE_ARGS[@]}" \
    src_qwen_tide/train_qwen_mini_transformer.py \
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
        --max_grad_norm           "${MAX_GRAD_NORM}" \
        --seed                    "${SEED}" \
        --max_sequence_length     "${MAX_SEQUENCE_LENGTH}" \
        --num_mini_layers         "${NUM_MINI_LAYERS}" \
        --mini_target_layer_ids   "${MINI_TARGET_LAYER_IDS[@]}" \
        --weighting_scheme        "${WEIGHTING_SCHEME}" \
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
        --validation_true_cfg_scale "${VALIDATION_TRUE_CFG_SCALE}" \
        "${OPTIONAL_ARGS[@]}"
