#!/usr/bin/env bash
# ============================================================
# Qwen-Image TIDE Training (image=Qwen LoRA, mini=base, golden-only full condition)
# ============================================================
# Usage:
#   bash scripts/train/train_qwen_tide_mini_base_golden_fullcond.sh
#   bash scripts/train/train_qwen_tide_mini_base_golden_fullcond.sh 1
#   bash scripts/train/train_qwen_tide_mini_base_golden_fullcond.sh 2 "4,5"
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/Qwen-Image}"
PRETRAINED_QWEN_LORA_REL="${PRETRAINED_QWEN_LORA_REL:-outputs/qwen_image_lora_0428uniset_v4_promptmix_v1/checkpoint-29952}"
# mini transformer（depth/mask 分支预训练权重，来自 train_qwen_mini_transformer_from_lora.sh）
# 指向 run 目录时由 train_qwen_tide.py 自动解析最新 checkpoint；也可固定到某个 checkpoint-XXXXXX
MINI_TRANSFORMER_REL="${MINI_TRANSFORMER_REL:-outputs/qwen_mini_transformer_from_lora_fullft_zero2_stable_v1}"

# ---------- 数据 ----------
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
GOLDEN_SUBSET_META="${GOLDEN_SUBSET_META:-data/0506golden_subset.jsonl}"
SOURCE_META="${SOURCE_META:-${GOLDEN_SUBSET_META}}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_MIX_SPEC="${PROMPT_MIX_SPEC:-structural_prompt_gpt:0.65,detailed_caption_gpt:0.15,detailed_caption:0.15,tag_prompt_gpt:0.05}"
GENERATED_META_REL="${GENERATED_META_REL:-data/generated/qwen_$(basename "${SOURCE_META}" .jsonl)_promptmix_structural_gpt.jsonl}"

# ---------- 训练超参 ----------
RESOLUTION="${RESOLUTION:-512}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TARGET_GLOBAL_BATCH="${TARGET_GLOBAL_BATCH:-64}"
TOTAL_SAMPLES="${TOTAL_SAMPLES:-1920000}"
MAX_STEPS_OVERRIDE="${MAX_STEPS_OVERRIDE:-}"
LR="${LR:-1e-4}"
LR_SCHEDULER="${LR_SCHEDULER:-linear}"
LR_WARMUP="${LR_WARMUP:-500}"
SEED="${SEED:-42}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"

# ---------- LoRA ranks，对齐 Z-Image TIDE golden fullcond ----------
LORA_RANK_IMAGE="${LORA_RANK_IMAGE:-32}"
LORA_RANK_DEPTH="${LORA_RANK_DEPTH:-64}"
LORA_RANK_MASK="${LORA_RANK_MASK:-64}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"

# ---------- TAN ----------
NUM_TAN_LAYERS="${NUM_TAN_LAYERS:-10}"
TAN_HIDDEN_DIM="${TAN_HIDDEN_DIM:-256}"
TAN_KERNEL_SIZE="${TAN_KERNEL_SIZE:-1}"

# ---------- 精度 / 性能 ----------
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-4}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"
ENABLE_VAE_TILING="${ENABLE_VAE_TILING:-false}"
ENABLE_VAE_SLICING="${ENABLE_VAE_SLICING:-false}"
WEIGHTING_SCHEME="${WEIGHTING_SCHEME:-none}"

# ---------- 输出 / 日志 ----------
EXP_NAME="${EXP_NAME:-qwen_tide_image_lora_mini_base_golden_fullcond_v1}"
REPORT_TO="${REPORT_TO:-swanlab}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${EXP_NAME}}"
TRACKER_PROJECT="${TRACKER_PROJECT:-qwen_image_tide}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_SAMPLES="${CKPT_SAMPLES:-10000}"
CKPT_LIMIT="${CKPT_LIMIT:-3}"
RESUME="${RESUME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"
if [ ! -f "src/zimage/__init__.py" ]; then
    echo "ERROR: 当前目录 $(pwd) 不是 Z-Image 项目根目录，请检查脚本路径" >&2
    exit 1
fi

if [[ "${PRETRAINED_QWEN_LORA_REL}" = /* ]]; then
    PRETRAINED_QWEN_LORA_PATH="${PRETRAINED_QWEN_LORA_REL}"
else
    PRETRAINED_QWEN_LORA_PATH="${PROJECT_DIR}/${PRETRAINED_QWEN_LORA_REL}"
fi
if [[ "${MINI_TRANSFORMER_REL}" = /* ]]; then
    MINI_TRANSFORMER_PATH="${MINI_TRANSFORMER_REL}"
else
    MINI_TRANSFORMER_PATH="${PROJECT_DIR}/${MINI_TRANSFORMER_REL}"
fi
GENERATED_META_PATH="${PROJECT_DIR}/${GENERATED_META_REL}"
OUTPUT_DIR="${PROJECT_DIR}/outputs/${EXP_NAME}"

if [ ! -d "${MODEL_PATH}" ]; then
    echo "ERROR: Qwen-Image 权重路径不存在: ${MODEL_PATH}" >&2
    exit 1
fi
if [ ! -d "${PRETRAINED_QWEN_LORA_PATH}" ] && [ ! -f "${PRETRAINED_QWEN_LORA_PATH}" ]; then
    echo "WARN: 预训练 Qwen LoRA 路径不存在，将退回 Qwen-Image base 权重: ${PRETRAINED_QWEN_LORA_PATH}" >&2
fi
if [ ! -f "${SOURCE_META}" ]; then
    echo "ERROR: 源 metadata 不存在: ${SOURCE_META}" >&2
    exit 1
fi
if [ ! -e "${MINI_TRANSFORMER_PATH}" ]; then
    echo "ERROR: mini-transformer 路径不存在: ${MINI_TRANSFORMER_PATH}" >&2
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

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"
echo "Working directory: $(pwd)"

mkdir -p "$(dirname "${GENERATED_META_PATH}")"
SOURCE_META="${SOURCE_META}" \
DATA_ROOT="${DATA_ROOT}" \
GENERATED_META_PATH="${GENERATED_META_PATH}" \
PROMPT_FIELD="${PROMPT_FIELD}" \
PROMPT_MIX_SPEC="${PROMPT_MIX_SPEC}" \
python - <<'PY'
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

src = Path(os.environ["SOURCE_META"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
dst = Path(os.environ["GENERATED_META_PATH"])
prompt_field = os.environ["PROMPT_FIELD"]
prompt_mix_spec = os.environ.get("PROMPT_MIX_SPEC", "").strip()

def parse_mix(spec):
    pairs = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        field, weight = part.split(":", 1)
        weight = float(weight)
        if weight > 0:
            pairs.append((field.strip(), weight))
    total = sum(w for _, w in pairs)
    return [(field, weight / total) for field, weight in pairs] if total > 0 else []

def stable_pick(item, mix):
    if not mix:
        return item.get(prompt_field) or item.get("text") or item.get("detailed_caption") or item.get("tag_prompt") or ""
    key = item.get("sample_key") or first_value(item, "file_name", "images", "image", "path") or json.dumps(item, sort_keys=True)
    r = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for field, weight in mix:
        acc += weight
        if r <= acc and item.get(field):
            return item[field]
    for field, _ in mix:
        if item.get(field):
            return item[field]
    return item.get(prompt_field) or item.get("text") or item.get("detailed_caption") or item.get("tag_prompt") or ""

def first_value(item, *keys):
    for key in keys:
        value = item.get(key)
        if isinstance(value, list):
            value = value[0] if value else None
        if value:
            return value
    return None

mix = parse_mix(prompt_mix_spec)
rows, counts = [], Counter()
with src.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        item = json.loads(line)
        file_name = first_value(item, "file_name", "images", "image", "path")
        if not file_name:
            continue
        path = Path(file_name)
        if path.is_absolute():
            try:
                rel = str(path.resolve().relative_to(data_root))
            except ValueError:
                rel = path.name
        else:
            rel = file_name
        rows.append({
            "file_name": rel,
            "sample_key": item.get("sample_key") or rel,
            "text": stable_pick(item, mix),
            "use_depth_mask": True,
        })
        counts[rel.split("/")[0] if "/" in rel else "."] += 1

with dst.open("w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"generated metadata: {dst} ({len(rows)} rows)")
print("top-5 groups:", counts.most_common(5))
PY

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

PER_STEP_BATCH=$(( BATCH_SIZE * NUM_GPUS ))
# batch 口径对齐 train_tide_mini_base_golden_fullcond.sh：不做梯度累积，global = BATCH x GPU
GRAD_ACCUM=1
EFFECTIVE_BATCH="${PER_STEP_BATCH}"
if [ -n "${MAX_STEPS_OVERRIDE}" ]; then
    MAX_STEPS="${MAX_STEPS_OVERRIDE}"
else
    MAX_STEPS=$(( TOTAL_SAMPLES / EFFECTIVE_BATCH ))
fi
CKPT_STEPS=$(( CKPT_SAMPLES / EFFECTIVE_BATCH ))
if [ "${CKPT_STEPS}" -lt 1 ]; then CKPT_STEPS=1; fi

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi

echo "=========================================="
echo " Qwen-Image TIDE Training"
echo " GPUs         : ${NUM_GPUS} (${GPU_LIST})"
echo " model        : ${MODEL_PATH}"
echo " image_lora   : ${PRETRAINED_QWEN_LORA_PATH}"
echo " mini_weights : ${MINI_TRANSFORMER_PATH}"
echo " meta         : ${GENERATED_META_PATH}"
echo " output       : ${OUTPUT_DIR}"
echo " batch/gpu    : ${BATCH_SIZE} x ${GRAD_ACCUM} accum"
echo " global batch : ${EFFECTIVE_BATCH} (no grad accum, = BATCH x GPU)"
echo " max_steps    : ${MAX_STEPS}"
echo " lora ranks   : image=${LORA_RANK_IMAGE}, depth=${LORA_RANK_DEPTH}, mask=${LORA_RANK_MASK}"
echo " grad_ckpt    : ${GRADIENT_CHECKPOINTING}"
echo "=========================================="

OPTIONAL_ARGS=()
if [ "${GRADIENT_CHECKPOINTING}" = "true" ]; then
    OPTIONAL_ARGS+=(--gradient_checkpointing)
fi
if [ "${ENABLE_VAE_TILING}" = "true" ]; then
    OPTIONAL_ARGS+=(--enable_vae_tiling)
fi
if [ "${ENABLE_VAE_SLICING}" = "true" ]; then
    OPTIONAL_ARGS+=(--enable_vae_slicing)
fi
if [ -n "${RESUME}" ]; then
    OPTIONAL_ARGS+=(--resume_from_checkpoint "${RESUME}")
fi

accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    ${MULTI_GPU_FLAG} \
    --mixed_precision "${MIXED_PRECISION}" \
    --dynamo_backend no \
    src_qwen_tide/train_qwen_tide.py \
        --model_path              "${MODEL_PATH}" \
        --image_lora_path         "${PRETRAINED_QWEN_LORA_PATH}" \
        --mini_transformer_path   "${MINI_TRANSFORMER_PATH}" \
        --train_data_dir          "${DATA_ROOT}" \
        --metadata_path           "${GENERATED_META_PATH}" \
        --resolution              "${RESOLUTION}" \
        --train_batch_size        "${BATCH_SIZE}" \
        --gradient_accumulation_steps "${GRAD_ACCUM}" \
        --max_train_steps         "${MAX_STEPS}" \
        --learning_rate           "${LR}" \
        --lr_scheduler            "${LR_SCHEDULER}" \
        --lr_warmup_steps         "${LR_WARMUP}" \
        --seed                    "${SEED}" \
        --max_sequence_length     "${MAX_SEQUENCE_LENGTH}" \
        --lora_rank_image         "${LORA_RANK_IMAGE}" \
        --lora_rank_depth         "${LORA_RANK_DEPTH}" \
        --lora_rank_mask          "${LORA_RANK_MASK}" \
        --lora_dropout            "${LORA_DROPOUT}" \
        --num_tan_layers          "${NUM_TAN_LAYERS}" \
        --tan_hidden_dim          "${TAN_HIDDEN_DIM}" \
        --tan_kernel_size         "${TAN_KERNEL_SIZE}" \
        --mixed_precision         "${MIXED_PRECISION}" \
        --allow_tf32 \
        --weighting_scheme        "${WEIGHTING_SCHEME}" \
        --dataloader_num_workers  "${DATALOADER_WORKERS}" \
        --output_dir              "${OUTPUT_DIR}" \
        --report_to               "${REPORT_TO}" \
        --experiment_name         "${EXPERIMENT_NAME}" \
        --tracker_project_name    "${TRACKER_PROJECT}" \
        --checkpointing_steps     "${CKPT_STEPS}" \
        --checkpoints_total_limit "${CKPT_LIMIT}" \
        "${OPTIONAL_ARGS[@]}"
