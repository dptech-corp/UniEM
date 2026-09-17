#!/usr/bin/env bash
# ============================================================
# Z-Image TIDE Training (image=LoRA, mini=base, golden-only full condition)
# ============================================================
# Usage:
#   bash scripts/train/train_tide_mini_base_golden_fullcond.sh
#   bash scripts/train/train_tide_mini_base_golden_fullcond.sh 1
#   bash scripts/train/train_tide_mini_base_golden_fullcond.sh 4
#   bash scripts/train/train_tide_mini_base_golden_fullcond.sh 2 "4,5"
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"
PRETRAINED_LORA_REL="outputs/lora_zimage_base_v2_stratified"
MINI_INIT_SOURCE="base"
MINI_TRANSFORMER_REL="checkpoint-286500"

# ---------- 数据 ----------
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
GOLDEN_SUBSET_META="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428golden_subset_v4.jsonl"
FULL_META="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl"
SOURCE_META="${SOURCE_META:-${GOLDEN_SUBSET_META}}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_MIX_SPEC="${PROMPT_MIX_SPEC:-structural_prompt_gpt:0.65,detailed_caption_gpt:0.15,detailed_caption:0.15,tag_prompt_gpt:0.05}"
GENERATED_META_REL="${GENERATED_META_REL:-data/generated/$(basename "${SOURCE_META}" .jsonl)_promptmix_structural_gpt.jsonl}"

# ---------- 缓存（metadata 路径稳定，若开启 cache 可复用） ----------
CACHE_ROOT="/instrument/micro_img/users/wanghuihan/data/tide_cache"

# ---------- 训练超参 ----------
RESOLUTION="${RESOLUTION:-512}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TOTAL_SAMPLES="${TOTAL_SAMPLES:-1920000}"
MAX_STEPS_OVERRIDE="${MAX_STEPS_OVERRIDE:-}"
LR="${LR:-1e-4}"
LR_SCHEDULER="${LR_SCHEDULER:-linear}"
LR_WARMUP="${LR_WARMUP:-500}"
P_SPLIT="${P_SPLIT:-0.0}"
SEED="${SEED:-42}"

# ---------- LoRA ranks ----------
LORA_RANK_IMAGE=32
LORA_RANK_DEPTH=64
LORA_RANK_MASK=64

# ---------- TAN ----------
NUM_TAN_LAYERS=10

# ---------- 精度 / 性能 ----------
MIXED_PRECISION="bf16"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-4}"
GRADIENT_CHECKPOINTING=false
USE_VAE_CACHE=false

# ---------- 噪声 ----------
PYRAMID_NOISE=""
NOISE_OFFSET=0.0

# ---------- 输出 ----------
EXP_NAME="${EXP_NAME:-tide_zimage_image_lora_mini_base_golden_fullcond_v1}"

# ---------- 日志 ----------
REPORT_TO="${REPORT_TO:-swanlab}"
EXPERIMENT_NAME="${EXP_NAME}"
TRACKER_PROJECT="${TRACKER_PROJECT:-z_image_tide}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_SAMPLES="${CKPT_SAMPLES:-10000}"
CKPT_LIMIT="${CKPT_LIMIT:-3}"
VALIDATION_SAMPLES="${VALIDATION_SAMPLES:-2000}"
VALIDATION_STEPS_OVERRIDE="${VALIDATION_STEPS_OVERRIDE:-}"
RESUME="${RESUME:-}"

# ---------- 验证 ----------
VALIDATION_RESOLUTION="${VALIDATION_RESOLUTION:-512}"
VALIDATION_INFERENCE_STEPS="${VALIDATION_INFERENCE_STEPS:-50}"
VALIDATION_GUIDANCE_SCALE="${VALIDATION_GUIDANCE_SCALE:-4.0}"
NUM_VALIDATION_IMAGES="${NUM_VALIDATION_IMAGES:-4}"
VALIDATE_AT_START="${VALIDATE_AT_START:-true}"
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
MINI_TRANSFORMER_PATH="${PROJECT_DIR}/${MINI_TRANSFORMER_REL}"
GENERATED_META_PATH="${PROJECT_DIR}/${GENERATED_META_REL}"
OUTPUT_DIR="${PROJECT_DIR}/outputs/${EXP_NAME}"

if [ ! -d "${PRETRAINED_LORA_PATH}" ] && [ ! -f "${PRETRAINED_LORA_PATH}" ]; then
    echo "ERROR: 预训练 LoRA 路径不存在: ${PRETRAINED_LORA_PATH}" >&2
    exit 1
fi

if [ ! -f "${MINI_TRANSFORMER_PATH}/mini_transformer.pth" ]; then
    echo "ERROR: mini-transformer 预训练权重不存在: ${MINI_TRANSFORMER_PATH}/mini_transformer.pth" >&2
    exit 1
fi

if [ ! -f "${SOURCE_META}" ]; then
    echo "ERROR: 源 metadata 不存在: ${SOURCE_META}" >&2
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

# ---- 将 chenjiatian 的 jsonl 转为 src_tide 可读格式 ----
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
from pathlib import Path
from collections import Counter

src = Path(os.environ["SOURCE_META"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
dst = Path(os.environ["GENERATED_META_PATH"])
prompt_field = os.environ["PROMPT_FIELD"]
prompt_mix_spec = os.environ.get("PROMPT_MIX_SPEC", "").strip()

def parse_mix(spec):
    if not spec:
        return []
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

prompt_mix = parse_mix(prompt_mix_spec)
fallback_fields = [
    prompt_field,
    "structural_prompt_gpt",
    "detailed_caption",
    "detailed_caption_gpt",
    "tag_prompt_gpt",
    "tag_prompt",
    "text",
]

def deterministic_unit_interval(key):
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12)

def choose_prompt(item, file_name):
    chosen_field = None
    if prompt_mix:
        r = deterministic_unit_interval(file_name)
        acc = 0.0
        for field, prob in prompt_mix:
            acc += prob
            if r <= acc:
                chosen_field = field
                break
        chosen_field = chosen_field or prompt_mix[-1][0]
        text = item.get(chosen_field) or ""
        if text:
            return text, chosen_field

    for field in fallback_fields:
        text = item.get(field) or ""
        if text:
            return text, field
    return "", "empty"

num_samples = 0
field_counts = Counter()
with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
    for line_no, line in enumerate(fin, 1):
        if not line.strip():
            continue

        item = json.loads(line)
        image_path = item.get("images") or item.get("image")
        if not image_path:
            raise KeyError(f"Line {line_no}: missing `images`/`image` field")

        image_path = Path(image_path).resolve()
        try:
            file_name = str(image_path.relative_to(data_root))
        except ValueError as exc:
            raise ValueError(
                f"Line {line_no}: image path {image_path} is not under DATA_ROOT {data_root}"
            ) from exc

        text, used_field = choose_prompt(item, file_name)
        field_counts[used_field] += 1

        record = {
            "file_name": file_name,
            "text": text,
            "prompt_field": used_field,
            "use_depth_mask": True,
        }
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        num_samples += 1

print(f"[metadata] converted {num_samples} samples -> {dst}")
print(f"[metadata] prompt field preference: {prompt_field}")
print(f"[metadata] prompt mix spec: {prompt_mix_spec or '<disabled>'}")
print(f"[metadata] prompt field counts: {dict(field_counts)}")
PY

META_A="${GENERATED_META_PATH}"
META_B="${GENERATED_META_PATH}"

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

# ---------- 根据 GPU 数量动态计算 steps ----------
# 不做梯度累积，optimizer step 对应真实 micro-batch。
#   effective_batch = BATCH_SIZE * NUM_GPUS
PER_STEP_BATCH=$(( BATCH_SIZE * NUM_GPUS ))
GRAD_ACCUM=1
EFFECTIVE_BATCH="${PER_STEP_BATCH}"
MAX_STEPS=$(( TOTAL_SAMPLES / EFFECTIVE_BATCH ))
CKPT_STEPS=$(( CKPT_SAMPLES / EFFECTIVE_BATCH ))
VALIDATION_STEPS=$(( VALIDATION_SAMPLES / EFFECTIVE_BATCH ))

if [ -n "${MAX_STEPS_OVERRIDE}" ]; then
    MAX_STEPS="${MAX_STEPS_OVERRIDE}"
fi

if [ -n "${VALIDATION_STEPS_OVERRIDE}" ]; then
    VALIDATION_STEPS="${VALIDATION_STEPS_OVERRIDE}"
fi

if [ "${CKPT_STEPS}" -lt 1 ]; then CKPT_STEPS=1; fi
if [ "${VALIDATION_STEPS}" -lt 1 ]; then VALIDATION_STEPS=1; fi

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
echo " mini_weights  : ${MINI_TRANSFORMER_PATH}"
echo " source_meta   : ${SOURCE_META}"
echo " converted_meta: ${GENERATED_META_PATH}"
echo " prompt_field  : ${PROMPT_FIELD}"
echo " prompt_mix    : ${PROMPT_MIX_SPEC}"
echo " batch/gpu     : ${BATCH_SIZE}"
echo " grad_accum    : ${GRAD_ACCUM}"
echo " global batch  : ${EFFECTIVE_BATCH}"
echo " total samples : ${TOTAL_SAMPLES}"
echo " max_steps     : ${MAX_STEPS}"
echo " lr            : ${LR}"
echo " p_split       : ${P_SPLIT}  (0=full condition only, >0 mixes image-only samples)"
echo " mixed_prec    : ${MIXED_PRECISION}"
echo " val_images    : ${NUM_VALIDATION_IMAGES} rows (image_ori | image | depth | mask)"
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
        --mini_transformer_path   "${MINI_TRANSFORMER_PATH}" \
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
        --num_validation_images   "${NUM_VALIDATION_IMAGES}" \
        ${OPTIONAL_ARGS}
