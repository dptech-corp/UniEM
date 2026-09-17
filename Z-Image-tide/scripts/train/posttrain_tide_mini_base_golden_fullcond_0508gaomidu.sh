#!/usr/bin/env bash
# ============================================================
# Z-Image TIDE Post-Training
# Base  : trained mini=base golden full-condition TIDE weights
# Data  : old golden data + 0508 high-density golden set
# Goal  : preserve old data while up-weighting the new data
# ============================================================
# Usage:
#   bash scripts/train/posttrain_tide_mini_base_golden_fullcond_0508gaomidu.sh
#   bash scripts/train/posttrain_tide_mini_base_golden_fullcond_0508gaomidu.sh 1
#   bash scripts/train/posttrain_tide_mini_base_golden_fullcond_0508gaomidu.sh 4
#   bash scripts/train/posttrain_tide_mini_base_golden_fullcond_0508gaomidu.sh 2 "4,5"
#
# Common overrides:
#   INIT_FROM_TIDE=/path/to/trained/output_or_checkpoint \
#   NEW_REPEAT=32 TOTAL_SAMPLES=200000 LR=1e-5 \
#   bash scripts/train/posttrain_tide_mini_base_golden_fullcond_0508gaomidu.sh 4
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"
PRETRAINED_LORA_REL="outputs/lora_zimage_base_v2_stratified"
MINI_INIT_SOURCE="base"
MINI_TRANSFORMER_REL="checkpoint-286500"

# 已训练好的 TIDE 权重。可以指向 final output dir，也可以指向 checkpoint-xxxx。
INIT_FROM_TIDE_REL="${INIT_FROM_TIDE_REL:-outputs/tide_zimage_image_lora_mini_base_golden_fullcond_v1}"
INIT_FROM_TIDE="${INIT_FROM_TIDE:-}"

# ---------- 数据 ----------
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
OLD_META="${OLD_META:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428golden_subset_v4.jsonl}"
FULL_META="${FULL_META:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl}"
NEW_META="${NEW_META:-/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/data_info/0508gaomidu_goldenset.jsonl}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_MIX_SPEC="${PROMPT_MIX_SPEC:-structural_prompt_gpt:0.65,detailed_caption_gpt:0.15,detailed_caption:0.15,tag_prompt_gpt:0.05}"

# 混合策略：默认保留 1 份旧 golden，新高密度数据重复 32 份。
# 如果新数据仍拟合不够，可把 NEW_REPEAT 提到 64；如果旧数据退化，降到 16。
OLD_REPEAT="${OLD_REPEAT:-1}"
NEW_REPEAT="${NEW_REPEAT:-32}"
DEDUP_OLD_OVERLAP="${DEDUP_OLD_OVERLAP:-true}"
VERIFY_CONDITIONS="${VERIFY_CONDITIONS:-true}"
GENERATED_META_DIR_REL="${GENERATED_META_DIR_REL:-data/generated/posttrain_0508gaomidu}"

# ---------- 缓存（metadata 路径稳定，若开启 cache 可复用） ----------
CACHE_ROOT="/instrument/micro_img/users/wanghuihan/data/tide_cache"

# ---------- 后训练超参 ----------
RESOLUTION="${RESOLUTION:-512}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TOTAL_SAMPLES="${TOTAL_SAMPLES:-120000}"
MAX_STEPS_OVERRIDE="${MAX_STEPS_OVERRIDE:-}"
LR="${LR:-2e-5}"
LR_SCHEDULER="${LR_SCHEDULER:-linear}"
LR_WARMUP="${LR_WARMUP:-100}"
P_SPLIT="${P_SPLIT:-0.0}"
SEED="${SEED:-43}"
PREPARE_ONLY="${PREPARE_ONLY:-false}"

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
EXP_NAME="${EXP_NAME:-tide_zimage_image_lora_mini_base_golden_fullcond_0508gaomidu_post_v1}"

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
NUM_VALIDATION_IMAGES="${NUM_VALIDATION_IMAGES:-8}"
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

resolve_project_path() {
    case "$1" in
        /*) echo "$1" ;;
        *) echo "${PROJECT_DIR}/$1" ;;
    esac
}

PRETRAINED_LORA_PATH="${PROJECT_DIR}/${PRETRAINED_LORA_REL}"
MINI_TRANSFORMER_PATH="${PROJECT_DIR}/${MINI_TRANSFORMER_REL}"
GENERATED_META_DIR="${PROJECT_DIR}/${GENERATED_META_DIR_REL}"
OLD_CONVERTED_META="${GENERATED_META_DIR}/old_golden_promptmix.jsonl"
NEW_CONVERTED_META="${GENERATED_META_DIR}/0508gaomidu_promptmix.jsonl"
UNISET_EXTRA_META="${GENERATED_META_DIR}/uniset_extra_promptmix.jsonl"
SYNTHETIC_COMBO_META="${GENERATED_META_DIR}/synthetic_combo_prompts.jsonl"
VALIDATION_BALANCED_META="${GENERATED_META_DIR}/validation_old_new_uniset_extra_combo.jsonl"
COMBINED_META="${GENERATED_META_DIR}/mixed_oldx${OLD_REPEAT}_newx${NEW_REPEAT}.jsonl"
VALIDATION_META="${VALIDATION_META:-${VALIDATION_BALANCED_META}}"
OUTPUT_DIR="${PROJECT_DIR}/outputs/${EXP_NAME}"

if [ -z "${INIT_FROM_TIDE}" ]; then
    INIT_FROM_TIDE="$(resolve_project_path "${INIT_FROM_TIDE_REL}")"
fi

case "${VALIDATION_META}" in
    /*) ;;
    *) VALIDATION_META="$(resolve_project_path "${VALIDATION_META}")" ;;
esac

if [ ! -d "${PRETRAINED_LORA_PATH}" ] && [ ! -f "${PRETRAINED_LORA_PATH}" ]; then
    echo "ERROR: 预训练 LoRA 路径不存在: ${PRETRAINED_LORA_PATH}" >&2
    exit 1
fi

if [ ! -f "${MINI_TRANSFORMER_PATH}/mini_transformer.pth" ]; then
    echo "ERROR: mini-transformer 预训练权重不存在: ${MINI_TRANSFORMER_PATH}/mini_transformer.pth" >&2
    exit 1
fi

if [ ! -f "${OLD_META}" ]; then
    echo "ERROR: 旧 golden metadata 不存在: ${OLD_META}" >&2
    exit 1
fi

if [ ! -f "${FULL_META}" ]; then
    echo "ERROR: full uniset metadata 不存在: ${FULL_META}" >&2
    exit 1
fi

if [ ! -f "${NEW_META}" ]; then
    echo "ERROR: 新高密度 metadata 不存在: ${NEW_META}" >&2
    exit 1
fi

if [ ! -d "${INIT_FROM_TIDE}" ]; then
    echo "ERROR: 已训练 TIDE 权重路径不存在: ${INIT_FROM_TIDE}" >&2
    echo "       请用 INIT_FROM_TIDE=/path/to/output_or_checkpoint 指定。" >&2
    exit 1
fi

for subdir in image_transformer_lora depth_transformer_lora mask_transformer_lora; do
    if [ ! -f "${INIT_FROM_TIDE}/${subdir}/lora_weights.pth" ]; then
        echo "ERROR: 缺少 ${INIT_FROM_TIDE}/${subdir}/lora_weights.pth" >&2
        echo "       INIT_FROM_TIDE 需要指向 TIDE final output dir 或 checkpoint-xxxx。" >&2
        exit 1
    fi
done

if [ ! -f "${INIT_FROM_TIDE}/tan_modules/tan_modules.pth" ]; then
    echo "ERROR: 缺少 ${INIT_FROM_TIDE}/tan_modules/tan_modules.pth" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${OUTPUT_DIR}/posttrain_${TIMESTAMP}.log"

if [ -e "${OUTPUT_DIR}/train.log" ] && [ ! -L "${OUTPUT_DIR}/train.log" ]; then
    mv "${OUTPUT_DIR}/train.log" "${OUTPUT_DIR}/train_legacy_${TIMESTAMP}.log"
fi
ln -sfn "posttrain_${TIMESTAMP}.log" "${OUTPUT_DIR}/train.log"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[$(date +%F\ %T)] logging to: ${LOG_FILE}"
echo "[$(date +%F\ %T)] symlink   : ${OUTPUT_DIR}/train.log -> posttrain_${TIMESTAMP}.log"

# ---- 激活 conda 环境 ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"
echo "Working directory: $(pwd)"

# ---- 生成旧 + 新混合 metadata ----
mkdir -p "${GENERATED_META_DIR}"
OLD_META="${OLD_META}" \
FULL_META="${FULL_META}" \
NEW_META="${NEW_META}" \
DATA_ROOT="${DATA_ROOT}" \
OLD_CONVERTED_META="${OLD_CONVERTED_META}" \
NEW_CONVERTED_META="${NEW_CONVERTED_META}" \
UNISET_EXTRA_META="${UNISET_EXTRA_META}" \
SYNTHETIC_COMBO_META="${SYNTHETIC_COMBO_META}" \
VALIDATION_BALANCED_META="${VALIDATION_BALANCED_META}" \
COMBINED_META="${COMBINED_META}" \
PROMPT_FIELD="${PROMPT_FIELD}" \
PROMPT_MIX_SPEC="${PROMPT_MIX_SPEC}" \
OLD_REPEAT="${OLD_REPEAT}" \
NEW_REPEAT="${NEW_REPEAT}" \
DEDUP_OLD_OVERLAP="${DEDUP_OLD_OVERLAP}" \
VERIFY_CONDITIONS="${VERIFY_CONDITIONS}" \
python - <<'PY'
import hashlib
import json
import os
from pathlib import Path
from collections import Counter

old_src = Path(os.environ["OLD_META"])
full_src = Path(os.environ["FULL_META"])
new_src = Path(os.environ["NEW_META"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
old_dst = Path(os.environ["OLD_CONVERTED_META"])
new_dst = Path(os.environ["NEW_CONVERTED_META"])
uniset_extra_dst = Path(os.environ["UNISET_EXTRA_META"])
synthetic_combo_dst = Path(os.environ["SYNTHETIC_COMBO_META"])
validation_dst = Path(os.environ["VALIDATION_BALANCED_META"])
combined_dst = Path(os.environ["COMBINED_META"])
prompt_field = os.environ["PROMPT_FIELD"]
prompt_mix_spec = os.environ.get("PROMPT_MIX_SPEC", "").strip()
old_repeat = int(os.environ["OLD_REPEAT"])
new_repeat = int(os.environ["NEW_REPEAT"])
dedup_old_overlap = os.environ["DEDUP_OLD_OVERLAP"].lower() == "true"
verify_conditions = os.environ["VERIFY_CONDITIONS"].lower() == "true"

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

def resolve_image_path(raw_path):
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()

    under_data_root = (data_root / path).resolve()
    if under_data_root.exists():
        return under_data_root

    # 兼容少量历史 metadata：相对路径如果本来就是从当前目录解析的，也给出明确报错。
    return path.resolve()

def verify_sidecars(image_abs, line_no, label, require_sidecars=True):
    if not verify_conditions:
        return True
    required_paths = [image_abs]
    if require_sidecars:
        required_paths.extend(
            [
                image_abs.with_name(image_abs.stem + "_flowmap" + image_abs.suffix),
                image_abs.with_suffix(".npy"),
            ]
        )
    missing = [str(p) for p in required_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{label} line {line_no}: missing required files: {missing}"
        )
    return True

def convert(src, dst, label, exclude_names=None, require_sidecars=True):
    exclude_names = exclude_names or set()
    records = []
    field_counts = Counter()
    skipped = 0
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, 1):
            if not line.strip():
                continue

            item = json.loads(line)
            image_path = item.get("images") or item.get("image") or item.get("file_name")
            if not image_path:
                raise KeyError(f"{label} line {line_no}: missing `images`/`image`/`file_name` field")

            image_abs = resolve_image_path(image_path)
            if not verify_sidecars(
                image_abs,
                line_no,
                label,
                require_sidecars=require_sidecars,
            ):
                skipped += 1
                continue
            try:
                file_name = str(image_abs.relative_to(data_root))
            except ValueError as exc:
                raise ValueError(
                    f"{label} line {line_no}: image path {image_abs} is not under DATA_ROOT {data_root}"
                ) from exc
            if file_name in exclude_names:
                skipped += 1
                continue

            text, used_field = choose_prompt(item, file_name)
            field_counts[used_field] += 1

            record = {
                "file_name": file_name,
                "text": text,
                "prompt_field": used_field,
                "source": label,
                "use_depth_mask": True,
            }
            records.append(record)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[metadata] {label}: converted {len(records)} samples -> {dst}")
    if skipped:
        print(f"[metadata] {label}: skipped {skipped} excluded samples")
    print(f"[metadata] {label}: prompt field counts: {dict(field_counts)}")
    return records

old_records = convert(old_src, old_dst, "old_golden")
new_records = convert(new_src, new_dst, "new_0508gaomidu")
excluded_for_uniset = {r["file_name"] for r in old_records}
excluded_for_uniset.update(r["file_name"] for r in new_records)
uniset_extra_records = convert(
    full_src,
    uniset_extra_dst,
    "uniset_extra",
    exclude_names=excluded_for_uniset,
    require_sidecars=False,
)

synthetic_prompts = [
    "imaging_style: electron microscopy; visual_style: grayscale high-contrast; subject: particles; morphology: cubic to subcubic faceted blocks; size_distribution: broad, polydisperse; spatial_layout: dense center cluster with sparse edges; surface_texture: rough, finely textured; boundary_cues: mostly separated with occasional contact; image_quality: sharp focus, moderate noise",
    "imaging_style: scanning electron microscopy; visual_style: monochrome, high contrast; subject: near-spherical powder particles; morphology: rounded smooth convex particles mixed with a few small satellites; size_distribution: mildly polydisperse; spatial_layout: frame-filling dense packing; surface_texture: smooth to slightly granular; boundary_cues: frequent contact, mostly clear outlines; image_quality: crisp depth cues",
    "imaging_style: transmission electron microscopy; visual_style: low-contrast grayscale with visible grain; subject: nanoscale particles; morphology: small quasi-spherical dark spots; size_distribution: nearly monodisperse; spatial_layout: sparse random dispersion with one loose cluster; surface_texture: unresolved interiors; boundary_cues: soft but separable edges; image_quality: noisy background",
    "imaging_style: electron microscopy; visual_style: grayscale scientific image; subject: porous aggregates; morphology: irregular flake-like fragments assembled into loose clusters; size_distribution: mixed small and medium pieces; spatial_layout: clustered islands separated by open background; surface_texture: porous, rough, layered; boundary_cues: overlapping fragments with partly ambiguous edges; image_quality: moderate contrast",
    "imaging_style: SEM; visual_style: high-contrast grayscale; subject: elongated particles; morphology: rod-like and needle-like crystals; size_distribution: broad length variation; spatial_layout: chain-like bundles crossing at random angles; surface_texture: faceted, slightly rough; boundary_cues: strong silhouettes with local overlap; image_quality: sharp focus",
    "imaging_style: electron microscopy; visual_style: grayscale, medium contrast; subject: mixed particle field; morphology: combination of cubic faceted blocks and rounded spheres; size_distribution: strongly polydisperse; spatial_layout: moderately dense uniform random arrangement; surface_texture: cubes are rough, spheres are smoother; boundary_cues: mostly distinct instances; image_quality: clean background",
    "imaging_style: TEM; visual_style: noisy low-contrast monochrome; subject: dense particulate film; morphology: flattened platelets and irregular disks; size_distribution: mild variation; spatial_layout: overlapping sheet-like cluster in the center with sparse outskirts; surface_texture: mottled interiors; boundary_cues: soft merged edges in dense regions; image_quality: grainy substrate",
    "imaging_style: SEM; visual_style: grayscale high dynamic range; subject: hierarchical powder; morphology: large porous secondary aggregates made of tiny primary spheres; size_distribution: bimodal; spatial_layout: several large clusters with inter-cluster gaps; surface_texture: granular, bead-like; boundary_cues: aggregate boundaries clear, internal particles partly fused; image_quality: strong topographic shading",
]
synthetic_records = [
    {
        "text": prompt,
        "prompt_field": "synthetic_combo",
        "source": "synthetic_combo",
        "use_depth_mask": True,
    }
    for prompt in synthetic_prompts
]
with synthetic_combo_dst.open("w", encoding="utf-8") as fout:
    for record in synthetic_records:
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
print(f"[metadata] synthetic_combo: wrote {len(synthetic_records)} prompts -> {synthetic_combo_dst}")

new_names = {r["file_name"] for r in new_records}
if dedup_old_overlap:
    old_kept = [r for r in old_records if r["file_name"] not in new_names]
else:
    old_kept = list(old_records)

combined = []
for _ in range(new_repeat):
    combined.extend(new_records)
for _ in range(old_repeat):
    combined.extend(old_kept)

with combined_dst.open("w", encoding="utf-8") as fout:
    for record in combined:
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")

validation_records = old_records + new_records + uniset_extra_records + synthetic_records
with validation_dst.open("w", encoding="utf-8") as fout:
    for record in validation_records:
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")

old_count = len(old_kept) * old_repeat
new_count = len(new_records) * new_repeat
total = old_count + new_count
new_ratio = (new_count / total) if total else 0.0
print(f"[metadata] combined -> {combined_dst}")
print(f"[metadata] validation -> {validation_dst}")
print(f"[metadata] old kept: {len(old_kept)} / {len(old_records)} (dedup_old_overlap={dedup_old_overlap})")
print(f"[metadata] uniset extra: {len(uniset_extra_records)} samples (full uniset minus old/new)")
print(f"[metadata] synthetic combo: {len(synthetic_records)} prompts")
print(f"[metadata] repeat old={old_repeat}, new={new_repeat}")
print(f"[metadata] combined count old={old_count}, new={new_count}, total={total}, new_ratio={new_ratio:.3f}")
print(f"[metadata] prompt mix spec: {prompt_mix_spec or '<disabled>'}")
PY

META_A="${COMBINED_META}"
META_B="${COMBINED_META}"

# ---- 默认做 weights-only 初始化，避免沿用旧训练末尾的 optimizer/LR 状态 ----
if [ -z "${RESUME}" ]; then
    INIT_RESUME_DIR="${OUTPUT_DIR}/_init/checkpoint-0"
    rm -rf "${INIT_RESUME_DIR}"
    mkdir -p "${INIT_RESUME_DIR}"
    ln -s "${INIT_FROM_TIDE}/image_transformer_lora" "${INIT_RESUME_DIR}/image_transformer_lora"
    ln -s "${INIT_FROM_TIDE}/depth_transformer_lora" "${INIT_RESUME_DIR}/depth_transformer_lora"
    ln -s "${INIT_FROM_TIDE}/mask_transformer_lora" "${INIT_RESUME_DIR}/mask_transformer_lora"
    ln -s "${INIT_FROM_TIDE}/tan_modules" "${INIT_RESUME_DIR}/tan_modules"
    RESUME="${INIT_RESUME_DIR}"
fi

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

if [ "${MAX_STEPS}" -lt 1 ]; then MAX_STEPS=1; fi
if [ "${CKPT_STEPS}" -lt 1 ]; then CKPT_STEPS=1; fi
if [ "${VALIDATION_STEPS}" -lt 1 ]; then VALIDATION_STEPS=1; fi

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi

echo "=========================================="
echo " Z-Image TIDE Post-Training"
echo " GPUs          : ${NUM_GPUS} (${GPU_LIST})"
echo " env           : ${CONDA_ENV}"
echo " exp           : ${EXP_NAME}"
echo " output        : ${OUTPUT_DIR}"
echo " cache_root    : ${CACHE_ROOT}"
echo " init_from_tide: ${INIT_FROM_TIDE}"
echo " resume        : ${RESUME}"
echo " pretrained_lora: ${PRETRAINED_LORA_PATH}"
echo " mini_init     : ${MINI_INIT_SOURCE}"
echo " mini_weights  : ${MINI_TRANSFORMER_PATH}"
echo " data_root     : ${DATA_ROOT}"
echo " old_meta      : ${OLD_META}"
echo " full_meta     : ${FULL_META}"
echo " new_meta      : ${NEW_META}"
echo " combined_meta : ${COMBINED_META}"
echo " validation_meta: ${VALIDATION_META}"
echo " prompt_field  : ${PROMPT_FIELD}"
echo " prompt_mix    : ${PROMPT_MIX_SPEC}"
echo " old_repeat    : ${OLD_REPEAT}"
echo " new_repeat    : ${NEW_REPEAT}"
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

if [ "${PREPARE_ONLY}" = "true" ]; then
    echo "PREPARE_ONLY=true: metadata and weights-only init checkpoint are ready; skip training."
    exit 0
fi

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

# ---- 启动后训练 ----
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
        --validation_metadata_root "${VALIDATION_META}" \
        --num_validation_images   "${NUM_VALIDATION_IMAGES}" \
        ${OPTIONAL_ARGS}
