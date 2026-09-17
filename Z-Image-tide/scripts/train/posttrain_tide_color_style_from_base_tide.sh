#!/usr/bin/env bash
# ============================================================
# Z-Image TIDE Color-Style Training (from base TIDE)
# Base  : base TIDE weights (golden fullcond v1, before gaomidu post-training)
# Data  : local 0506 golden set, which already includes the high-density data
# Goal  : teach explicit color_style while preserving structure
# ============================================================
# Usage:
#   bash scripts/train/posttrain_tide_color_style_from_base_tide.sh
#   bash scripts/train/posttrain_tide_color_style_from_base_tide.sh 4
#   bash scripts/train/posttrain_tide_color_style_from_base_tide.sh 2 "4,5"
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="zimage"

# ---------- 模型 ----------
MODEL_PATH="/instrument/micro_img/users/wanghuihan/weights/z-image-base"
PRETRAINED_LORA_REL="outputs/lora_zimage_base_v2_stratified"
MINI_INIT_SOURCE="base"
MINI_TRANSFORMER_REL="checkpoint-286500"

# 从高密度后训练权重开始。可指向 final output dir 或 checkpoint-xxxx。
INIT_FROM_TIDE_REL="${INIT_FROM_TIDE_REL:-outputs/tide_zimage_image_lora_mini_base_golden_fullcond_v1}"
INIT_FROM_TIDE="${INIT_FROM_TIDE:-}"

# ---------- 数据 ----------
DATA_ROOT="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
GOLDEN_META_REL="${GOLDEN_META_REL:-data/data_info/0506golden_subset.jsonl}"
GOLDEN_META="${GOLDEN_META:-}"
FULL_META="${FULL_META:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl}"
COLOR_FILTER_REPORT_REL="${COLOR_FILTER_REPORT_REL:-data/color_filter/color_filter_report.json}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_MIX_SPEC="${PROMPT_MIX_SPEC:-structural_prompt_gpt:1.0}"

# 新版 golden 已经包含新数据和 gaomidu，不再单独区分/重复 new_0508gaomidu。
GOLDEN_REPEAT="${GOLDEN_REPEAT:-1}"
VERIFY_CONDITIONS="${VERIFY_CONDITIONS:-false}"
GENERATED_META_DIR_REL="${GENERATED_META_DIR_REL:-data/generated/posttrain_color_style}"

# 灰度图的 tint 组合完整跑一轮；剩余样本预算回填原始灰度和本身就是 color 的样本。
COLOR_TINT_STYLES="${COLOR_TINT_STYLES:-dark red tint,light red tint,deep crimson tint,soft pink tint,orange tint,amber yellow tint,warm sepia tint,dark blue tint,light blue tint,cyan tint,teal tint,dark green tint,light green tint,lime green tint,purple tint,lavender tint,magenta tint}"
COLOR_STYLE_DROPOUT_PROB="${COLOR_STYLE_DROPOUT_PROB:-0.1}"

# ---------- 密度（实例数）控制 ----------
ENABLE_DENSITY="${ENABLE_DENSITY:-true}"
DENSITY_REPORT_REL="${DENSITY_REPORT_REL:-data/density/density_crop_report.json}"
# crop 后实例数 5 档阈值: low<=30 < medium<=90 < high<=250 < very high<=700 < ultra high
DENSITY_THRESHOLDS="${DENSITY_THRESHOLDS:-30,90,250,700}"
DENSITY_BUCKET_NAMES="${DENSITY_BUCKET_NAMES:-low,medium,high,very high,ultra high}"
DENSITY_DROPOUT_PROB="${DENSITY_DROPOUT_PROB:-0.1}"
DENSITY_SAMPLING_ALPHA="${DENSITY_SAMPLING_ALPHA:-0.5}"
DENSITY_SAMPLING_MIN_COUNT="${DENSITY_SAMPLING_MIN_COUNT:-10}"

# ---------- 缓存（保持与原后训练一致，默认不用 VAE cache） ----------
CACHE_ROOT="/instrument/micro_img/users/wanghuihan/data/tide_cache"

# ---------- 后训练超参：保持原高密度后训练脚本一致 ----------
RESOLUTION="${RESOLUTION:-512}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TOTAL_SAMPLES="${TOTAL_SAMPLES:-1920000}"
# 90000 ≈ 一个干净增广 epoch；密度重加权需额外预算过采样高密度，故提到 120000
TARGET_META_SAMPLES="${TARGET_META_SAMPLES:-120000}"
MAX_STEPS_OVERRIDE="${MAX_STEPS_OVERRIDE:-}"
LR="${LR:-1e-4}"
LR_SCHEDULER="${LR_SCHEDULER:-linear}"
LR_WARMUP="${LR_WARMUP:-500}"
P_SPLIT="${P_SPLIT:-0.0}"
SEED="${SEED:-42}"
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
EXP_NAME="${EXP_NAME:-tide_zimage_color_style_from_base_tide_v1}"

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
COLOR_FILTER_REPORT="$(resolve_project_path "${COLOR_FILTER_REPORT_REL}")"
DENSITY_REPORT="$(resolve_project_path "${DENSITY_REPORT_REL}")"
GENERATED_META_DIR="${PROJECT_DIR}/${GENERATED_META_DIR_REL}"
GOLDEN_CONVERTED_META="${GENERATED_META_DIR}/golden_0506_color_style.jsonl"
UNISET_EXTRA_META="${GENERATED_META_DIR}/uniset_extra_color_style.jsonl"
SYNTHETIC_COMBO_META="${GENERATED_META_DIR}/synthetic_color_style_prompts.jsonl"
VALIDATION_BALANCED_META="${GENERATED_META_DIR}/validation_color_style.jsonl"
COMBINED_META="${GENERATED_META_DIR}/mixed_color_style_goldenx${GOLDEN_REPEAT}.jsonl"
VALIDATION_META="${VALIDATION_META:-${VALIDATION_BALANCED_META}}"
OUTPUT_DIR="${PROJECT_DIR}/outputs/${EXP_NAME}"

if [ -z "${INIT_FROM_TIDE}" ]; then
    INIT_FROM_TIDE="$(resolve_project_path "${INIT_FROM_TIDE_REL}")"
fi

if [ -z "${GOLDEN_META}" ]; then
    GOLDEN_META="$(resolve_project_path "${GOLDEN_META_REL}")"
fi

case "${VALIDATION_META}" in
    /*) ;;
    *) VALIDATION_META="$(resolve_project_path "${VALIDATION_META}")" ;;
esac

for path in "${GOLDEN_META}" "${FULL_META}" "${COLOR_FILTER_REPORT}"; do
    if [ ! -f "${path}" ]; then
        echo "ERROR: required file 不存在: ${path}" >&2
        exit 1
    fi
done

if [ "${ENABLE_DENSITY}" = "true" ] && [ ! -f "${DENSITY_REPORT}" ]; then
    echo "ERROR: 密度报告不存在: ${DENSITY_REPORT}" >&2
    echo "       先对 golden 统计 crop 实例数生成它，或设 ENABLE_DENSITY=false 关闭密度控制。" >&2
    exit 1
fi

if [ ! -d "${PRETRAINED_LORA_PATH}" ] && [ ! -f "${PRETRAINED_LORA_PATH}" ]; then
    echo "ERROR: 预训练 LoRA 路径不存在: ${PRETRAINED_LORA_PATH}" >&2
    exit 1
fi

if [ ! -f "${MINI_TRANSFORMER_PATH}/mini_transformer.pth" ]; then
    echo "ERROR: mini-transformer 预训练权重不存在: ${MINI_TRANSFORMER_PATH}/mini_transformer.pth" >&2
    exit 1
fi

if [ ! -d "${INIT_FROM_TIDE}" ]; then
    echo "ERROR: 高密度后训练 TIDE 权重路径不存在: ${INIT_FROM_TIDE}" >&2
    echo "       请用 INIT_FROM_TIDE=/path/to/output_or_checkpoint 指定。" >&2
    exit 1
fi

for subdir in image_transformer_lora depth_transformer_lora mask_transformer_lora; do
    if [ ! -f "${INIT_FROM_TIDE}/${subdir}/lora_weights.pth" ]; then
        echo "ERROR: 缺少 ${INIT_FROM_TIDE}/${subdir}/lora_weights.pth" >&2
        exit 1
    fi
done

if [ ! -f "${INIT_FROM_TIDE}/tan_modules/tan_modules.pth" ]; then
    echo "ERROR: 缺少 ${INIT_FROM_TIDE}/tan_modules/tan_modules.pth" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${OUTPUT_DIR}/posttrain_color_style_${TIMESTAMP}.log"
if [ -e "${OUTPUT_DIR}/train.log" ] && [ ! -L "${OUTPUT_DIR}/train.log" ]; then
    mv "${OUTPUT_DIR}/train.log" "${OUTPUT_DIR}/train_legacy_${TIMESTAMP}.log"
fi
ln -sfn "posttrain_color_style_${TIMESTAMP}.log" "${OUTPUT_DIR}/train.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[$(date +%F\ %T)] logging to: ${LOG_FILE}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"

export PYTHONUNBUFFERED=1
mkdir -p "${GENERATED_META_DIR}"

FORCE_REGENERATE="${FORCE_REGENERATE:-false}"
_meta_up_to_date=true
if [ "${FORCE_REGENERATE}" = "true" ]; then
    _meta_up_to_date=false
else
    for _out in "${COMBINED_META}" "${VALIDATION_META}" "${GOLDEN_CONVERTED_META}"; do
        if [ ! -f "${_out}" ]; then _meta_up_to_date=false; break; fi
    done
    if [ "${_meta_up_to_date}" = "true" ]; then
        for _inp in "${GOLDEN_META}" "${FULL_META}" "${COLOR_FILTER_REPORT}" "${DENSITY_REPORT}"; do
            if [ "${_inp}" -nt "${COMBINED_META}" ]; then _meta_up_to_date=false; break; fi
        done
    fi
fi

if [ "${_meta_up_to_date}" = "true" ]; then
    echo "[$(date +%F\ %T)] metadata cache hit — skipping data preparation"
    echo "  combined : ${COMBINED_META}"
    echo "  validation: ${VALIDATION_META}"
else
echo "[$(date +%F\ %T)] generating metadata ..."
GOLDEN_META="${GOLDEN_META}" \
FULL_META="${FULL_META}" \
DATA_ROOT="${DATA_ROOT}" \
COLOR_FILTER_REPORT="${COLOR_FILTER_REPORT}" \
GOLDEN_CONVERTED_META="${GOLDEN_CONVERTED_META}" \
UNISET_EXTRA_META="${UNISET_EXTRA_META}" \
SYNTHETIC_COMBO_META="${SYNTHETIC_COMBO_META}" \
VALIDATION_BALANCED_META="${VALIDATION_BALANCED_META}" \
COMBINED_META="${COMBINED_META}" \
PROMPT_FIELD="${PROMPT_FIELD}" \
PROMPT_MIX_SPEC="${PROMPT_MIX_SPEC}" \
GOLDEN_REPEAT="${GOLDEN_REPEAT}" \
VERIFY_CONDITIONS="${VERIFY_CONDITIONS}" \
TARGET_META_SAMPLES="${TARGET_META_SAMPLES}" \
COLOR_TINT_STYLES="${COLOR_TINT_STYLES}" \
COLOR_STYLE_DROPOUT_PROB="${COLOR_STYLE_DROPOUT_PROB}" \
ENABLE_DENSITY="${ENABLE_DENSITY}" \
DENSITY_REPORT="${DENSITY_REPORT}" \
DENSITY_THRESHOLDS="${DENSITY_THRESHOLDS}" \
DENSITY_BUCKET_NAMES="${DENSITY_BUCKET_NAMES}" \
DENSITY_DROPOUT_PROB="${DENSITY_DROPOUT_PROB}" \
DENSITY_SAMPLING_ALPHA="${DENSITY_SAMPLING_ALPHA}" \
DENSITY_SAMPLING_MIN_COUNT="${DENSITY_SAMPLING_MIN_COUNT}" \
python - <<'PY'
import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_t0 = time.time()
def _log(msg):
    elapsed = time.time() - _t0
    print(f"[{elapsed:6.1f}s] {msg}")

golden_src = Path(os.environ["GOLDEN_META"])
full_src = Path(os.environ["FULL_META"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
color_report = Path(os.environ["COLOR_FILTER_REPORT"])
golden_dst = Path(os.environ["GOLDEN_CONVERTED_META"])
uniset_extra_dst = Path(os.environ["UNISET_EXTRA_META"])
synthetic_combo_dst = Path(os.environ["SYNTHETIC_COMBO_META"])
validation_dst = Path(os.environ["VALIDATION_BALANCED_META"])
combined_dst = Path(os.environ["COMBINED_META"])
prompt_field = os.environ["PROMPT_FIELD"]
prompt_mix_spec = os.environ.get("PROMPT_MIX_SPEC", "").strip()
golden_repeat = int(os.environ["GOLDEN_REPEAT"])
verify_conditions = os.environ["VERIFY_CONDITIONS"].lower() == "true"
target_meta_samples = int(os.environ["TARGET_META_SAMPLES"])
tint_styles = [x.strip() for x in os.environ["COLOR_TINT_STYLES"].split(",") if x.strip()]
color_style_dropout_prob = float(os.environ["COLOR_STYLE_DROPOUT_PROB"])
if not tint_styles:
    raise ValueError("COLOR_TINT_STYLES must contain at least one style")
if target_meta_samples <= 0:
    raise ValueError("TARGET_META_SAMPLES must be positive")
if not (0.0 <= color_style_dropout_prob <= 1.0):
    raise ValueError("COLOR_STYLE_DROPOUT_PROB must be in [0, 1]")

enable_density = os.environ.get("ENABLE_DENSITY", "true").lower() == "true"
density_report_path = os.environ.get("DENSITY_REPORT", "")
density_thresholds = [float(x) for x in os.environ.get("DENSITY_THRESHOLDS", "30,90,250,700").split(",") if x.strip()]
density_bucket_names = [x.strip() for x in os.environ.get("DENSITY_BUCKET_NAMES", "low,medium,high,very high,ultra high").split(",") if x.strip()]
density_dropout_prob = float(os.environ.get("DENSITY_DROPOUT_PROB", "0.1"))
density_sampling_alpha = float(os.environ.get("DENSITY_SAMPLING_ALPHA", "0.5"))
density_sampling_min_count = int(os.environ.get("DENSITY_SAMPLING_MIN_COUNT", "10"))
if enable_density and len(density_bucket_names) != len(density_thresholds) + 1:
    raise ValueError("DENSITY_BUCKET_NAMES 必须比 DENSITY_THRESHOLDS 多一个")
if not (0.0 <= density_dropout_prob <= 1.0):
    raise ValueError("DENSITY_DROPOUT_PROB must be in [0, 1]")

_log("loading color_filter_report ...")
with color_report.open("r", encoding="utf-8") as f:
    color_records = json.load(f)["records"]
color_by_path = {}
for record in color_records:
    raw = record.get("raw_image_path") or ""
    resolved = record.get("resolved_image_path") or ""
    style = record.get("recommended_color_style") or "neutral grayscale"
    if raw:
        color_by_path[raw] = style
    if resolved:
        color_by_path[resolved] = style
_log(f"color_filter_report: {len(color_records)} records, {len(color_by_path)} path keys")

density_by_path = {}
if enable_density:
    _log("loading density_crop_report ...")
    if not density_report_path or not Path(density_report_path).exists():
        raise FileNotFoundError(
            f"Density report not found: {density_report_path}; "
            f"generate it or set ENABLE_DENSITY=false."
        )
    with open(density_report_path, "r", encoding="utf-8") as f:
        for rec in json.load(f)["records"]:
            c = rec.get("crop_instance_mean")
            if c is None:
                continue
            ip = rec.get("image_path") or ""
            rp = rec.get("raw_image_path") or ""
            if ip:
                density_by_path[ip] = c
            if rp:
                density_by_path[rp] = c
    _log(f"density_crop_report: {len(density_by_path)} path keys")

def density_bucket_of(count):
    if not enable_density or count is None:
        return None
    for i, thr in enumerate(density_thresholds):
        if count <= thr:
            return density_bucket_names[i]
    return density_bucket_names[-1]

def stable_unit(key):
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12)

def parse_mix(spec):
    if not spec:
        return []
    pairs = []
    for part in spec.split(","):
        if not part.strip():
            continue
        field, weight = part.split(":", 1)
        weight = float(weight)
        if weight > 0:
            pairs.append((field.strip(), weight))
    total = sum(w for _, w in pairs)
    return [(field, weight / total) for field, weight in pairs] if total > 0 else []

# 这个 color 后训练只使用 structural_prompt_gpt，避免混入 caption/tag prompt。
prompt_mix = []
fallback_fields = [
    prompt_field,
]

def choose_prompt(item, file_name):
    chosen_field = None
    if prompt_mix:
        r = stable_unit(file_name)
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
    return path.resolve()

def _collect_sidecar_paths(image_abs, line_no, require_sidecars=True):
    paths = [(image_abs, line_no)]
    if require_sidecars:
        paths.append((image_abs.with_name(image_abs.stem + "_flowmap" + image_abs.suffix), line_no))
        paths.append((image_abs.with_suffix(".npy"), line_no))
    return paths

def _batch_verify(pending_paths, label, num_workers=64):
    if not verify_conditions or not pending_paths:
        return
    def check(item):
        p, ln = item
        return (str(p), ln) if not p.exists() else None
    missing = []
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for result in pool.map(check, pending_paths):
            if result is not None:
                missing.append(result)
    if missing:
        summary = "; ".join(f"line {ln}: {p}" for p, ln in missing[:20])
        extra = f" (and {len(missing)-20} more)" if len(missing) > 20 else ""
        raise FileNotFoundError(f"{label}: {len(missing)} missing files: {summary}{extra}")
    print(f"[metadata] {label}: verified {len(pending_paths)} paths OK ({num_workers} threads)")

GRAY_RE = re.compile(r"\b(gray|grey|grayscale|monochrome)\b", re.IGNORECASE)

def with_color_style_text(text, color_style):
    text = str(text or "").strip()
    color_style = str(color_style or "").strip()
    if not color_style:
        return text
    if color_style != "neutral grayscale" and color_style.endswith("tint"):
        replacement = f"{color_style} grayscale"
        text = GRAY_RE.sub(replacement, text)
    suffix = f"color_style: {color_style}"
    if text:
        return text + "; " + suffix
    return suffix

def with_density_text(text, density_label):
    text = str(text or "").strip()
    density_label = str(density_label or "").strip()
    if not density_label:
        return text
    suffix = f"instance_density: {density_label}"
    if text:
        return text + "; " + suffix
    return suffix

def sample_key_for(label, file_name, visual_color_style, variant, repeat_idx):
    style_key = re.sub(r"[^a-z0-9]+", "_", visual_color_style.lower()).strip("_") or "none"
    digest = hashlib.md5(file_name.encode("utf-8")).hexdigest()[:12]
    return f"{label}:{variant}:{style_key}:r{repeat_idx}:{digest}"

def load_base_records(src, label, exclude_names=None, require_sidecars=True):
    exclude_names = exclude_names or set()
    records = []
    field_counts = Counter()
    detected_counts = Counter()
    density_counts = Counter()
    skipped = 0
    pending_verify = []
    with src.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            raw_image_path = item.get("images") or item.get("image") or item.get("file_name")
            if isinstance(raw_image_path, list):
                raw_image_path = raw_image_path[0] if raw_image_path else ""
            if not raw_image_path:
                raise KeyError(f"{label} line {line_no}: missing image path")
            image_abs = resolve_image_path(str(raw_image_path))
            pending_verify.extend(_collect_sidecar_paths(image_abs, line_no, require_sidecars))
            try:
                file_name = str(image_abs.relative_to(data_root))
            except ValueError as exc:
                raise ValueError(
                    f"{label} line {line_no}: image path {image_abs} is not under DATA_ROOT {data_root}"
                ) from exc
            if file_name in exclude_names:
                skipped += 1
                continue
            base_text, used_field = choose_prompt(item, file_name)
            detected_style = (
                color_by_path.get(str(image_abs))
                or color_by_path.get(str(raw_image_path))
                or "neutral grayscale"
            )
            density_count = density_by_path.get(str(image_abs))
            if density_count is None:
                density_count = density_by_path.get(str(raw_image_path))
            density_bucket = density_bucket_of(density_count)
            records.append(
                {
                    "file_name": file_name,
                    "base_text": base_text,
                    "prompt_field": used_field,
                    "detected_color_style": detected_style,
                    "density_count": density_count,
                    "density_bucket": density_bucket,
                }
            )
            field_counts[used_field] += 1
            detected_counts[detected_style] += 1
            density_counts[density_bucket or "<none>"] += 1
    _batch_verify(pending_verify, label)
    print(f"[metadata] {label}: loaded {len(records)} base samples")
    if skipped:
        print(f"[metadata] {label}: skipped {skipped} excluded samples")
    print(f"[metadata] {label}: prompt field counts: {dict(field_counts)}")
    print(f"[metadata] {label}: detected color_style counts: {dict(detected_counts)}")
    if enable_density:
        print(f"[metadata] {label}: density bucket counts: {dict(density_counts)}")
    return records

def is_native_color(base):
    return base["detected_color_style"] != "neutral grayscale"

def base_visual_style(base):
    return base["detected_color_style"] if is_native_color(base) else "neutral grayscale"

def make_record(base, label, visual_color_style, variant, repeat_idx, allow_dropout=True):
    file_name = base["file_name"]
    sample_key = sample_key_for(label, file_name, visual_color_style, variant, repeat_idx)
    prompt_color_style = visual_color_style
    if allow_dropout and stable_unit("color-style-dropout|" + sample_key) < color_style_dropout_prob:
        prompt_color_style = ""
    density_bucket = base.get("density_bucket")
    prompt_density = density_bucket or ""
    if prompt_density and allow_dropout and stable_unit("density-dropout|" + sample_key) < density_dropout_prob:
        prompt_density = ""
    text = with_color_style_text(base["base_text"], prompt_color_style)
    text = with_density_text(text, prompt_density)
    return {
        "file_name": file_name,
        "sample_key": sample_key,
        "text": text,
        "prompt_field": base["prompt_field"],
        "source": label,
        "variant": variant,
        "color_style": prompt_color_style,
        "image_color_style": visual_color_style,
        "detected_color_style": base["detected_color_style"],
        "color_style_dropped": prompt_color_style == "",
        "instance_density": prompt_density,
        "density_bucket": density_bucket,
        "density_dropped": bool(density_bucket) and prompt_density == "",
        "use_depth_mask": True,
    }

def base_once_records(bases, label, repeat_idx, allow_dropout=True):
    records = []
    for base in bases:
        variant = "native_color" if is_native_color(base) else "neutral_grayscale"
        records.append(make_record(base, label, base_visual_style(base), variant, repeat_idx, allow_dropout))
    return records

def tint_once_records(bases, label, repeat_idx, allow_dropout=True):
    records = []
    for base in bases:
        if is_native_color(base):
            continue
        for tint_style in tint_styles:
            records.append(make_record(base, label, tint_style, "tint", repeat_idx, allow_dropout))
    return records

def summarize_records(label, records):
    variants = Counter(record["variant"] for record in records)
    image_styles = Counter(record["image_color_style"] for record in records)
    prompt_styles = Counter(record["color_style"] or "<dropout>" for record in records)
    density_img = Counter((record.get("density_bucket") or "<none>") for record in records)
    density_prompt = Counter((record.get("instance_density") or "<dropout/none>") for record in records)
    print(f"[metadata] {label}: generated {len(records)} samples")
    print(f"[metadata] {label}: variant counts: {dict(variants)}")
    print(f"[metadata] {label}: image color_style counts: {dict(image_styles)}")
    print(f"[metadata] {label}: prompt color_style counts: {dict(prompt_styles)}")
    print(f"[metadata] {label}: density bucket (image) counts: {dict(density_img)}")
    print(f"[metadata] {label}: density prompt (after dropout) counts: {dict(density_prompt)}")

def write_records(records, dst):
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    dst.write_text(content, encoding="utf-8")

def build_training_records(bases, label, target_count):
    # 覆盖底座：每个 (图, 风格) 组合各一次（保证颜色/结构覆盖不回退）
    recipes = []  # (base, visual_style, variant)
    for base in bases:
        recipes.append(
            (base, base_visual_style(base),
             "native_color" if is_native_color(base) else "neutral_grayscale")
        )
        if not is_native_color(base):
            for tint_style in tint_styles:
                recipes.append((base, tint_style, "tint"))
    if len(recipes) > target_count:
        raise ValueError(
            f"{label}: one tint epoch plus base records has {len(recipes)} samples, "
            f"which exceeds target {target_count}"
        )
    records = [make_record(b, label, style, variant, 0) for (b, style, variant) in recipes]

    budget = target_count - len(records)
    if budget <= 0:
        return records

    # 在底座之上按密度桶做 1/count^alpha 温和过采样：稀有高密度桶被抬上来，但不完全均衡，
    # 避免把少数极端图重复到过拟合。过采样仍带 tint，颜色保持均衡。
    if enable_density:
        bucket_counts = Counter(b.get("density_bucket") for b in bases)
        bucket_counts.pop(None, None)
        max_count = max(bucket_counts.values()) if bucket_counts else 1

        def _w(bucket):
            if bucket is None:
                return 1.0
            c = max(bucket_counts.get(bucket, 0), density_sampling_min_count)
            return (max_count / c) ** density_sampling_alpha

        weights = [_w(b.get("density_bucket")) for (b, style, variant) in recipes]
    else:
        weights = [1.0] * len(recipes)

    total_w = sum(weights) or 1.0
    exp = [budget * w / total_w for w in weights]
    extra = [int(x) for x in exp]
    rem = [x - e for x, e in zip(exp, extra)]
    leftover = budget - sum(extra)
    for i in sorted(range(len(recipes)), key=lambda i: (-rem[i], i))[:leftover]:
        extra[i] += 1

    for i, (b, style, variant) in enumerate(recipes):
        for k in range(extra[i]):
            records.append(make_record(b, label, style, variant, k + 1))
    return records

def build_validation_records(bases, label):
    return tint_once_records(bases, label, 0, allow_dropout=False) + base_once_records(
        bases, label, 0, allow_dropout=False
    )

_log("loading golden metadata ...")
golden_bases = load_base_records(golden_src, "golden_0506")
_log(f"building golden training records (target={target_meta_samples * golden_repeat}) ...")
training_target = target_meta_samples * golden_repeat
golden_records = build_training_records(golden_bases, "golden_0506", training_target)
_log(f"writing golden training records ({len(golden_records)}) ...")
write_records(golden_records, golden_dst)
summarize_records("golden_0506_train", golden_records)

_log("building golden validation records ...")
golden_validation_records = build_validation_records(golden_bases, "golden_0506_val")
_log(f"golden validation: {len(golden_validation_records)} records")

_log("loading uniset_extra metadata ...")
excluded_for_uniset = {r["file_name"] for r in golden_bases}
uniset_extra_bases = load_base_records(
    full_src,
    "uniset_extra",
    exclude_names=excluded_for_uniset,
    require_sidecars=False,
)
_log(f"building uniset_extra validation records ...")
uniset_extra_records = build_validation_records(uniset_extra_bases, "uniset_extra")
_log(f"writing uniset_extra validation ({len(uniset_extra_records)}) ...")
write_records(uniset_extra_records, uniset_extra_dst)
summarize_records("uniset_extra_validation", uniset_extra_records)

synthetic_base_prompts = [
    "imaging_style: electron microscopy; subject: particles; morphology: cubic to subcubic faceted blocks; size_distribution: broad, polydisperse; spatial_layout: dense center cluster with sparse edges; surface_texture: rough, finely textured; boundary_cues: mostly separated with occasional contact; image_quality: sharp focus, moderate noise",
    "imaging_style: electron microscopy; subject: near-spherical powder particles; morphology: rounded smooth convex particles mixed with small satellites; size_distribution: mildly polydisperse; spatial_layout: frame-filling dense packing; surface_texture: smooth to slightly granular; boundary_cues: frequent contact, mostly clear outlines; image_quality: crisp depth cues",
    "imaging_style: electron microscopy; subject: nanoscale particles; morphology: small quasi-spherical dark spots; size_distribution: nearly monodisperse; spatial_layout: sparse random dispersion with one loose cluster; surface_texture: unresolved interiors; boundary_cues: soft but separable edges; image_quality: noisy background",
    "imaging_style: EBSD map; subject: polycrystalline grain structure; morphology: irregular equiaxed polygons; size_distribution: moderate variation; spatial_layout: dense space-filling tessellation; surface_texture: smooth interiors with fine speckle; boundary_cues: sharp contiguous boundaries, clearly separable; image_quality: fine pixel noise",
]
all_color_styles = ["neutral grayscale"] + tint_styles
all_density_buckets = list(density_bucket_names) if enable_density else []
import random as _rng
_rng.seed(42)
synthetic_records = []
for base_prompt in synthetic_base_prompts:
    cs = _rng.choice(all_color_styles)
    text = base_prompt + f"; color_style: {cs}"
    if all_density_buckets:
        dens = _rng.choice(all_density_buckets)
        text += f"; instance_density: {dens}"
    synthetic_records.append({
        "text": text,
        "prompt_field": "synthetic_color_style",
        "source": "synthetic_color_style",
        "color_style": cs,
        "use_depth_mask": True,
    })
with synthetic_combo_dst.open("w", encoding="utf-8") as fout:
    for record in synthetic_records:
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")

_log("writing combined training meta ...")
combined = []
combined.extend(golden_records)
write_records(combined, combined_dst)

_log("writing combined validation meta ...")
validation_records = golden_validation_records + uniset_extra_records + synthetic_records
write_records(validation_records, validation_dst)

_log("metadata preparation done")
print(f"[metadata] combined -> {combined_dst}")
print(f"[metadata] validation -> {validation_dst}")
print(f"[metadata] repeat golden={golden_repeat}")
print(f"[metadata] target train samples={training_target}")
print(f"[metadata] combined count={len(combined)}")
print(f"[metadata] tint styles={tint_styles}")
print(f"[metadata] color_style dropout prob={color_style_dropout_prob}")
print(f"[metadata] density enabled={enable_density} thresholds={density_thresholds} buckets={density_bucket_names}")
print(f"[metadata] density dropout={density_dropout_prob} sampling_alpha={density_sampling_alpha} min_count={density_sampling_min_count}")
PY
fi  # end metadata cache check

META_A="${COMBINED_META}"
META_B="${COMBINED_META}"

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
GRAD_ACCUM=1
EFFECTIVE_BATCH="${PER_STEP_BATCH}"
MAX_STEPS=$(( TOTAL_SAMPLES / EFFECTIVE_BATCH ))
CKPT_STEPS=$(( CKPT_SAMPLES / EFFECTIVE_BATCH ))
VALIDATION_STEPS=$(( VALIDATION_SAMPLES / EFFECTIVE_BATCH ))

if [ -n "${MAX_STEPS_OVERRIDE}" ]; then MAX_STEPS="${MAX_STEPS_OVERRIDE}"; fi
if [ -n "${VALIDATION_STEPS_OVERRIDE}" ]; then VALIDATION_STEPS="${VALIDATION_STEPS_OVERRIDE}"; fi
if [ "${MAX_STEPS}" -lt 1 ]; then MAX_STEPS=1; fi
if [ "${CKPT_STEPS}" -lt 1 ]; then CKPT_STEPS=1; fi
if [ "${VALIDATION_STEPS}" -lt 1 ]; then VALIDATION_STEPS=1; fi

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi

echo "=========================================="
echo " Z-Image TIDE Color-Style Training (from base TIDE)"
echo " GPUs          : ${NUM_GPUS} (${GPU_LIST})"
echo " exp           : ${EXP_NAME}"
echo " output        : ${OUTPUT_DIR}"
echo " init_from_tide: ${INIT_FROM_TIDE}"
echo " golden_meta   : ${GOLDEN_META}"
echo " color_report  : ${COLOR_FILTER_REPORT}"
echo " combined_meta : ${COMBINED_META}"
echo " validation_meta: ${VALIDATION_META}"
echo " golden_repeat : ${GOLDEN_REPEAT}"
echo " prompt_field  : ${PROMPT_FIELD}"
echo " target_meta   : ${TARGET_META_SAMPLES}"
echo " tint_styles   : ${COLOR_TINT_STYLES}"
echo " color_dropout : ${COLOR_STYLE_DROPOUT_PROB}"
echo " density       : ${ENABLE_DENSITY}  (thr=${DENSITY_THRESHOLDS} | drop=${DENSITY_DROPOUT_PROB} | alpha=${DENSITY_SAMPLING_ALPHA})"
echo " batch/gpu     : ${BATCH_SIZE}"
echo " global batch  : ${EFFECTIVE_BATCH}"
echo " total samples : ${TOTAL_SAMPLES}"
echo " max_steps     : ${MAX_STEPS}"
echo " lr            : ${LR}"
echo " p_split       : ${P_SPLIT}"
echo " mixed_prec    : ${MIXED_PRECISION}"
echo "=========================================="

if [ "${PREPARE_ONLY}" = "true" ]; then
    echo "PREPARE_ONLY=true: metadata and weights-only init checkpoint are ready; skip training."
    exit 0
fi

OPTIONAL_ARGS=""
if [ "${GRADIENT_CHECKPOINTING}" = "true" ]; then OPTIONAL_ARGS="${OPTIONAL_ARGS} --gradient_checkpointing"; fi
if [ -n "${PYRAMID_NOISE}" ]; then OPTIONAL_ARGS="${OPTIONAL_ARGS} --pyramid_noise"; fi
if [ -n "${RESUME}" ]; then OPTIONAL_ARGS="${OPTIONAL_ARGS} --resume_from_checkpoint ${RESUME}"; fi
if [ "${USE_VAE_CACHE}" = "true" ]; then OPTIONAL_ARGS="${OPTIONAL_ARGS} --use_vae_cache"; fi
if [ "${VALIDATE_AT_START}" = "true" ]; then OPTIONAL_ARGS="${OPTIONAL_ARGS} --validate_at_start"; fi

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
        --color_style_augment \
        --disable_text_embed_cache \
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
