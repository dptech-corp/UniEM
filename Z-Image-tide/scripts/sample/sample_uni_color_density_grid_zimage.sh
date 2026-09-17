#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec /usr/bin/env bash "$0" "$@"
fi
set -euo pipefail

# ============================================================
# Z-Image TIDE Color×Density Full-Grid Sampling
#
# For each selected prompt, generate 18 color_styles × 5 density levels = 90 images.
# Prompt allocation: every leaf folder gets at least 1 prompt; extra budget goes
# to the smallest folders first (boost minority samples).
#
# Usage:
#   bash scripts/sample/sample_uni_color_density_grid_zimage.sh
#   PREPARE_ONLY=true bash scripts/sample/sample_uni_color_density_grid_zimage.sh
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/sample/sample_uni_color_density_grid_zimage.sh
# ============================================================

PROJECT_DIR="/instrument/micro_img/users/wanghuihan/code/Z-Image"
cd "${PROJECT_DIR}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/zimage

# ---------- Data ----------
JSONL_PATH="${JSONL_PATH:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_FALLBACK_FIELDS="${PROMPT_FALLBACK_FIELDS:-structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt}"

# ---------- Grid axes ----------
COLOR_TINT_STYLES="${COLOR_TINT_STYLES:-dark red tint,light red tint,deep crimson tint,soft pink tint,orange tint,amber yellow tint,warm sepia tint,dark blue tint,light blue tint,cyan tint,teal tint,dark green tint,light green tint,lime green tint,purple tint,lavender tint,magenta tint}"
COLOR_STYLES="${COLOR_STYLES:-neutral grayscale,${COLOR_TINT_STYLES}}"

DENSITY_BUCKETS="${DENSITY_BUCKETS:-low,medium,high,very high,ultra high}"
# spatial_layout text for each density bucket (same order as DENSITY_BUCKETS)
DENSITY_LAYOUT_LOW="${DENSITY_LAYOUT_LOW:-sparse scattered distribution with wide separation}"
DENSITY_LAYOUT_MEDIUM="${DENSITY_LAYOUT_MEDIUM:-moderately spaced distribution with some clustering}"
DENSITY_LAYOUT_HIGH="${DENSITY_LAYOUT_HIGH:-dense distribution with frequent contact}"
DENSITY_LAYOUT_VERY_HIGH="${DENSITY_LAYOUT_VERY_HIGH:-very dense clustered packing with narrow gaps}"
DENSITY_LAYOUT_ULTRA_HIGH="${DENSITY_LAYOUT_ULTRA_HIGH:-extremely dense packing with minimal separation}"

# ---------- Allocation ----------
TARGET_TOTAL="${TARGET_TOTAL:-20000}"
PROMPT_PICK_SEED="${PROMPT_PICK_SEED:-42}"

# ---------- Model ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"
TIDE_CHECKPOINT="${TIDE_CHECKPOINT:-outputs/tide_zimage_color_style_from_base_tide_v1/checkpoint-585000}"
PRETRAINED_LORA_PATH="${PRETRAINED_LORA_PATH:-outputs/lora_zimage_base_v2_stratified}"
MINI_TRANSFORMER_PATH="${MINI_TRANSFORMER_PATH:-checkpoint-286500}"

# ---------- Generation ----------
RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-4.0}"
SEED="${SEED-}"
_auto_detect_low_vram() {
  python - <<'PY'
import torch
if torch.cuda.is_available():
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("true" if mem_gb < 30 else "false")
else:
    print("false")
PY
}
LOW_VRAM="${LOW_VRAM:-$(_auto_detect_low_vram)}"

# ---------- Output ----------
OUTPUT_DIR="${OUTPUT_DIR:-./data_samples_zimage_color_density_grid}"
PLAN_DIR="${PLAN_DIR:-${OUTPUT_DIR}/_plans}"
PLAN_PATH="${PLAN_PATH:-${PLAN_DIR}/sampling_plan.json}"
REUSE_EXISTING_PLAN="${REUSE_EXISTING_PLAN:-true}"
PREPARE_ONLY="${PREPARE_ONLY:-false}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-./logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_color_density_grid_${RUN_ID}.log}"

# ---------- Sharding ----------
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"

# ---------- Logging ----------
SWANLAB_PROJECT="${SWANLAB_PROJECT:-}"
SWANLAB_EXPERIMENT_PREFIX="${SWANLAB_EXPERIMENT_PREFIX:-color_density_grid}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

if [ "${NUM_SHARDS}" -gt 1 ]; then
  PLAN_PATH="${PLAN_DIR}/sampling_plan_shard${SHARD}of${NUM_SHARDS}.json"
  LOG_FILE="${LOG_DIR}/sample_color_density_grid_${RUN_ID}_shard${SHARD}of${NUM_SHARDS}.log"
fi

PLAN_REUSED=false
if [ "${REUSE_EXISTING_PLAN}" = "true" ] || [ "${REUSE_EXISTING_PLAN}" = "1" ]; then
  # 只复用本运行规范路径下的 plan (${PLAN_PATH}):
  #   非分片 -> ${PLAN_DIR}/sampling_plan.json
  #   分片   -> ${PLAN_DIR}/sampling_plan_shard{SHARD}of{NUM_SHARDS}.json
  # 绝不 fallback 到 ${OUTPUT_DIR}/sampling_plan.json: 否则该文件一旦存在, 每个
  # shard 都会被劫持到同一份 plan, 多任务并发写同一批输出文件造成 PNG 损坏。
  if [ -f "${PLAN_PATH}" ]; then
    PLAN_REUSED=true
  fi
fi

detect_num_gpus() {
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    python - <<'PY'
import os
visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
print(len(visible))
PY
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l
    return
  fi
  echo 0
}

NUM_GPUS="$(detect_num_gpus | tr -d '[:space:]')"
if [ -z "${NUM_GPUS}" ] || [ "${NUM_GPUS}" -lt 1 ]; then
  echo "ERROR: no GPU detected." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "$(dirname "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================"
echo "Z-Image TIDE Color×Density Full-Grid Sampling"
echo "start time          : $(date '+%F %T')"
echo "pid                 : $$"
echo "project dir         : ${PROJECT_DIR}"
echo "jsonl               : ${JSONL_PATH}"
echo "data root           : ${DATA_ROOT}"
echo "prompt field        : ${PROMPT_FIELD}"
echo "color styles        : ${COLOR_STYLES}"
echo "density buckets     : ${DENSITY_BUCKETS}"
echo "target total        : ${TARGET_TOTAL}"
echo "prompt pick seed    : ${PROMPT_PICK_SEED}"
echo "output dir          : ${OUTPUT_DIR}"
echo "sampling plan       : ${PLAN_PATH}"
echo "plan reused         : ${PLAN_REUSED}"
echo "prepare only        : ${PREPARE_ONLY}"
echo "checkpoint          : ${TIDE_CHECKPOINT}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<all visible>}"
echo "num_processes       : ${NUM_GPUS}"
echo "low_vram            : ${LOW_VRAM}"
echo "shard               : ${SHARD}/${NUM_SHARDS}"
echo "============================================================"

# ===================== Plan Generation =====================
if [ "${PLAN_REUSED}" = "true" ]; then
  echo "Reusing existing sampling plan: ${PLAN_PATH}"
else
  export JSONL_PATH DATA_ROOT PROMPT_FIELD PROMPT_FALLBACK_FIELDS
  export COLOR_STYLES DENSITY_BUCKETS TARGET_TOTAL PROMPT_PICK_SEED
  export DENSITY_LAYOUT_LOW DENSITY_LAYOUT_MEDIUM DENSITY_LAYOUT_HIGH
  export DENSITY_LAYOUT_VERY_HIGH DENSITY_LAYOUT_ULTRA_HIGH
  export PLAN_PATH SHARD NUM_SHARDS

  python - <<'PY'
from __future__ import annotations

import json
import os
import random
import re
from collections import OrderedDict
from pathlib import Path

jsonl_path = Path(os.environ["JSONL_PATH"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
prompt_field = os.environ["PROMPT_FIELD"]
fallback_fields = [x.strip() for x in os.environ["PROMPT_FALLBACK_FIELDS"].split(",") if x.strip()]
if prompt_field not in fallback_fields:
    fallback_fields.insert(0, prompt_field)
color_styles = [x.strip() for x in os.environ["COLOR_STYLES"].split(",") if x.strip()]
density_buckets = [x.strip() for x in os.environ["DENSITY_BUCKETS"].split(",") if x.strip()]
target_total = int(os.environ["TARGET_TOTAL"])
prompt_pick_seed = int(os.environ["PROMPT_PICK_SEED"])
plan_path = Path(os.environ["PLAN_PATH"])
shard_idx = int(os.environ.get("SHARD", "0"))
num_shards = int(os.environ.get("NUM_SHARDS", "1"))

density_layout_map = {
    "low": os.environ["DENSITY_LAYOUT_LOW"],
    "medium": os.environ["DENSITY_LAYOUT_MEDIUM"],
    "high": os.environ["DENSITY_LAYOUT_HIGH"],
    "very high": os.environ["DENSITY_LAYOUT_VERY_HIGH"],
    "ultra high": os.environ["DENSITY_LAYOUT_ULTRA_HIGH"],
}

samples_per_prompt = len(color_styles) * len(density_buckets)
max_prompts = target_total // samples_per_prompt
print(f"Grid: {len(color_styles)} colors × {len(density_buckets)} densities = {samples_per_prompt} per prompt")
print(f"Target: {target_total} images → max {max_prompts} prompts")

GRAY_RE = re.compile(r"\b(gray|grey|grayscale|monochrome)\b", re.IGNORECASE)
STRUCTURAL_KEYS = [
    "imaging_style", "visual_style", "subject", "morphology",
    "size_distribution", "spatial_layout", "surface_texture",
    "boundary_cues", "image_quality",
]


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "none"


def image_path_from(item: dict) -> str:
    raw = item.get("images") or item.get("image") or item.get("file_name") or ""
    if isinstance(raw, list):
        raw = raw[0] if raw else ""
    return str(raw)


def relative_image_path(image_path: str, line_idx: int) -> Path:
    if not image_path:
        return Path("synthetic_prompt") / f"line_{line_idx + 1:06d}.png"
    path = Path(image_path)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(data_root)
        except ValueError:
            return Path(*path.parts[-3:]) if len(path.parts) >= 3 else Path(path.name)
    return path


def choose_prompt(item: dict) -> tuple[str, str]:
    for field in fallback_fields:
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip(), field
    return "", "empty"


def parse_structural_prompt(text: str) -> dict[str, str] | None:
    fields: dict[str, str] = {}
    for part in text.split(";"):
        if ":" not in part:
            return None
        key, value = part.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key and value:
            fields[key] = value
    return fields or None


def format_structural_prompt(fields: dict[str, str]) -> str:
    ordered = []
    for key in STRUCTURAL_KEYS:
        value = fields.get(key)
        if value:
            ordered.append(f"{key}: {value}")
    for key, value in fields.items():
        if key not in STRUCTURAL_KEYS and value:
            ordered.append(f"{key}: {value}")
    return "; ".join(ordered)


def with_density_layout(text: str, density_bucket: str) -> str:
    layout = density_layout_map[density_bucket]
    fields = parse_structural_prompt(text)
    if fields:
        fields["spatial_layout"] = layout
        fields.pop("color_style", None)
        fields.pop("instance_density", None)
        return format_structural_prompt(fields)
    parts = []
    replaced = False
    for part in text.split(";"):
        cleaned = part.strip()
        if not cleaned:
            continue
        key_lower = cleaned.split(":")[0].strip().lower() if ":" in cleaned else ""
        if key_lower == "spatial_layout":
            parts.append(f"spatial_layout: {layout}")
            replaced = True
        elif key_lower in ("color_style", "instance_density"):
            continue
        else:
            parts.append(cleaned)
    if not replaced:
        parts.append(f"spatial_layout: {layout}")
    return "; ".join(parts)


def with_color_style_text(text: str, color_style: str) -> str:
    if color_style != "neutral grayscale" and color_style.endswith("tint"):
        text = GRAY_RE.sub(f"{color_style} grayscale", text)
    parts = []
    for part in text.split(";"):
        cleaned = part.strip()
        if cleaned and not cleaned.lower().startswith("color_style:"):
            parts.append(cleaned)
    parts.append(f"color_style: {color_style}")
    return "; ".join(parts)


def with_density_text(text: str, density_bucket: str) -> str:
    parts = []
    for part in text.split(";"):
        cleaned = part.strip()
        if cleaned and not cleaned.lower().startswith("instance_density:"):
            parts.append(cleaned)
    parts.append(f"instance_density: {density_bucket}")
    return "; ".join(parts)


def output_relpath_for(rel_image_path: Path, color_style: str, density_bucket: str) -> str:
    suffix = rel_image_path.suffix or ".png"
    return str(rel_image_path.with_name(
        f"{rel_image_path.stem}_c_{slugify(color_style)}_d_{slugify(density_bucket)}{suffix}"
    ))


# ---- Load JSONL and group by leaf folder ----
leaf_candidates: OrderedDict[str, list[dict]] = OrderedDict()
with jsonl_path.open("r", encoding="utf-8") as f:
    for line_idx, line in enumerate(f):
        if not line.strip():
            continue
        item = json.loads(line)
        prompt_text, used_field = choose_prompt(item)
        if not prompt_text:
            continue
        image_path = image_path_from(item)
        rel_image = relative_image_path(image_path, line_idx)
        leaf_dir = str(rel_image.parent)
        leaf_candidates.setdefault(leaf_dir, []).append({
            "line_idx": line_idx,
            "file_name": image_path,
            "rel_image": str(rel_image),
            "leaf_dir": leaf_dir,
            "text": prompt_text,
            "prompt_field": used_field,
        })

print(f"Leaf folders: {len(leaf_candidates)}")
print(f"Total valid prompts: {sum(len(v) for v in leaf_candidates.values())}")

# ---- Allocate prompts: 1 per folder minimum, extra to smallest first ----
rng = random.Random(prompt_pick_seed)

# Shuffle candidates within each folder
for candidates in leaf_candidates.values():
    rng.shuffle(candidates)

num_folders = len(leaf_candidates)
budget = max_prompts

# Step 1: allocate 1 per folder
allocation = {leaf: 1 for leaf in leaf_candidates}
budget_remaining = budget - num_folders

# Step 2: sort folders by size ascending, give extra to smallest first
if budget_remaining > 0:
    folders_by_size = sorted(leaf_candidates.keys(), key=lambda k: len(leaf_candidates[k]))
    for leaf in folders_by_size:
        if budget_remaining <= 0:
            break
        available = len(leaf_candidates[leaf]) - allocation[leaf]
        if available > 0:
            allocation[leaf] += 1
            budget_remaining -= 1

# Collect selected prompts
selected_records = []
for leaf, count in allocation.items():
    candidates = leaf_candidates[leaf]
    for i in range(min(count, len(candidates))):
        record = dict(candidates[i])
        record["leaf_prompt_idx"] = i
        selected_records.append(record)

print(f"Selected prompts: {len(selected_records)}")
print(f"Allocation: {sum(1 for v in allocation.values() if v >= 2)} folders with 2+ prompts")

# ---- Apply sharding ----
if num_shards > 1:
    total = len(selected_records)
    selected_records = selected_records[shard_idx::num_shards]
    print(f"Shard {shard_idx}/{num_shards}: {len(selected_records)}/{total} prompts")

# ---- Generate plan: full grid per prompt ----
samples = []
for prompt_idx, record in enumerate(selected_records):
    rel_image = Path(record["rel_image"])
    base_text = record["text"]

    for density_idx, density_bucket in enumerate(density_buckets):
        text_with_density = with_density_layout(base_text, density_bucket)
        text_with_density = with_density_text(text_with_density, density_bucket)

        for color_idx, color_style in enumerate(color_styles):
            final_text = with_color_style_text(text_with_density, color_style)

            sample = {
                "index": len(samples),
                "file_name": record["file_name"],
                "output_relpath": output_relpath_for(rel_image, color_style, density_bucket),
                "text": final_text,
                "subcategory": f"d_{slugify(density_bucket)}_c_{slugify(color_style)}",
                "group": "color_density_grid",
                "sample_id": f"grid_{prompt_idx:04d}_d{density_idx:01d}_c{color_idx:02d}",
                "source_dataset": "uni_0428uniset_v4",
                "compare_axis": "color_style_x_density",
                "color_style": color_style,
                "density_bucket": density_bucket,
                "source_line": record["line_idx"] + 1,
                "leaf_dir": record["leaf_dir"],
                "leaf_prompt_idx": record["leaf_prompt_idx"],
                "prompt_field": record["prompt_field"],
                "color_idx": color_idx,
                "density_idx": density_idx,
            }
            samples.append(sample)

plan = {
    "total": len(samples),
    "samples_per_prompt": samples_per_prompt,
    "prompt_count": len(selected_records),
    "leaf_folder_count": len(leaf_candidates),
    "color_styles": color_styles,
    "density_buckets": density_buckets,
    "density_layout_map": density_layout_map,
    "source_jsonl": str(jsonl_path),
    "data_root": str(data_root),
    "prompt_field": prompt_field,
    "prompt_fallback_fields": fallback_fields,
    "prompt_pick_seed": prompt_pick_seed,
    "target_total": target_total,
    "allocation_strategy": "1_per_folder_then_smallest_first",
    "samples": samples,
}

plan_path.parent.mkdir(parents=True, exist_ok=True)
plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print(f"\nWrote sampling plan: {plan_path}")
print(f"Total samples: {len(samples)}")
print(f"  = {len(selected_records)} prompts × {samples_per_prompt} (grid)")
PY
fi

if [ "${PREPARE_ONLY}" = "true" ]; then
  echo "PREPARE_ONLY=true, skip generation."
  exit 0
fi

# ===================== Generation =====================
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

SEED_ARGS=()
if [ -n "${SEED:-}" ]; then
  SEED_ARGS=(--seed "${SEED}")
fi

LOW_VRAM_ARGS=()
if [ "${LOW_VRAM}" = "true" ] || [ "${LOW_VRAM}" = "1" ]; then
  LOW_VRAM_ARGS=(--low_vram)
fi

SWANLAB_ARGS=()
if [ -n "${SWANLAB_PROJECT}" ]; then
  SWANLAB_EXP="${SWANLAB_EXPERIMENT_PREFIX}"
  [ "${NUM_SHARDS}" -gt 1 ] && SWANLAB_EXP="${SWANLAB_EXPERIMENT_PREFIX}_shard${SHARD}of${NUM_SHARDS}"
  SWANLAB_ARGS=(--swanlab_project "${SWANLAB_PROJECT}" --swanlab_experiment "${SWANLAB_EXP}" --swanlab_mode "${SWANLAB_MODE}")
fi

if [ "${NUM_SHARDS}" -gt 1 ]; then
  TEXT_CACHE_DIR="${TEXT_CACHE_DIR:-${OUTPUT_DIR}/_text_cache_shard${SHARD}of${NUM_SHARDS}}"
else
  TEXT_CACHE_DIR="${TEXT_CACHE_DIR:-${OUTPUT_DIR}/_text_cache}"
fi
TEXT_CACHE_ARGS=()

if [ "${LOW_VRAM}" = "true" ] || [ "${LOW_VRAM}" = "1" ]; then
  if [ ! -f "${TEXT_CACHE_DIR}/manifest.json" ]; then
    echo ""
    echo "=== Phase 1/2: Pre-computing text embeddings ==="
    python eval_tide.py \
      --model_path "${MODEL_PATH}" \
      --tide_checkpoint "${TIDE_CHECKPOINT}" \
      --sampling_plan "${PLAN_PATH}" \
      --output_dir "${OUTPUT_DIR}" \
      --text_cache_dir "${TEXT_CACHE_DIR}" \
      --phase precompute_text
  else
    echo "Text cache already exists at ${TEXT_CACHE_DIR}, skipping precompute."
  fi
  TEXT_CACHE_ARGS=(--text_cache_dir "${TEXT_CACHE_DIR}")
  echo ""
  echo "=== Phase 2/2: Generating images ==="
fi

accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend no \
  eval_tide.py \
    --model_path "${MODEL_PATH}" \
    --tide_checkpoint "${TIDE_CHECKPOINT}" \
    --pretrained_lora_path "${PRETRAINED_LORA_PATH}" \
    --mini_transformer_path "${MINI_TRANSFORMER_PATH}" \
    --sampling_plan "${PLAN_PATH}" \
    --jsonl_path "${JSONL_PATH}" \
    --data_root "${DATA_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --resolution "${RESOLUTION}" \
    --num_inference_steps "${NUM_INFERENCE_STEPS}" \
    --guidance_scale "${GUIDANCE_SCALE}" \
    "${SEED_ARGS[@]}" \
    "${LOW_VRAM_ARGS[@]}" \
    "${TEXT_CACHE_ARGS[@]}" \
    "${SWANLAB_ARGS[@]}" \
    --phase generate

echo "Done. Outputs:"
echo "  image : ${OUTPUT_DIR}/gen_tide_image"
echo "  depth : ${OUTPUT_DIR}/gen_tide_depth"
echo "  mask  : ${OUTPUT_DIR}/gen_tide_mask"
echo "  concat: ${OUTPUT_DIR}/vis_tide_concat"
