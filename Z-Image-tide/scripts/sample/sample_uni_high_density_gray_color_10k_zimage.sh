#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec /usr/bin/env bash "$0" "$@"
fi
set -euo pipefail

# Sample high-density Uni prompts with a balanced gray/color split.
#
# Default behavior:
#   - randomly select about 10k source prompts
#   - emit two samples per source prompt:
#       1) high-density neutral grayscale
#       2) high-density color tint
#   - keep all other prompt attributes unchanged when possible
#   - do not fix generation seed by default
#
# Useful overrides:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/sample/sample_uni_high_density_gray_color_10k_zimage.sh
#   PREPARE_ONLY=true bash scripts/sample/sample_uni_high_density_gray_color_10k_zimage.sh
#   TARGET_PER_MODE=2000 OUTPUT_DIR=./debug_high_density_gray_color bash scripts/sample/sample_uni_high_density_gray_color_10k_zimage.sh

PROJECT_DIR="/instrument/micro_img/users/wanghuihan/code/Z-Image"
cd "${PROJECT_DIR}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/zimage

JSONL_PATH="${JSONL_PATH:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
PROMPT_FIELD="${PROMPT_FIELD:-structural_prompt_gpt}"
PROMPT_FALLBACK_FIELDS="${PROMPT_FALLBACK_FIELDS:-structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt}"
TARGET_PER_MODE="${TARGET_PER_MODE:-10000}"  # 0 means use all valid prompts.
PROMPT_PICK_SEED="${PROMPT_PICK_SEED-random}" # Empty means keep JSONL order; "random" means random seed.
BASE_SAMPLE_SEED="${BASE_SAMPLE_SEED-}"       # Empty means no per-sample fixed seed.
SEED="${SEED-}"                               # Empty means eval_tide.py uses no fixed seed.
OUTPUT_DIR="${OUTPUT_DIR:-./data_samples_zimage_high_density_gray_color_10k}"
PLAN_DIR="${PLAN_DIR:-${OUTPUT_DIR}/_plans}"
PLAN_PATH="${PLAN_PATH:-${PLAN_DIR}/sampling_plan.json}"
EXCLUDE_PLAN_PATH="${EXCLUDE_PLAN_PATH:-}"
REUSE_EXISTING_PLAN="${REUSE_EXISTING_PLAN:-true}"
PREPARE_ONLY="${PREPARE_ONLY:-false}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-./logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_high_density_gray_color_${RUN_ID}.log}"

HIGH_DENSITY_LAYOUT="${HIGH_DENSITY_LAYOUT:-very dense clustered packing with narrow gaps}"
GRAY_STYLE="${GRAY_STYLE:-neutral grayscale}"
COLOR_TINT_STYLES="${COLOR_TINT_STYLES:-dark red tint,light red tint,deep crimson tint,soft pink tint,orange tint,amber yellow tint,warm sepia tint,dark blue tint,light blue tint,cyan tint,teal tint,dark green tint,light green tint,lime green tint,purple tint,lavender tint,magenta tint}"
COLOR_PICK_MODE="${COLOR_PICK_MODE:-cycle}"  # cycle or random.

MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"
TIDE_CHECKPOINT="${TIDE_CHECKPOINT:-outputs/tide_zimage_color_style_from_0508gaomidu_post_v1/checkpoint-30000}"
PRETRAINED_LORA_PATH="${PRETRAINED_LORA_PATH:-outputs/lora_zimage_base_v2_stratified}"
MINI_TRANSFORMER_PATH="${MINI_TRANSFORMER_PATH:-checkpoint-286500}"

RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-4.0}"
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
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-}"
SWANLAB_EXPERIMENT_PREFIX="${SWANLAB_EXPERIMENT_PREFIX:-high_density_gray_color_10k}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

if [ "${NUM_SHARDS}" -gt 1 ]; then
  PLAN_PATH="${PLAN_DIR}/sampling_plan_shard${SHARD}of${NUM_SHARDS}.json"
  LOG_FILE="${LOG_DIR}/sample_high_density_gray_color_${RUN_ID}_shard${SHARD}of${NUM_SHARDS}.log"
fi

PLAN_REUSED=false
if [ "${REUSE_EXISTING_PLAN}" = "true" ] || [ "${REUSE_EXISTING_PLAN}" = "1" ]; then
  if [ "${NUM_SHARDS}" -gt 1 ]; then
    if [ -f "${PLAN_PATH}" ]; then
      PLAN_REUSED=true
    fi
  else
    OUTPUT_PLAN_PATH="${OUTPUT_DIR}/sampling_plan.json"
    if [ -f "${OUTPUT_PLAN_PATH}" ]; then
      PLAN_PATH="${OUTPUT_PLAN_PATH}"
      PLAN_REUSED=true
    elif [ -f "${PLAN_PATH}" ]; then
      PLAN_REUSED=true
    fi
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
  echo "ERROR: no GPU detected. Set CUDA_VISIBLE_DEVICES explicitly." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "$(dirname "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================"
echo "Uni post TIDE/Z-Image high-density gray/color sampling"
echo "start time          : $(date '+%F %T')"
echo "pid                 : $$"
echo "project dir         : ${PROJECT_DIR}"
echo "jsonl               : ${JSONL_PATH}"
echo "data root           : ${DATA_ROOT}"
echo "prompt field        : ${PROMPT_FIELD}"
echo "prompt fallbacks    : ${PROMPT_FALLBACK_FIELDS}"
echo "target per mode     : ${TARGET_PER_MODE}"
echo "prompt pick seed    : ${PROMPT_PICK_SEED:-<jsonl-order>}"
echo "base sample seed    : ${BASE_SAMPLE_SEED:-<eval-seed-plus-index>}"
echo "eval seed           : ${SEED:-<none>}"
echo "high density layout : ${HIGH_DENSITY_LAYOUT}"
echo "gray style          : ${GRAY_STYLE}"
echo "color tint styles   : ${COLOR_TINT_STYLES}"
echo "color pick mode     : ${COLOR_PICK_MODE}"
echo "output dir          : ${OUTPUT_DIR}"
echo "sampling plan       : ${PLAN_PATH}"
echo "reuse existing plan : ${REUSE_EXISTING_PLAN}"
echo "plan reused         : ${PLAN_REUSED}"
echo "exclude plan        : ${EXCLUDE_PLAN_PATH:-<none>}"
echo "log file            : ${LOG_FILE}"
echo "prepare only        : ${PREPARE_ONLY}"
echo "checkpoint          : ${TIDE_CHECKPOINT}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<all visible>}"
echo "num_processes       : ${NUM_GPUS}"
echo "low_vram            : ${LOW_VRAM}"
echo "shard               : ${SHARD}/${NUM_SHARDS}"
echo "============================================================"

if [ "${PLAN_REUSED}" = "true" ]; then
  echo "Reusing existing sampling plan: ${PLAN_PATH}"
else
  export JSONL_PATH DATA_ROOT PROMPT_FIELD PROMPT_FALLBACK_FIELDS TARGET_PER_MODE PROMPT_PICK_SEED
  export BASE_SAMPLE_SEED GRAY_STYLE COLOR_TINT_STYLES COLOR_PICK_MODE HIGH_DENSITY_LAYOUT
  export PLAN_PATH EXCLUDE_PLAN_PATH SHARD NUM_SHARDS

  python - <<'PY'
from __future__ import annotations

import json
import os
import random
import re
import secrets
from pathlib import Path

jsonl_path = Path(os.environ["JSONL_PATH"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
prompt_field = os.environ["PROMPT_FIELD"]
fallback_fields = [x.strip() for x in os.environ["PROMPT_FALLBACK_FIELDS"].split(",") if x.strip()]
if prompt_field not in fallback_fields:
    fallback_fields.insert(0, prompt_field)
target_per_mode = int(os.environ["TARGET_PER_MODE"])
prompt_pick_seed = os.environ.get("PROMPT_PICK_SEED", "")
base_sample_seed_raw = os.environ.get("BASE_SAMPLE_SEED", "")
base_sample_seed = int(base_sample_seed_raw) if base_sample_seed_raw else None
gray_style = os.environ["GRAY_STYLE"].strip()
color_tint_styles = [x.strip() for x in os.environ["COLOR_TINT_STYLES"].split(",") if x.strip()]
color_pick_mode = os.environ.get("COLOR_PICK_MODE", "cycle").strip().lower()
high_density_layout = os.environ["HIGH_DENSITY_LAYOUT"].strip()
plan_path = Path(os.environ["PLAN_PATH"])
exclude_plan_path_raw = os.environ.get("EXCLUDE_PLAN_PATH", "").strip()
shard_idx = int(os.environ.get("SHARD", "0"))
num_shards = int(os.environ.get("NUM_SHARDS", "1"))

if target_per_mode < 0:
    raise ValueError("TARGET_PER_MODE must be >= 0")
if not gray_style:
    raise ValueError("GRAY_STYLE must not be empty")
if not color_tint_styles:
    raise ValueError("COLOR_TINT_STYLES must contain at least one color style")
if color_pick_mode not in {"cycle", "random"}:
    raise ValueError("COLOR_PICK_MODE must be cycle or random")
if not high_density_layout:
    raise ValueError("HIGH_DENSITY_LAYOUT must not be empty")
if not jsonl_path.exists():
    raise FileNotFoundError(f"JSONL_PATH not found: {jsonl_path}")

if prompt_pick_seed.strip().lower() == "random":
    prompt_pick_seed_value = secrets.randbits(63)
elif prompt_pick_seed:
    prompt_pick_seed_value = int(prompt_pick_seed)
else:
    prompt_pick_seed_value = None

GRAY_RE = re.compile(r"\b(gray|grey|grayscale|monochrome)\b", re.IGNORECASE)
STRUCTURAL_KEYS = [
    "imaging_style",
    "visual_style",
    "subject",
    "morphology",
    "size_distribution",
    "spatial_layout",
    "surface_texture",
    "boundary_cues",
    "image_quality",
]
excluded_source_lines: set[int] = set()

if exclude_plan_path_raw:
    exclude_plan_path = Path(exclude_plan_path_raw)
    if not exclude_plan_path.exists():
        raise FileNotFoundError(f"EXCLUDE_PLAN_PATH not found: {exclude_plan_path}")
    with exclude_plan_path.open("r", encoding="utf-8") as f:
        exclude_plan = json.load(f)
    for sample in exclude_plan.get("samples", []):
        source_line = sample.get("source_line")
        if source_line is not None:
            excluded_source_lines.add(int(source_line))


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "none"


def image_path_from(item: dict) -> str:
    raw = item.get("images") or item.get("image") or item.get("file_name") or "synthetic_prompt/no_reference.png"
    if isinstance(raw, list):
        raw = raw[0] if raw else "synthetic_prompt/no_reference.png"
    return str(raw)


def relative_image_path(image_path: str, line_idx: int) -> Path:
    if image_path and image_path != "synthetic_prompt/no_reference.png":
        path = Path(image_path)
        if path.is_absolute():
            try:
                return path.resolve().relative_to(data_root)
            except ValueError:
                return Path(*path.parts[-3:]) if len(path.parts) >= 3 else Path(path.name)
        return path
    return Path("synthetic_prompt") / f"line_{line_idx + 1:06d}.png"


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


def with_high_density_text(text: str) -> str:
    text = str(text or "").strip()
    fields = parse_structural_prompt(text)
    if fields:
        fields["spatial_layout"] = high_density_layout
        return format_structural_prompt(fields)

    parts = []
    replaced = False
    for part in text.split(";"):
        cleaned = part.strip()
        if not cleaned:
            continue
        if cleaned.lower().startswith("spatial_layout:"):
            parts.append(f"spatial_layout: {high_density_layout}")
            replaced = True
        else:
            parts.append(cleaned)
    if not replaced:
        parts.append(f"spatial_layout: {high_density_layout}")
    return "; ".join(parts)


def with_color_style_text(text: str, color_style: str) -> str:
    text = str(text or "").strip()
    color_style = str(color_style or "").strip()
    if color_style != gray_style and color_style.endswith("tint"):
        text = GRAY_RE.sub(f"{color_style} grayscale", text)

    parts = []
    for part in text.split(";"):
        cleaned = part.strip()
        if cleaned and not cleaned.lower().startswith("color_style:"):
            parts.append(cleaned)
    parts.append(f"color_style: {color_style}")
    return "; ".join(parts)


def output_relpath_for(rel_image_path: Path, color_mode: str, color_style: str) -> str:
    suffix = rel_image_path.suffix or ".png"
    return str(
        rel_image_path.with_name(
            f"{rel_image_path.stem}_high_density_{color_mode}_{slugify(color_style)}{suffix}"
        )
    )


records = []
with jsonl_path.open("r", encoding="utf-8") as f:
    for line_idx, line in enumerate(f):
        if not line.strip():
            continue
        source_line = line_idx + 1
        if source_line in excluded_source_lines:
            continue
        item = json.loads(line)
        prompt_text, used_field = choose_prompt(item)
        if not prompt_text:
            continue
        image_path = image_path_from(item)
        rel_image = relative_image_path(image_path, line_idx)
        records.append(
            {
                "line_idx": line_idx,
                "file_name": image_path,
                "rel_image": str(rel_image),
                "leaf_dir": str(rel_image.parent),
                "text": prompt_text,
                "prompt_field": used_field,
            }
        )

if prompt_pick_seed_value is not None:
    rng = random.Random(prompt_pick_seed_value)
    rng.shuffle(records)
else:
    rng = random.Random(0)

if target_per_mode > 0:
    selected_records = records[:target_per_mode]
else:
    selected_records = records

if num_shards > 1:
    total = len(selected_records)
    selected_records = selected_records[shard_idx::num_shards]
    print(f"Shard {shard_idx}/{num_shards}: {len(selected_records)}/{total} selected prompts")

samples = []
mode_counts = {"gray": 0, "color": 0}
for prompt_idx, record in enumerate(selected_records):
    rel_image = Path(record["rel_image"])
    high_density_text = with_high_density_text(record["text"])
    if color_pick_mode == "random":
        color_style = rng.choice(color_tint_styles)
    else:
        color_style = color_tint_styles[prompt_idx % len(color_tint_styles)]

    variants = [
        ("gray", gray_style),
        ("color", color_style),
    ]
    pair_seed = base_sample_seed + prompt_idx if base_sample_seed is not None else None
    for color_idx, (color_mode, style) in enumerate(variants):
        sample = {
            "index": len(samples),
            "file_name": record["file_name"],
            "output_relpath": output_relpath_for(rel_image, color_mode, style),
            "text": with_color_style_text(high_density_text, style),
            "subcategory": f"high_density_{color_mode}",
            "group": "uni_high_density_gray_color_sample",
            "sample_id": f"uni_high_density_{prompt_idx:06d}_{color_mode}_{slugify(style)}",
            "source_dataset": "uni_0428uniset_v4",
            "compare_axis": "density_and_color_mode",
            "variable_field": "spatial_layout,color_style",
            "variable_value": f"{high_density_layout}|{style}",
            "density_layout": high_density_layout,
            "color_mode": color_mode,
            "color_style": style,
            "expected_check": "High-density prompt; gray/color split with other source attributes preserved.",
            "source_line": record["line_idx"] + 1,
            "leaf_dir": record["leaf_dir"],
            "prompt_field": record["prompt_field"],
            "color_idx": color_idx,
        }
        if pair_seed is not None:
            sample["sample_seed"] = pair_seed
        samples.append(sample)
        mode_counts[color_mode] += 1

plan = {
    "total": len(samples),
    "groups": {"uni_high_density_gray_color_sample": len(samples)},
    "mode_counts": mode_counts,
    "prompt_count": len(selected_records),
    "valid_prompt_count": len(records),
    "source_jsonl": str(jsonl_path),
    "data_root": str(data_root),
    "prompt_field": prompt_field,
    "prompt_fallback_fields": fallback_fields,
    "target_per_mode": target_per_mode,
    "prompt_pick_seed": prompt_pick_seed_value,
    "base_sample_seed": base_sample_seed,
    "exclude_plan_path": exclude_plan_path_raw or None,
    "excluded_prompt_count": len(excluded_source_lines),
    "high_density_layout": high_density_layout,
    "gray_style": gray_style,
    "color_tint_styles": color_tint_styles,
    "color_pick_mode": color_pick_mode,
    "samples_per_prompt": 2,
    "samples": samples,
}
plan_path.parent.mkdir(parents=True, exist_ok=True)
plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print(f"Wrote sampling plan: {plan_path}")
print(f"Excluded prompts from plan: {len(excluded_source_lines)}")
print(f"Valid prompts: {len(records)}")
print(f"Selected prompts: {len(selected_records)}")
print(f"Gray samples: {mode_counts['gray']}")
print(f"Color samples: {mode_counts['color']}")
print(f"Samples: {len(samples)}")
PY
fi

if [ "${PREPARE_ONLY}" = "true" ]; then
  echo "PREPARE_ONLY=true, skip generation."
  exit 0
fi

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
  echo "=== Phase 2/2: Generating images (all branches on GPU, no text encoder) ==="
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
