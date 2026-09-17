#!/usr/bin/env bash
set -euo pipefail

# Sample post-trained TIDE/Z-Image with four structural attribute variants per Uni JSONL row.
# The output keeps the original relative data path and appends _0/_1/_2/_3.

PROJECT_DIR="/instrument/micro_img/users/wanghuihan/code/Z-Image"
cd "${PROJECT_DIR}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/zimage

JSONL_PATH="${JSONL_PATH:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"  # 0 means use all rows.
OUTPUT_DIR="${OUTPUT_DIR:-./data_samples_zimage_prompt_combo}"
PLAN_DIR="${PLAN_DIR:-${OUTPUT_DIR}/_plans}"
PLAN_PATH="${PLAN_PATH:-${PLAN_DIR}/sampling_plan.json}"
PREPARE_ONLY="${PREPARE_ONLY:-false}"
PROMPT_COMBO_SEED="${PROMPT_COMBO_SEED:-}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-./logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_${RUN_ID}.log}"

MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"
TIDE_CHECKPOINT="${TIDE_CHECKPOINT:-outputs/tide_zimage_image_lora_mini_base_golden_fullcond_0508gaomidu_post_v1/checkpoint-30000}"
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
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

if [ "${NUM_SHARDS}" -gt 1 ]; then
  PLAN_PATH="${PLAN_DIR}/sampling_plan_shard${SHARD}of${NUM_SHARDS}.json"
  LOG_FILE="${LOG_DIR}/sample_${RUN_ID}_shard${SHARD}of${NUM_SHARDS}.log"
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
echo "Uni post TIDE/Z-Image prompt-combo sampling"
echo "start time         : $(date '+%F %T')"
echo "pid                : $$"
echo "project dir        : ${PROJECT_DIR}"
echo "jsonl              : ${JSONL_PATH}"
echo "data root          : ${DATA_ROOT}"
echo "prompt combo mode  : structural attribute replacement"
echo "max prompts        : ${MAX_PROMPTS}"
echo "prompt combo seed  : ${PROMPT_COMBO_SEED:-<random>}"
echo "output dir         : ${OUTPUT_DIR}"
echo "sampling plan      : ${PLAN_PATH}"
echo "log file           : ${LOG_FILE}"
echo "prepare only       : ${PREPARE_ONLY}"
echo "checkpoint         : ${TIDE_CHECKPOINT}"
echo "seed               : ${SEED:-<none>}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<all visible>}"
echo "num_processes      : ${NUM_GPUS}"
echo "low_vram           : ${LOW_VRAM}"
echo "shard              : ${SHARD}/${NUM_SHARDS}"
echo "============================================================"

export JSONL_PATH DATA_ROOT PLAN_PATH MAX_PROMPTS PROMPT_COMBO_SEED SHARD NUM_SHARDS

python - <<'PY'
from __future__ import annotations

import json
import os
import random
import secrets
from pathlib import Path

jsonl_path = Path(os.environ["JSONL_PATH"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
plan_path = Path(os.environ["PLAN_PATH"])
max_prompts = int(os.environ["MAX_PROMPTS"])
shard_idx = int(os.environ.get("SHARD", "0"))
num_shards = int(os.environ.get("NUM_SHARDS", "1"))
prompt_combo_seed = (
    int(os.environ["PROMPT_COMBO_SEED"])
    if os.environ.get("PROMPT_COMBO_SEED")
    else secrets.randbits(63)
)
rng = random.Random(prompt_combo_seed)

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

SAMPLES_PER_PROMPT = 4

REPLACEMENT_POOLS = {
    "visual_style": [
        "grayscale high-contrast electron microscopy micrograph",
        "grayscale low-contrast electron microscopy micrograph",
        "bright-field style, bright background with darker gray particles",
        "dark-field style, dark background with bright particles",
        "subtle blue-tinted grayscale micrograph",
        "warm sepia brown-tinted grayscale micrograph",
    ],
    "morphology": [
        "rounded near-spherical particles",
        "faceted polygonal particles",
        "elongated rod-like particles",
        "thin fibrous network-like structures",
        "irregular aggregated granular particles",
        "plate-like flakes with angular outlines",
    ],
    "size_distribution": [
        "narrow with minor variation",
        "broad polydisperse",
        "small with slight variation",
        "bimodal mixture of small and large particles",
        "large objects with moderate variation",
    ],
    "spatial_layout": [
        "sparse random distribution with large voids",
        "moderately dense random distribution",
        "closely packed clusters with irregular voids",
        "very dense clustered packing with narrow gaps",
        "semi-aligned bundles with local crossings",
        "heterogeneous clustered patches with intervening sparse gaps",
    ],
    "surface_texture": [
        "smooth to slightly rough",
        "smooth to faintly mottled",
        "grainy and noisy surface texture",
        "rough granular texture",
        "diffuse low-detail interiors",
    ],
    "boundary_cues": [
        "mostly clear separable edges, occasional contact",
        "sharp separable edges, little overlap",
        "soft edges, mostly separable, limited overlap",
        "many touching edges, still mostly separable",
        "unclear diffuse boundaries with partial overlap",
    ],
    "image_quality": [
        "sharp focus, high contrast, clean background",
        "soft focus, low contrast, muted gray tones",
        "noticeable grainy noise, moderate contrast",
        "moderate contrast, slight grain",
        "clean bright background, moderate contrast",
    ],
}

FIELD_GROUPS = [
    ["visual_style", "image_quality"],
    ["morphology", "size_distribution"],
    ["spatial_layout", "boundary_cues"],
    ["surface_texture", "boundary_cues"],
    ["morphology", "spatial_layout"],
    ["visual_style", "spatial_layout", "image_quality"],
    ["morphology", "size_distribution", "boundary_cues"],
    ["visual_style", "surface_texture", "image_quality"],
]


def parse_structural_prompt(text: str) -> dict[str, str]:
    fields = {}
    for part in text.split(";"):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key and value:
            fields[key] = value
    return fields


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


def structural_fields_for(item: dict) -> dict[str, str]:
    text = item.get("structural_prompt_gpt")
    if isinstance(text, str) and text.strip():
        fields = parse_structural_prompt(text)
        if fields:
            return fields
    # Fallback keeps the script runnable on imperfect metadata.
    fallback = item.get("detailed_caption_gpt") or item.get("detailed_caption") or item.get("tag_prompt_gpt") or item.get("text") or ""
    return {
        "imaging_style": "electron microscopy",
        "visual_style": "grayscale",
        "subject": str(fallback).strip() or "particles",
        "image_quality": "moderate contrast",
    }


def choose_replacement(field: str, current_value: str) -> str:
    pool = REPLACEMENT_POOLS[field]
    candidates = [value for value in pool if value.strip().lower() != current_value.strip().lower()]
    return rng.choice(candidates or pool)


def build_attribute_combo_prompts(item: dict) -> list[tuple[dict, str]]:
    base_fields = structural_fields_for(item)
    combos = []
    for combo_idx in range(SAMPLES_PER_PROMPT):
        fields_to_replace = rng.choice(FIELD_GROUPS)
        replacements = {
            field: choose_replacement(field, base_fields.get(field, ""))
            for field in fields_to_replace
        }
        fields = dict(base_fields)
        fields.update(replacements)
        combo = {
            "name": f"random_structural_attr_combo_{combo_idx}",
            "replacements": replacements,
            "description": f"randomly replace {', '.join(fields_to_replace)}",
        }
        combos.append((combo, format_structural_prompt(fields)))
    return combos


def output_relpath_for(image_path: str, combo_idx: int, line_idx: int) -> str:
    if image_path and image_path != "synthetic_prompt/no_reference.png":
        path = Path(image_path)
        try:
            rel = path.resolve().relative_to(data_root) if path.is_absolute() else path
        except ValueError:
            rel = Path(*path.parts[-3:]) if len(path.parts) >= 3 else Path(path.name)
    else:
        rel = Path("synthetic_prompt") / f"line_{line_idx + 1:06d}.png"
    suffix = rel.suffix or ".png"
    return str(rel.with_name(f"{rel.stem}_{combo_idx}{suffix}"))


records = []
with jsonl_path.open("r", encoding="utf-8") as f:
    for line_idx, line in enumerate(f):
        if not line.strip():
            continue
        item = json.loads(line)
        image_path = item.get("images") or item.get("image") or item.get("file_name") or "synthetic_prompt/no_reference.png"
        records.append({"line_idx": line_idx, "item": item, "file_name": image_path})
        if max_prompts > 0 and len(records) >= max_prompts:
            break

if num_shards > 1:
    total = len(records)
    records = records[shard_idx::num_shards]
    print(f"Shard {shard_idx}/{num_shards}: {len(records)}/{total} prompts")

samples = []
for prompt_idx, record in enumerate(records):
    for combo_idx, (combo, prompt) in enumerate(build_attribute_combo_prompts(record["item"])):
        out_idx = len(samples)
        samples.append(
            {
                "index": out_idx,
                "file_name": record["file_name"],
                "output_relpath": output_relpath_for(record["file_name"], combo_idx, record["line_idx"]),
                "text": prompt,
                "subcategory": combo["name"],
                "group": "uni_prompt_combo_sample",
                "sample_id": f"uni_{prompt_idx:06d}_prompt_combo_{combo_idx}",
                "source_dataset": "uni_0428uniset_v4",
                "compare_axis": "structural_attribute_replacement",
                "variable_field": ",".join(combo["replacements"].keys()) or "none",
                "variable_value": combo["name"],
                "replacement_values": combo["replacements"],
                "expected_check": f"Structural prompt attribute replacement: {combo['description']}.",
                "source_line": record["line_idx"] + 1,
                "combo_idx": combo_idx,
                "combo_name": combo["name"],
            }
        )

plan = {
    "total": len(samples),
    "groups": {"uni_prompt_combo_sample": len(samples)},
    "prompt_count": len(records),
    "samples_per_prompt": SAMPLES_PER_PROMPT,
    "source_jsonl": str(jsonl_path),
    "data_root": str(data_root),
    "prompt_combo_mode": "random_structural_attribute_replacement",
    "prompt_combo_seed": prompt_combo_seed,
    "replacement_pools": REPLACEMENT_POOLS,
    "field_groups": FIELD_GROUPS,
    "samples": samples,
}
plan_path.parent.mkdir(parents=True, exist_ok=True)
plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Wrote sampling plan: {plan_path}")
print(f"Prompts: {len(records)}")
print(f"Samples: {len(samples)}")
PY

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
  SWANLAB_EXP="prompt_combo"
  [ "${NUM_SHARDS}" -gt 1 ] && SWANLAB_EXP="prompt_combo_shard${SHARD}of${NUM_SHARDS}"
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
