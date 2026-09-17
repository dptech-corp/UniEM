#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec /usr/bin/env bash "$0" "$@"
fi
set -euo pipefail

# ============================================================
# Z-Image TIDE Benchmark-Zeroshot Sampling (base TIDE weights)
#
# For every row in benchmark_zeroshot.jsonl, generate one image per
# available prompt variant (structural_prompt / detailed_caption /
# tag_prompt) extracted from the nested `caption` JSON string field.
# No color_style x density grid, no leaf-folder budget allocation -
# every row and every variant gets sampled once. Seed is left unfixed
# by default.
#
# Usage:
#   bash scripts/sample/sample_benchmark_zeroshot_basetide_zimage.sh
#   PREPARE_ONLY=true bash scripts/sample/sample_benchmark_zeroshot_basetide_zimage.sh
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/sample/sample_benchmark_zeroshot_basetide_zimage.sh
#   MAX_PROMPTS=20 OUTPUT_DIR=./debug_zeroshot bash scripts/sample/sample_benchmark_zeroshot_basetide_zimage.sh
# ============================================================

PROJECT_DIR="/instrument/micro_img/users/wanghuihan/code/Z-Image"
cd "${PROJECT_DIR}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/zimage

# ---------- Data ----------
JSONL_PATH="${JSONL_PATH:-/instrument/micro_img/users/siyuan/data_fly_wheel/benchmark_zeroshot.jsonl}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/siyuan/data_fly_wheel/data_for_aigc_zeroshot}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"  # 0 means use all rows.

# ---------- Model ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"
TIDE_CHECKPOINT="${TIDE_CHECKPOINT:-outputs/tide_zimage_image_lora_mini_base_golden_fullcond_v1}"
PRETRAINED_LORA_PATH="${PRETRAINED_LORA_PATH:-outputs/lora_zimage_base_v2_stratified}"
MINI_TRANSFORMER_PATH="${MINI_TRANSFORMER_PATH:-checkpoint-286500}"

# ---------- Generation ----------
RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-4.0}"
SEED="${SEED-}"  # Empty by default: unfixed/random seed per image.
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
OUTPUT_DIR="${OUTPUT_DIR:-./data_samples_zimage_benchmark_zeroshot_basetide}"
PLAN_DIR="${PLAN_DIR:-${OUTPUT_DIR}/_plans}"
PLAN_PATH="${PLAN_PATH:-${PLAN_DIR}/sampling_plan.json}"
REUSE_EXISTING_PLAN="${REUSE_EXISTING_PLAN:-true}"
PREPARE_ONLY="${PREPARE_ONLY:-false}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-./logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_benchmark_zeroshot_basetide_${RUN_ID}.log}"

# ---------- Sharding ----------
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"

# ---------- Logging ----------
SWANLAB_PROJECT="${SWANLAB_PROJECT:-}"
SWANLAB_EXPERIMENT_PREFIX="${SWANLAB_EXPERIMENT_PREFIX:-benchmark_zeroshot_basetide}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

if [ "${NUM_SHARDS}" -gt 1 ]; then
  PLAN_PATH="${PLAN_DIR}/sampling_plan_shard${SHARD}of${NUM_SHARDS}.json"
  LOG_FILE="${LOG_DIR}/sample_benchmark_zeroshot_basetide_${RUN_ID}_shard${SHARD}of${NUM_SHARDS}.log"
fi

PLAN_REUSED=false
if [ "${REUSE_EXISTING_PLAN}" = "true" ] || [ "${REUSE_EXISTING_PLAN}" = "1" ]; then
  # 只复用本运行规范路径下的 plan (${PLAN_PATH})，绝不 fallback 到别的路径，
  # 避免多个 shard 并发时抢到同一份 plan、互相覆盖输出文件。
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
  echo "ERROR: no GPU detected. Set CUDA_VISIBLE_DEVICES explicitly." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "$(dirname "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================"
echo "Z-Image TIDE Benchmark-Zeroshot Sampling (base TIDE)"
echo "start time          : $(date '+%F %T')"
echo "pid                 : $$"
echo "project dir         : ${PROJECT_DIR}"
echo "jsonl               : ${JSONL_PATH}"
echo "data root           : ${DATA_ROOT}"
echo "max prompts (rows)  : ${MAX_PROMPTS}"
echo "output dir          : ${OUTPUT_DIR}"
echo "sampling plan       : ${PLAN_PATH}"
echo "plan reused         : ${PLAN_REUSED}"
echo "prepare only        : ${PREPARE_ONLY}"
echo "checkpoint          : ${TIDE_CHECKPOINT}"
echo "seed                : ${SEED:-<unfixed>}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<all visible>}"
echo "num_processes       : ${NUM_GPUS}"
echo "low_vram            : ${LOW_VRAM}"
echo "shard               : ${SHARD}/${NUM_SHARDS}"
echo "============================================================"

# ===================== Plan Generation =====================
if [ "${PLAN_REUSED}" = "true" ]; then
  echo "Reusing existing sampling plan: ${PLAN_PATH}"
else
  export JSONL_PATH DATA_ROOT MAX_PROMPTS PLAN_PATH SHARD NUM_SHARDS

  python - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path

jsonl_path = Path(os.environ["JSONL_PATH"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
max_prompts = int(os.environ["MAX_PROMPTS"])
plan_path = Path(os.environ["PLAN_PATH"])
shard_idx = int(os.environ.get("SHARD", "0"))
num_shards = int(os.environ.get("NUM_SHARDS", "1"))

# (source field inside the nested `caption` JSON string, output tag)
PROMPT_VARIANTS = [
    ("structural_prompt", "structural"),
    ("detailed_caption", "detail"),
    ("tag_prompt", "tag"),
]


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


def output_relpath_for(rel_image_path: Path, variant_tag: str) -> str:
    suffix = rel_image_path.suffix or ".png"
    return str(rel_image_path.with_name(f"{rel_image_path.stem}_{variant_tag}{suffix}"))


records = []
n_bad_caption = 0
n_no_prompt = 0
with jsonl_path.open("r", encoding="utf-8") as f:
    for line_idx, line in enumerate(f):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        try:
            cap = json.loads(item.get("caption", ""))
        except (json.JSONDecodeError, TypeError):
            n_bad_caption += 1
            continue

        prompts = {}
        for field, tag in PROMPT_VARIANTS:
            value = cap.get(field)
            if isinstance(value, str) and value.strip():
                prompts[tag] = (field, value.strip())
        if not prompts:
            n_no_prompt += 1
            continue

        image_path = item.get("image_path") or ""
        records.append(
            {
                "line_idx": line_idx,
                "file_name": image_path,
                "rel_image": relative_image_path(image_path, line_idx),
                "prompts": prompts,
            }
        )

print(f"Rows parsed OK: {len(records)}  (bad caption: {n_bad_caption}, no usable prompt: {n_no_prompt})")

if max_prompts > 0:
    records = records[:max_prompts]

if num_shards > 1:
    total = len(records)
    records = records[shard_idx::num_shards]
    print(f"Shard {shard_idx}/{num_shards}: {len(records)}/{total} rows")

samples = []
for row_idx, record in enumerate(records):
    for variant_tag, (field_name, prompt_text) in record["prompts"].items():
        samples.append(
            {
                "index": len(samples),
                "file_name": record["file_name"],
                "output_relpath": output_relpath_for(record["rel_image"], variant_tag),
                "text": prompt_text,
                "subcategory": variant_tag,
                "group": "benchmark_zeroshot_basetide",
                "sample_id": f"zeroshot_{row_idx:05d}_{variant_tag}",
                "source_dataset": "benchmark_zeroshot",
                "compare_axis": "prompt_variant",
                "prompt_field": field_name,
                "source_line": record["line_idx"] + 1,
            }
        )

plan = {
    "total": len(samples),
    "row_count": len(records),
    "prompt_variants": [tag for _, tag in PROMPT_VARIANTS],
    "source_jsonl": str(jsonl_path),
    "data_root": str(data_root),
    "samples": samples,
}

plan_path.parent.mkdir(parents=True, exist_ok=True)
plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print(f"\nWrote sampling plan: {plan_path}")
print(f"Rows: {len(records)}  Samples: {len(samples)}")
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
