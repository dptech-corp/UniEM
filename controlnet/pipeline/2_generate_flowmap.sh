#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/runtime.sh"

MODEL_NAME="${MODEL_NAME:-${WEIGHTS_DIR}/sdxl-base}"
VAE_PATH="${VAE_PATH:-${WEIGHTS_DIR}/sdxl-vae}"
LORA_DIR="${LORA_DIR:-${WEIGHTS_DIR}/sdxl-controlnet-sem/lora_flowmap}"
META_DIR="${META_DIR:?Set META_DIR to the target metadata JSONL.}"
TRAIN_META_DIR="${TRAIN_META_DIR:-${META_DIR}}"
DATA_DIR="${DATA_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${CONTROLNET_ROOT}/outputs/flowmap}"
NUMS="${NUMS:-4}"
NUM_GPUS="${NUM_GPUS:-1}"
PROMPT_FORMAT="${PROMPT_FORMAT:-text}"

require_file META_DIR "$META_DIR"
require_file TRAIN_META_DIR "$TRAIN_META_DIR"
launch_model "$CONTROLNET_ROOT/pipeline/test_flow_map_yiming.py" \
  --pretrained_model_name_or_path "$MODEL_NAME" \
  --pretrained_vae_model_name_or_path "$VAE_PATH" \
  --output_path "$OUTPUT_DIR" \
  --subset_metadata_root "$META_DIR" \
  --train_metadata_root "$TRAIN_META_DIR" \
  --train_data_dir "$DATA_DIR" \
  --prompt_format "$PROMPT_FORMAT" \
  --lora_model_id "$LORA_DIR" --nums "$NUMS" "$@"
