#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/runtime.sh"

MODEL_NAME="${MODEL_NAME:-${WEIGHTS_DIR}/sdxl-base}"
VAE_PATH="${VAE_PATH:-${WEIGHTS_DIR}/sdxl-vae}"
CONTROLNET_PATH="${CONTROLNET_PATH:-${WEIGHTS_DIR}/sdxl-controlnet-sem}"
CONTROLNET_NAME="${CONTROLNET_NAME:-controlnet}"
LORA_DIR="${LORA_DIR:-${WEIGHTS_DIR}/sdxl-controlnet-sem/lora_image}"
INPUT_DIR="${INPUT_DIR:-${CONTROLNET_ROOT}/outputs/flowmap}"
OUTPUT_DIR="${OUTPUT_DIR:-${CONTROLNET_ROOT}/outputs/controlnet}"
META_DIR="${META_DIR:?Set META_DIR to the target metadata JSONL.}"
DATA_DIR="${DATA_DIR:-}"
NUMS="${NUMS:-4}"
NUM_GPUS="${NUM_GPUS:-1}"

require_directory INPUT_DIR "$INPUT_DIR"
require_file META_DIR "$META_DIR"
launch_model "$CONTROLNET_ROOT/test_controlnet_with_genmask_260113.py" \
  --pretrained_model_name_or_path "$MODEL_NAME" \
  --pretrained_vae_model_name_or_path "$VAE_PATH" \
  --controlnet_path "$CONTROLNET_PATH" --controlnet_name "$CONTROLNET_NAME" \
  --input_path "$INPUT_DIR" --output_path "$OUTPUT_DIR" \
  --train_data_dir "$DATA_DIR" --metadata_root "$META_DIR" \
  --lora_model_id "$LORA_DIR" --nums "$NUMS" "$@"
