#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"

MODEL_NAME="${MODEL_NAME:-${WEIGHTS_DIR}/sdxl-base}"
VAE_PATH="${VAE_PATH:-${WEIGHTS_DIR}/sdxl-vae}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the training image directory.}"
LORA_DIR="${LORA_DIR:-${WEIGHTS_DIR}/sdxl-controlnet-sem/lora_image}"
META_DIR="${META_DIR:?Set META_DIR to the training metadata JSONL.}"
OUTPUT_DIR="${OUTPUT_DIR:-${CONTROLNET_ROOT}/outputs/xl-260314_detailed_v3_round2}"
NUM_GPUS="${NUM_GPUS:-4}"
require_directory DATA_DIR "$DATA_DIR"
require_file META_DIR "$META_DIR"

launch_model "$CONTROLNET_ROOT/train_controlnet_sdxl_scenarios_lora_1230.py" \
  --pretrained_model_name_or_path "$MODEL_NAME" \
  --pretrained_vae_model_name_or_path "$VAE_PATH" \
  --output_dir "$OUTPUT_DIR" --train_data_dir "$DATA_DIR" \
  --mixed_precision fp16 --enable_xformers_memory_efficient_attention \
  --gradient_checkpointing --use_8bit_adam --resolution 512 \
  --learning_rate 1e-5 --max_train_steps 20000 --checkpointing_steps 10000 \
  --validation_steps 1000000 --train_batch_size 1 --max_grad_norm 1 \
  --lr_warmup_steps 200 --gradient_accumulation_steps 2 \
  --metadata_root "$META_DIR" --with_lora "$LORA_DIR" "$@"

# Optional post-training sampling uses the final checkpoint just written above.
if [[ "${RUN_POST_TRAIN_SAMPLE:-1}" == "1" ]]; then
  "$PYTHON_BIN" "$CONTROLNET_ROOT/test_controlnet_sdxl_scenarios_lora_1230.py" \
    --pretrained_model_name_or_path "$MODEL_NAME" \
    --pretrained_vae_model_name_or_path "$VAE_PATH" \
    --controlnet_path "$(dirname "$OUTPUT_DIR")" \
    --controlnet_name "$(basename "$OUTPUT_DIR")" --checkpoints latest \
    --train_data_dir "$DATA_DIR" --metadata_root "$META_DIR" \
    --nums "${SAMPLE_NUMS:-100}" --lora_model_id "$LORA_DIR" \
    --output_path "$OUTPUT_DIR/samples"
fi
