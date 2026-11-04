#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/runtime.sh"

INPUT_DIR="${INPUT_DIR:-${CONTROLNET_ROOT}/outputs/flowmap}"
OUTPUT_DIR="${OUTPUT_DIR:-${CONTROLNET_ROOT}/outputs/json}"
CELLPOSE_CHECKPOINT="${CELLPOSE_CHECKPOINT:-${WEIGHTS_DIR}/cellpose-dino-vitl1024-sem}"
CELLPOSE_CONFIG="${CELLPOSE_CONFIG:-${CELLPOSE_CHECKPOINT}/config.yaml}"
NUM_GPUS="${NUM_GPUS:-1}"
validate_gpu_count
require_directory INPUT_DIR "$INPUT_DIR"
require_file CELLPOSE_CONFIG "$CELLPOSE_CONFIG"
if [[ ! -e "$CELLPOSE_CHECKPOINT" ]]; then
  echo "ERROR: CELLPOSE_CHECKPOINT not found: $CELLPOSE_CHECKPOINT" >&2
  exit 1
fi

# Keep GPU IDs/UUIDs selected by the caller instead of replacing them with 0..N.
if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
  IFS=',' read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
  if (( ${#gpu_ids[@]} < NUM_GPUS )) || [[ "$CUDA_VISIBLE_DEVICES" == "-1" ]]; then
    echo "ERROR: NUM_GPUS exceeds CUDA_VISIBLE_DEVICES." >&2
    exit 1
  fi
else
  gpu_ids=()
  for ((i=0; i<NUM_GPUS; i++)); do gpu_ids+=("$i"); done
fi

pids=()
for ((i=0; i<NUM_GPUS; i++)); do
  CUDA_VISIBLE_DEVICES="${gpu_ids[$i]}" "$PYTHON_BIN" "$CONTROLNET_ROOT/pipeline/infer_cellpose_dino.py" \
    --datadir "$INPUT_DIR" --config "$CELLPOSE_CONFIG" \
    --checkpoint "$CELLPOSE_CHECKPOINT" \
    --output_json_dir "$OUTPUT_DIR/all_json" --output_vis_dir "$OUTPUT_DIR/vis" \
    --shard-id "$i" --num-shards "$NUM_GPUS" "$@" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if wait "$pid"; then :; else status=1; fi
done
exit "$status"
