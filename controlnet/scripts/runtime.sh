#!/usr/bin/env bash
# Shared launch helpers; relative user paths are resolved from the caller's cwd.
CONTROLNET_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS_DIR="${WEIGHTS_DIR:-${CONTROLNET_ROOT}/weights}"
PYTHON_BIN="${PYTHON_BIN:-python}"

require_file() {
  if [[ ! -f "$2" ]]; then
    printf 'ERROR: %s file not found: %s\n' "$1" "$2" >&2
    exit 1
  fi
}

require_directory() {
  if [[ ! -d "$2" ]]; then
    printf 'ERROR: %s directory not found: %s\n' "$1" "$2" >&2
    exit 1
  fi
}

validate_gpu_count() {
  if [[ ! "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NUM_GPUS must be a positive integer." >&2
    exit 1
  fi
}

launch_model() {
  validate_gpu_count
  local distributed=()
  if (( NUM_GPUS > 1 )); then distributed=(--multi_gpu); fi
  "$PYTHON_BIN" -m accelerate.commands.launch \
    --num_processes "$NUM_GPUS" --num_machines 1 \
    --mixed_precision fp16 --dynamo_backend no "${distributed[@]}" "$@"
}
