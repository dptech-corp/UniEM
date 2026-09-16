#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
CONFIG="${1:-$ROOT/configs/train_dinov3_cellpose_1024.yaml}"
NUM_GPUS="${NUM_GPUS:-$(python - <<'PY'
import torch
print(max(1, torch.cuda.device_count()))
PY
)}"

cd "$ROOT"
export PYTHONPATH="$ROOT"

# Optional: tee full launcher stdout/stderr into output_dir/launcher.log
# Usage: OUTPUT_DIR=./experiments/my_exp NUM_GPUS=8 bash scripts/train_ddp.sh ...
if [[ -n "${OUTPUT_DIR:-}" ]]; then
  mkdir -p "$OUTPUT_DIR"
  LAUNCHER_LOG="$OUTPUT_DIR/launcher.log"
  echo "[INFO] Full launcher log: $LAUNCHER_LOG"
  exec > >(tee -a "$LAUNCHER_LOG") 2>&1
fi

if [[ "$NUM_GPUS" -le 1 ]]; then
  exec "$PYTHON" scripts/train.py --config "$CONFIG" "${@:2}"
fi

exec "$PYTHON" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="$NUM_GPUS" \
  scripts/train.py \
  --config "$CONFIG" \
  "${@:2}"
