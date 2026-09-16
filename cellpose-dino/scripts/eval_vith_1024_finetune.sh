#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON="${PYTHON:-/instrument/micro_img/users/siyuan/conda_env/torch22_a100/bin/python}"
CONFIG="${CONFIG:-$ROOT/experiments/vith_1024_finetune/config.yaml}"
CHECKPOINT="${CHECKPOINT:-$ROOT/experiments/vith_1024_finetune}"
OUTPUT="${OUTPUT:-$ROOT/experiments/vith_1024_finetune/eval_output}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
LOG_PERIOD="${LOG_PERIOD:-10}"
ALLOW_EXISTING_OUTPUT="${ALLOW_EXISTING_OUTPUT:-0}"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

[[ -x "$PYTHON" ]] || { echo "[error] Python 不存在或不可执行: $PYTHON" >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "[error] config 不存在: $CONFIG" >&2; exit 2; }

if [[ -d "$CHECKPOINT" ]]; then
  [[ -f "$CHECKPOINT/model.safetensors" ]] || {
    echo "[error] checkpoint 中未找到 model.safetensors: $CHECKPOINT" >&2
    exit 2
  }
elif [[ ! -f "$CHECKPOINT" ]]; then
  echo "[error] checkpoint 不存在: $CHECKPOINT" >&2
  exit 2
fi

LMDB_PATH="$($PYTHON -c '
import sys
import yaml

with open(sys.argv[1], "r", encoding="utf-8") as stream:
    config = yaml.safe_load(stream)
print(config.get("dataset", {}).get("eval_lmdb_path", ""))
' "$CONFIG")"
[[ -n "$LMDB_PATH" ]] || {
  echo "[error] config 中未设置 dataset.eval_lmdb_path" >&2
  exit 2
}
[[ -d "$LMDB_PATH" ]] || { echo "[error] eval LMDB 不存在: $LMDB_PATH" >&2; exit 2; }

[[ "$MAX_SAMPLES" =~ ^[0-9]+$ ]] || {
  echo "[error] MAX_SAMPLES 必须是非负整数，当前值: $MAX_SAMPLES" >&2
  exit 2
}
[[ "$LOG_PERIOD" =~ ^[1-9][0-9]*$ ]] || {
  echo "[error] LOG_PERIOD 必须是正整数，当前值: $LOG_PERIOD" >&2
  exit 2
}

IFS=',' read -r -a visible_gpus <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS="${#visible_gpus[@]}"
if (( NUM_GPUS < 1 )); then
  echo "[error] CUDA_VISIBLE_DEVICES 至少需要指定一张 GPU" >&2
  exit 2
fi

if [[ -e "$OUTPUT" && "$ALLOW_EXISTING_OUTPUT" != "1" ]]; then
  echo "[error] 输出目录已存在: $OUTPUT" >&2
  echo "        请设置 OUTPUT=/new/path，或设置 ALLOW_EXISTING_OUTPUT=1" >&2
  exit 2
fi
mkdir -p "$OUTPUT"

eval_args=(
  scripts/eval_lmdb.py
  --config "$CONFIG"
  --checkpoint "$CHECKPOINT"
  --output "$OUTPUT"
  --device cuda
  --log-period "$LOG_PERIOD"
)
if (( MAX_SAMPLES > 0 )); then
  eval_args+=(--max-samples "$MAX_SAMPLES")
fi

echo "[config] config=$CONFIG"
echo "[config] checkpoint=$CHECKPOINT"
echo "[config] eval_lmdb=$LMDB_PATH"
echo "[config] output=$OUTPUT"
echo "[config] GPUs=$CUDA_VISIBLE_DEVICES num_gpus=$NUM_GPUS max_samples=$MAX_SAMPLES"

cd "$ROOT"
if (( NUM_GPUS == 1 )); then
  exec "$PYTHON" "${eval_args[@]}" "$@"
fi

exec "$PYTHON" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="$NUM_GPUS" \
  "${eval_args[@]}" \
  "$@"
