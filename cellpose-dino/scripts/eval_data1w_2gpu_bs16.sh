#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/instrument/micro_img/users/siyuan/conda_env/test/bin/python}"
CONFIG="${CONFIG:-$ROOT/experiments/vitl_1024_finetune/30000/eval.data1w.2gpu_bs16.yaml}"
CHECKPOINT="${CHECKPOINT:-$ROOT/experiments/vitl_1024_finetune/30000}"
OUTPUT="${OUTPUT:-$ROOT/experiments/vitl_1024_finetune/30000/eval_data1w_tta_2gpu_bs16}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
MIN_GPU_MEMORY_MIB="${MIN_GPU_MEMORY_MIB:-70000}"
ALLOW_EXISTING_OUTPUT="${ALLOW_EXISTING_OUTPUT:-0}"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$ROOT"

[[ -x "$PYTHON" ]] || { echo "[error] Python not found: $PYTHON" >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "[error] Config not found: $CONFIG" >&2; exit 2; }
[[ -f "$CHECKPOINT/model.safetensors" ]] || { echo "[error] Checkpoint weight not found: $CHECKPOINT/model.safetensors" >&2; exit 2; }
[[ -d /instrument/micro_img/users/siyuan/lmdb/data1w/benchmark.lmdb ]] || { echo "[error] benchmark.lmdb not found" >&2; exit 2; }

IFS="," read -r -a visible_gpus <<< "$CUDA_VISIBLE_DEVICES"
if [[ "${#visible_gpus[@]}" -ne 2 ]]; then
  echo "[error] exactly 2 GPUs are required; CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi

mapfile -t gpu_memory < <(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
for gpu in "${visible_gpus[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "[error] GPU id must be numeric: $gpu" >&2; exit 2; }
  [[ "$gpu" -lt "${#gpu_memory[@]}" ]] || { echo "[error] GPU $gpu is unavailable" >&2; exit 2; }
  memory="${gpu_memory[$gpu]// /}"
  if (( memory < MIN_GPU_MEMORY_MIB )); then
    echo "[error] GPU $gpu has ${memory} MiB, expected at least ${MIN_GPU_MEMORY_MIB} MiB" >&2
    exit 2
  fi
done

per_gpu_batch="$($PYTHON -c "import yaml; print(yaml.safe_load(open(r\"$CONFIG\"))[\"inference\"][\"tile_batch_size\"])" )"
if [[ "$per_gpu_batch" != "8" ]]; then
  echo "[error] expected per-GPU tile_batch_size=8, got $per_gpu_batch" >&2
  exit 2
fi

if [[ -e "$OUTPUT" && "$ALLOW_EXISTING_OUTPUT" != "1" ]]; then
  echo "[error] output already exists: $OUTPUT" >&2
  echo "        choose OUTPUT=/new/path or set ALLOW_EXISTING_OUTPUT=1" >&2
  exit 2
fi
mkdir -p "$OUTPUT"

echo "[config] GPUs=$CUDA_VISIBLE_DEVICES per_gpu_tile_batch=$per_gpu_batch configured_total_tile_batch=$((per_gpu_batch * 2))"
echo "[config] config=$CONFIG"
echo "[config] checkpoint=$CHECKPOINT"
echo "[config] output=$OUTPUT"

cd "$ROOT"
exec "$PYTHON" -m torch.distributed.run \
  --standalone \
  --nproc_per_node=2 \
  scripts/eval_lmdb.py \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output "$OUTPUT" \
  --device cuda \
  --log-period 10
