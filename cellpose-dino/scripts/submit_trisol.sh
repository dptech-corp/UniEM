#!/usr/bin/env bash
set -euo pipefail

# Submit a configurable single-node DDP Cellpose-DINO job to Trisol.

usage() {
  cat <<'EOF'
Usage:
  Set required resource variables and optional experiment variables:

    JOB_NAME=cellpose-dino-vitb-512 \
    TEAM=<team> CLUSTER=<cluster> GPU_MODEL=A100 \
    IMAGE_REF=<catalog-full-path> BASE_MODEL=<dino-model>:<version-code> \
    DATASETS=<lmdb-a>:<code>,<lmdb-b>:<code> \
    GPU_COUNT=8 TOTAL_BATCH_SIZE=128 IMAGE_SIZE=512 PATCH_SIZE=8 BACKBONE=vitb \
    bash scripts/submit_trisol.sh

Required:
  JOB_NAME TEAM CLUSTER IMAGE_REF BASE_MODEL
  DATASETS is a comma-separated list of NAME:VERSION_CODE references.
  TEAM may also be supplied as TRISOL_TEAM.

Experiment defaults:
  GPU_COUNT=8 TOTAL_BATCH_SIZE=128 IMAGE_SIZE=512 PATCH_SIZE=8
  BACKBONE=vitb RDROP=0.4 AMP_ENABLED=true AMP_DTYPE=bfloat16
  MAX_ITER=180000 CHECKPOINT_PERIOD=30000 BASE_LR=1e-4 NUM_WORKERS=4

Resource defaults:
  CPU=32 MEMORY=256Gi SHM=64Gi
  GPU_MODEL is optional only when the cluster has one unambiguous GPU type.

Optional:
  OUTPUT_MODEL=<name>
  RESUME_TRAINING_JOB=<job-id> RESUME_CHECKPOINT=<checkpoint-id>
  DRY_RUN=1
  DATASET=<single-dataset>:<code>  Backward-compatible single-dataset alias.
  DATASET_PATH=/trisol/input/datasets/ds-0
  DATASET_PATHS_JSON='["/custom/lmdb-a","/custom/lmdb-b"]'
  MODEL_PATH=/trisol/input/model

Extra arguments are appended to train.py as KEY VALUE override pairs:
  bash scripts/submit_trisol.sh loss.flow_loss_weight 0.7
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

TEAM="${TEAM:-${TRISOL_TEAM:-}}"
JOB_NAME="${JOB_NAME:-}"
CLUSTER="${CLUSTER:-}"
GPU_MODEL="${GPU_MODEL:-}"
IMAGE_REF="${IMAGE_REF:-}"
BASE_MODEL="${BASE_MODEL:-}"
DATASET="${DATASET:-}"
DATASETS="${DATASETS:-}"
OUTPUT_MODEL="${OUTPUT_MODEL:-}"
GPU_COUNT="${GPU_COUNT:-8}"
TOTAL_BATCH_SIZE="${TOTAL_BATCH_SIZE:-128}"
IMAGE_SIZE="${IMAGE_SIZE:-512}"
PATCH_SIZE="${PATCH_SIZE:-8}"
BACKBONE="${BACKBONE:-vitb}"
RDROP="${RDROP:-0.4}"
AMP_ENABLED="${AMP_ENABLED:-true}"
AMP_DTYPE="${AMP_DTYPE:-bfloat16}"
MAX_ITER="${MAX_ITER:-180000}"
CHECKPOINT_PERIOD="${CHECKPOINT_PERIOD:-30000}"
BASE_LR="${BASE_LR:-1e-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
CPU="${CPU:-32}"
MEMORY="${MEMORY:-256Gi}"
SHM="${SHM:-64Gi}"
DRY_RUN="${DRY_RUN:-0}"
DATASET_PATH="${DATASET_PATH:-/trisol/input/datasets/ds-0}"
DATASET_PATHS_JSON="${DATASET_PATHS_JSON:-}"
MODEL_PATH="${MODEL_PATH:-/trisol/input/model}"
OUTPUT_DIR="${OUTPUT_DIR:-/trisol/output}"
CONFIG_PATH="${CONFIG_PATH:-/workspace/cellpose-dino/configs/train_trisol.yaml}"
PYTHON_PATH="${PYTHON_PATH:-/opt/conda/envs/test/bin/python}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-/workspace/cellpose-dino/scripts/train.py}"
RESUME_TRAINING_JOB="${RESUME_TRAINING_JOB:-}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

require_value() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "[error] required variable is empty: ${name}" >&2
    exit 2
  fi
}

for name in JOB_NAME TEAM CLUSTER IMAGE_REF BASE_MODEL; do
  require_value "$name"
done
if [[ -n "$DATASET" && -n "$DATASETS" ]]; then
  echo "[error] set DATASETS or DATASET, not both" >&2
  exit 2
fi
if [[ -z "$DATASET" && -z "$DATASETS" ]]; then
  echo "[error] required variable is empty: DATASETS (or legacy DATASET)" >&2
  exit 2
fi

dataset_csv="${DATASETS:-$DATASET}"
IFS=',' read -r -a raw_dataset_refs <<< "$dataset_csv"
dataset_refs=()
for ref in "${raw_dataset_refs[@]}"; do
  ref="${ref#"${ref%%[![:space:]]*}"}"
  ref="${ref%"${ref##*[![:space:]]}"}"
  if [[ -z "$ref" ]]; then
    echo "[error] DATASETS contains an empty reference: $dataset_csv" >&2
    exit 2
  fi
  dataset_refs+=("$ref")
done

if [[ -z "$DATASET_PATHS_JSON" ]]; then
  dataset_paths=()
  if (( ${#dataset_refs[@]} == 1 )); then
    dataset_paths+=("$DATASET_PATH")
  else
    for ((index = 0; index < ${#dataset_refs[@]}; index++)); do
      dataset_paths+=("/trisol/input/datasets/ds-$index")
    done
  fi
  DATASET_PATHS_JSON="["
  for index in "${!dataset_paths[@]}"; do
    if (( index > 0 )); then
      DATASET_PATHS_JSON+=","
    fi
    DATASET_PATHS_JSON+="\"${dataset_paths[$index]}\""
  done
  DATASET_PATHS_JSON+="]"
fi

if [[ ! "$JOB_NAME" =~ ^[a-z0-9]([-a-z0-9]*[a-z0-9])?$ ]]; then
  echo "[error] JOB_NAME must be a lowercase DNS-1123 label: $JOB_NAME" >&2
  exit 2
fi
for pair in "GPU_COUNT:$GPU_COUNT" "TOTAL_BATCH_SIZE:$TOTAL_BATCH_SIZE" \
            "IMAGE_SIZE:$IMAGE_SIZE" "MAX_ITER:$MAX_ITER" \
            "CHECKPOINT_PERIOD:$CHECKPOINT_PERIOD" "NUM_WORKERS:$NUM_WORKERS"; do
  name="${pair%%:*}"
  value="${pair#*:}"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "[error] $name must be a positive integer, got: $value" >&2
    exit 2
  fi
done
if (( TOTAL_BATCH_SIZE % GPU_COUNT != 0 )); then
  echo "[error] TOTAL_BATCH_SIZE=$TOTAL_BATCH_SIZE must be divisible by GPU_COUNT=$GPU_COUNT" >&2
  exit 2
fi
if [[ "$PATCH_SIZE" != "8" && "$PATCH_SIZE" != "16" ]]; then
  echo "[error] PATCH_SIZE must be 8 or 16, got: $PATCH_SIZE" >&2
  exit 2
fi
if (( IMAGE_SIZE % PATCH_SIZE != 0 )); then
  echo "[error] IMAGE_SIZE=$IMAGE_SIZE must be divisible by PATCH_SIZE=$PATCH_SIZE" >&2
  exit 2
fi
case "$BACKBONE" in
  vits|vitb|vitl|vith) ;;
  *) echo "[error] BACKBONE must be vits, vitb, vitl, or vith" >&2; exit 2 ;;
esac
if [[ -n "$RESUME_TRAINING_JOB" || -n "$RESUME_CHECKPOINT" ]]; then
  require_value RESUME_TRAINING_JOB
  require_value RESUME_CHECKPOINT
fi
if (( $# % 2 != 0 )); then
  echo "[error] extra training overrides must be KEY VALUE pairs" >&2
  exit 2
fi
if [[ "$PATCH_SIZE" == "8" && "$IMAGE_SIZE" -gt 512 ]]; then
  echo "[warning] IMAGE_SIZE=$IMAGE_SIZE with PATCH_SIZE=8 creates many global-attention tokens." >&2
fi

PER_GPU_BATCH=$((TOTAL_BATCH_SIZE / GPU_COUNT))
echo "[config] job=$JOB_NAME backbone=$BACKBONE image=$IMAGE_SIZE patch=$PATCH_SIZE"
echo "[config] GPUs=$GPU_COUNT total_batch=$TOTAL_BATCH_SIZE per_gpu_batch=$PER_GPU_BATCH"
echo "[config] base_model=$BASE_MODEL datasets=${dataset_refs[*]}"
echo "[config] lmdb_paths=$DATASET_PATHS_JSON"
echo "[note] BASE_MODEL must contain the DINOv3 checkpoint matching BACKBONE=$BACKBONE"

submit_args=(
  train submit "$JOB_NAME"
  --team "$TEAM"
  --framework custom
  --mode full
  --cluster "$CLUSTER"
  --gpu-count "$GPU_COUNT"
  --cpu "$CPU"
  --memory "$MEMORY"
  --shm "$SHM"
  --image-ref "$IMAGE_REF"
  --base-model "$BASE_MODEL"
  --env PYTHONPATH=/workspace/cellpose-dino
  --command "$PYTHON_PATH"
  --args -m
  --args torch.distributed.run
  --args --standalone
  --args "--nproc_per_node=$GPU_COUNT"
  --args "$TRAIN_SCRIPT"
  --args --config
  --args "$CONFIG_PATH"
)

for ref in "${dataset_refs[@]}"; do
  submit_args+=(--dataset "$ref")
done

if [[ -n "$GPU_MODEL" ]]; then
  submit_args+=(--gpu-model "$GPU_MODEL")
fi
if [[ -n "$OUTPUT_MODEL" ]]; then
  submit_args+=(--output-model "$OUTPUT_MODEL")
fi
if [[ -n "$RESUME_TRAINING_JOB" ]]; then
  submit_args+=(
    --resume-training-job "$RESUME_TRAINING_JOB"
    --resume-checkpoint "$RESUME_CHECKPOINT"
    --args --resume
    --args /trisol/input/resume/checkpoint
  )
fi

train_overrides=(
  output_dir "$OUTPUT_DIR"
  dataset.train_lmdb_paths "$DATASET_PATHS_JSON"
  model.pretrained_path "$MODEL_PATH"
  preprocess.image_size "$IMAGE_SIZE"
  model.image_size "$IMAGE_SIZE"
  model.patch_size "$PATCH_SIZE"
  model.variant "$BACKBONE"
  model.rdrop "$RDROP"
  solver.max_iter "$MAX_ITER"
  solver.base_lr "$BASE_LR"
  solver.amp_enabled "$AMP_ENABLED"
  solver.amp_dtype "$AMP_DTYPE"
  train.batch_size_total "$TOTAL_BATCH_SIZE"
  train.num_workers "$NUM_WORKERS"
  train.checkpoint_period "$CHECKPOINT_PERIOD"
  inference.tile_size "$IMAGE_SIZE"
  "$@"
)
for value in "${train_overrides[@]}"; do
  submit_args+=(--args "$value")
done

if [[ "$DRY_RUN" == "1" ]]; then
  printf '[dry-run] '
  printf '%q ' trisol "${submit_args[@]}"
  printf '\n'
  exit 0
fi

command -v trisol >/dev/null || { echo "[error] trisol CLI not found" >&2; exit 127; }
exec trisol "${submit_args[@]}"
