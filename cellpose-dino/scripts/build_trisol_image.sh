#!/usr/bin/env bash
# Pack the local test conda env with conda-pack, then build a Docker image.
#
# Usage:
#   bash scripts/build_trisol_image.sh [tag]
#
# Environment variables:
#   CONDA_ENV_PREFIX  default: /instrument/micro_img/users/siyuan/conda_env/test
#
# Example:
#   bash scripts/build_trisol_image.sh v1
#   docker tag cellpose-dino:v1 <registry>/cellpose-dino:v1
#   docker push <registry>/cellpose-dino:v1
#   trisol image ingest <registry>/cellpose-dino:v1 --team hal9k-metis

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:-test}"
IMAGE="cellpose-dino:${TAG}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/instrument/micro_img/users/siyuan/conda_env/test}"
PACK_OUTPUT="${ROOT}/build/test_env.tar.gz"

if [[ ! -x "${CONDA_ENV_PREFIX}/bin/python" ]]; then
  echo "[error] conda env not found: ${CONDA_ENV_PREFIX}" >&2
  exit 1
fi

mkdir -p "${ROOT}/build"

echo "[info] source env: ${CONDA_ENV_PREFIX}"
"${CONDA_ENV_PREFIX}/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

if [[ ! -x "${CONDA_ENV_PREFIX}/bin/conda-pack" ]]; then
  echo "[info] installing conda-pack into ${CONDA_ENV_PREFIX}"
  "${CONDA_ENV_PREFIX}/bin/pip" install -q conda-pack
fi

echo "[pack] conda-pack -> ${PACK_OUTPUT}"
echo "       (this may take several minutes; env is large)"
rm -f "${PACK_OUTPUT}"
# test env has editable EM3M ops (m2f_cuda, MultiScaleDeformableAttention);
# cellpose-dino does not import them — safe to skip.
"${CONDA_ENV_PREFIX}/bin/conda-pack" \
  -p "${CONDA_ENV_PREFIX}" \
  -o "${PACK_OUTPUT}" \
  --ignore-missing-files \
  --ignore-editable-packages

PACK_SIZE="$(du -h "${PACK_OUTPUT}" | awk '{print $1}')"
echo "[pack] done (${PACK_SIZE})"

cd "${ROOT}"
echo "[build] ${IMAGE}"
docker build -t "${IMAGE}" .

echo
echo "[smoke] import check"
docker run --rm "${IMAGE}" python -c "
import torch
import cellpose_dino
print('python ok')
print('torch', torch.__version__, 'cuda', torch.version.cuda)
print('cellpose_dino', cellpose_dino.__file__)
"

echo
echo "[done] built ${IMAGE}"
echo "Next:"
echo "  1. docker tag ${IMAGE} <registry>/cellpose-dino:${TAG}"
echo "  2. docker push <registry>/cellpose-dino:${TAG}"
echo "  3. trisol image ingest <registry>/cellpose-dino:${TAG} --team hal9k-metis"
