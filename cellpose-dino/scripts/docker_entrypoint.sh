#!/usr/bin/env bash
set -euo pipefail

ENV_DIR=/opt/conda/envs/test
ENV_TARBALL=/opt/conda/test_env.tar.gz

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  echo "[entrypoint] unpacking conda env to ${ENV_DIR}"
  mkdir -p "${ENV_DIR}"
  tar -xzf "${ENV_TARBALL}" -C "${ENV_DIR}"
  "${ENV_DIR}/bin/conda-unpack"
fi

exec "$@"
