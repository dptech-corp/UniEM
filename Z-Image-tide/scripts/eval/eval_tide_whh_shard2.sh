#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SHARD_ID=2 NUM_SHARDS=4 RUN_METRICS=1 exec bash "${SCRIPT_DIR}/eval_tide_whh.sh"
