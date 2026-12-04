#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${PROJECT_ROOT}/../.." && pwd)}"
LLAMAFACTORY_ROOT="${LLAMAFACTORY_ROOT:-${WORKSPACE_ROOT}/LlamaFactory}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
CONFIG_TEMPLATE="${PROJECT_ROOT}/code/SFT/configs/qwen2_5_vl_3b.yaml"
RUNTIME_CONFIG="$(mktemp --suffix=.videoperceiver.yaml)"
trap 'rm -f "${RUNTIME_CONFIG}"' EXIT
sed "s|/path/to/your/workspace|${WORKSPACE_ROOT}|g" "${CONFIG_TEMPLATE}" > "${RUNTIME_CONFIG}"

export PYTHONPATH="${LLAMAFACTORY_ROOT}/src:${PROJECT_ROOT}/code:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

torchrun --nproc_per_node="${NPROC_PER_NODE}" \
  "${PROJECT_ROOT}/code/SFT/train_sft.py" \
  --config "${RUNTIME_CONFIG}" \
  "$@"
