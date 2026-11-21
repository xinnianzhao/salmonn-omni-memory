#!/usr/bin/env bash
# Source once from a launcher. Keep machine-specific activation out of the repo.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
if [[ -n "${GPU_MODULE:-}" ]]; then
  module load "${GPU_MODULE}"
  module load "${CUDA_MODULE:-CUDA/12.8.0}"
fi
if [[ -n "${SALMONN_ENV_SCRIPT:-}" ]]; then
  source "${SALMONN_ENV_SCRIPT}"
fi
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
if [[ -z "${SALMONN_PATHS_FILE:-}" && -f configs/local.yaml ]]; then
  export SALMONN_PATHS_FILE="${PROJECT_ROOT}/configs/local.yaml"
fi
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p logs
