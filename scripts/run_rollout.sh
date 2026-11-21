#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
if [[ -n "${SALMONN_FLASH_ATTN_ROOT:-}" ]]; then
  python scripts/check_salmonn_h100_env.py --require-h100 --flash-attn-root "${SALMONN_FLASH_ATTN_ROOT}"
fi
CONDITIONS=(eta eta0)
CONDITION="${CONDITION:-${CONDITIONS[${SLURM_ARRAY_TASK_ID:-0}]}}"
ARGS=(--variant "${VARIANT:-full}" --dataset "${DATASET:-gigaspeech}" --condition "${CONDITION}")
[[ -z "${CHECKPOINT:-}" ]] || ARGS+=(--checkpoint "${CHECKPOINT}")
[[ -z "${OUTPUT_ROOT:-}" ]] || ARGS+=(--output-root "${OUTPUT_ROOT}")
exec python scripts/evaluate.py rollout "${ARGS[@]}"
