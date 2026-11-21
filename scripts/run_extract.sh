#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
SPLIT="${SPLIT:-train}"
case "${SPLIT}" in train|eval) ;; *) exit 2 ;; esac
PART="${SLURM_ARRAY_TASK_ID:-0}"
PARTS="${PARTS:-2}"
DATA_ROOT="${DATA_ROOT:-data/gigaspeech_long}"
python scripts/extract_timeline.py --config configs/fixed.yaml \
  --plan "${DATA_ROOT}/${SPLIT}.memory_plan.jsonl" \
  --query-json "${DATA_ROOT}/${SPLIT}.query.repaired.json" \
  --output-manifest "${DATA_ROOT}/fragments/${SPLIT}/part_${PART}.jsonl" \
  --output-timeline-dir "${TIMELINE_ROOT:-${DATA_ROOT}/timeline}/${SPLIT}" \
  --storage-format safetensors --samples-per-shard 4 \
  --part-index "${PART}" --part-count "${PARTS}"
