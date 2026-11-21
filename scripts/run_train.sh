#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
VARIANT="${VARIANT:-full}"
case "${VARIANT}" in full|fixed|replay|smoke) ;; *) echo 'Unknown VARIANT' >&2; exit 2 ;; esac
CONFIG="${CONFIG:-configs/${VARIANT}.yaml}"
python scripts/validate_config.py "${CONFIG}"
python - "${CONFIG}" <<'PY'
import sys
from pathlib import Path
from salmonn_omni_ttt.config import load_experiment_config
c = load_experiment_config(sys.argv[1])
out = Path(c.training.output_dir)
if not c.training.resume_from_checkpoint and (list(out.glob('checkpoint-*')) or (out/'memory_state.pt').exists()):
    raise SystemExit(f'Refusing to overwrite existing training state: {out}')
for filename in (c.data.dataset_dir, c.data.timeline_manifest):
    if not Path(filename).is_file():
        raise SystemExit(f'Missing training input: {filename}')
PY
export TRITON_CACHE_DIR="${PROJECT_ROOT}/.cache/triton/train/${SLURM_JOB_ID:-terminal}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC:-8}" scripts/train.py --config "${CONFIG}"
