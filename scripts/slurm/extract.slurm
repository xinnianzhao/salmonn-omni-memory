#!/usr/bin/env bash
# Same timeline is shared by full, fixed and replay (no preallocated raw tail).
#SBATCH --job-name=ttt-timeline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --array=0-1
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%A_%a-%x.out
#SBATCH --error=logs/%A_%a-%x.err
set -euo pipefail
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}"
exec bash scripts/run_extract.sh
