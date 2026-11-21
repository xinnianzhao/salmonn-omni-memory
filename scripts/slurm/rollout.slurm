#!/usr/bin/env bash
# Array indexes are eta conditions, not dataset shards.
#SBATCH --job-name=ttt-rollout
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --array=0-1
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%A_%a-%x.out
#SBATCH --error=logs/%A_%a-%x.err
set -euo pipefail
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}"
exec bash scripts/run_rollout.sh
