#!/usr/bin/env bash
# Submit with --dependency=afterok:<rollout-array-id>.
#SBATCH --job-name=ttt-judge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%j-%x.out
#SBATCH --error=logs/%j-%x.err
set -euo pipefail
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}"
exec bash llm_judge/run_judge.sh
