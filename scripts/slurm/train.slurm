#!/usr/bin/env bash
# Select cluster/partition/account with sbatch flags, not embedded site paths.
#SBATCH --job-name=ttt-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=8
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%j-%x.out
#SBATCH --error=logs/%j-%x.err
set -euo pipefail
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}"
exec bash scripts/run_train.sh
