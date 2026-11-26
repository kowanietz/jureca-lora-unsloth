#!/bin/bash
#SBATCH --job-name=lora-sft
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00

set -euo pipefail

# pull environment variables
cd "$SLURM_SUBMIT_DIR"
source env.sh

# run offline since compute nodes have no internet access
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# match CPU config to the Slurm allocation.
export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

srun .venv/bin/python scripts/train.py "$@" # arguments are passed to train.py
