#!/bin/bash
#SBATCH --job-name=sailvos-prepare
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

cd "${REPO:-$SLURM_SUBMIT_DIR}"
CONFIG=${1:-config/student_sailvos.yaml}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

srun .venv/bin/python -m temporal_distillation.student.prepare \
    --config "$CONFIG" --workers "$SLURM_CPUS_PER_TASK"
