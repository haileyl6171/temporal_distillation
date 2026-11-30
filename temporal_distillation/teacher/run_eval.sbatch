#!/bin/bash
#SBATCH --job-name=mose-teacher-eval
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

cd "${REPO:-$SLURM_SUBMIT_DIR}"
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT to the prepared MOSE directory}
TEACHER_ROOT=${TEACHER_ROOT:?set TEACHER_ROOT to the SAM 3 predictions directory}

export PYTHONUNBUFFERED=1

srun .venv/bin/python temporal_distillation/teacher/evaluate_teacher.py \
    --data-root "$DATA_ROOT" --out-dir "$TEACHER_ROOT" --final-eval
