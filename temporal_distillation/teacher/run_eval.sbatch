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

args=(--data-root "$DATA_ROOT" --final-eval)
case ${TEACHER_FORMAT:-raw} in
    raw) args+=(--out-dir "$TEACHER_ROOT") ;;
    packed) args+=(--packed-root "$TEACHER_ROOT" --out-dir "${EVAL_OUT_DIR:-eval_outputs}") ;;
    *) printf 'TEACHER_FORMAT must be raw or packed.\n' >&2; exit 2 ;;
esac

export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
srun .venv/bin/python temporal_distillation/teacher/evaluate_teacher.py "${args[@]}"
