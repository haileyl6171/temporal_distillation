#!/bin/bash
#SBATCH --job-name=evit-eval
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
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
STUDENT_ROOT=${STUDENT_ROOT:-student_outputs}
EVAL_OUT_DIR=${EVAL_OUT_DIR:-eval_outputs}
EFFICIENTVIT_ROOT=${EFFICIENTVIT_ROOT:-$PWD/efficientvit}

if [[ ! -x .venv/bin/python || ! -f "$EFFICIENTVIT_ROOT/efficientvit/sam_model_zoo.py" ]]; then
    printf 'Set up the student .venv and EfficientViT checkout as described in student/README.md.\n' >&2
    exit 1
fi
export PYTHONPATH="$EFFICIENTVIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

for mode in image video; do
    srun .venv/bin/python -m temporal_distillation.student.evaluate \
        --data-root "$DATA_ROOT" --model "$mode" --checkpoint "$STUDENT_ROOT/$mode/best.pt" \
        --out-dir "$EVAL_OUT_DIR" --batch-size "${BATCH_SIZE:-8}"
done

if [[ -n ${PRETRAINED_CHECKPOINT:-} ]]; then
    srun .venv/bin/python -m temporal_distillation.student.evaluate \
        --data-root "$DATA_ROOT" --model pretrained --pretrained-checkpoint "$PRETRAINED_CHECKPOINT" \
        --decoder-init "${PRETRAINED_DECODER_INIT:-pretrained}" \
        --out-dir "$EVAL_OUT_DIR" --batch-size "${BATCH_SIZE:-8}"
fi
