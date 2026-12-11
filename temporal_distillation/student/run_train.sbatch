#!/bin/bash
#SBATCH --job-name=evit-student
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# Submit from the repository root.
cd "${REPO:-$SLURM_SUBMIT_DIR}"
CONFIG=${1:-config/student_intermediate.yaml}

if [[ ! -f .venv/bin/activate || ! -x .venv/bin/python ]]; then
    printf 'Create .venv and install the student requirements on the cluster before submitting.\n' >&2
    exit 1
fi
source .venv/bin/activate

EFFICIENTVIT_ROOT=${EFFICIENTVIT_ROOT:-$PWD/efficientvit}
if [[ ! -f "$EFFICIENTVIT_ROOT/efficientvit/sam_model_zoo.py" ]]; then
    printf 'EfficientViT checkout missing or incomplete at %s\n' "$EFFICIENTVIT_ROOT" >&2
    printf 'Run git submodule update --init efficientvit from the repository root, or set EFFICIENTVIT_ROOT to a valid checkout.\n' >&2
    exit 1
fi
export PYTHONPATH="$EFFICIENTVIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

args=(--config "$CONFIG")
if [[ -n ${TEACHER_MODE:-} ]]; then args+=(--teacher-mode "$TEACHER_MODE"); fi
if [[ -n ${TEACHER_TARGETS:-} ]]; then args+=(--teacher-targets "$TEACHER_TARGETS"); fi
if [[ -n ${PAIRS:-} ]]; then args+=(--pairs "$PAIRS"); fi
if [[ -n ${CALIBRATION:-} ]]; then args+=(--calibration "$CALIBRATION"); fi
if [[ -n ${SEED:-} ]]; then args+=(--seed "$SEED"); fi
if [[ -n ${DATA_ROOT:-} ]]; then args+=(--data-root "$DATA_ROOT"); fi
if [[ -n ${TEACHER_ROOT:-} ]]; then args+=(--teacher-root "$TEACHER_ROOT"); fi
if [[ -n ${CKPT:-} ]]; then args+=(--pretrained-checkpoint "$CKPT"); fi
if [[ -n ${OUT_DIR:-} ]]; then args+=(--output-root "$OUT_DIR"); fi
if [[ ${RESUME:-0} == 1 ]]; then args+=(--resume); fi
if [[ -n ${BATCH_SIZE:-} ]]; then args+=(--batch-size "$BATCH_SIZE"); fi
if [[ -n ${EPOCHS:-} ]]; then args+=(--epochs "$EPOCHS"); fi

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"
nvidia-smi

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check the PyTorch installation in .venv.")
print("GPU:", torch.cuda.get_device_name(0))
PY

srun python -m temporal_distillation.student.train "${args[@]}"
echo "Training finished at $(date)"
