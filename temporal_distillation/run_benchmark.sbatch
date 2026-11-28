#!/bin/bash
#SBATCH --job-name=mose-benchmark
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

cd "${REPO:-$SLURM_SUBMIT_DIR}"
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT to the prepared MOSE directory}
SAM3_CKPT=${SAM3_CKPT:?set SAM3_CKPT to the SAM 3 checkpoint}
STUDENT_ROOT=${STUDENT_ROOT:-student_outputs}
EVAL_OUT_DIR=${EVAL_OUT_DIR:-eval_outputs}
PROMPTS=${PROMPTS:-temporal_distillation/manifests/prompts_mose.json}
BENCHMARK_VIDEOS=${BENCHMARK_VIDEOS:-3}
EFFICIENTVIT_ROOT=${EFFICIENTVIT_ROOT:-$PWD/efficientvit}

if [[ ! -x .venv/bin/python || ! -f "$EFFICIENTVIT_ROOT/efficientvit/sam_model_zoo.py" ]]; then
    printf 'Set up the student .venv and EfficientViT checkout as described in student/README.md.\n' >&2
    exit 1
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
module load miniforge

for mode in image video; do
    srun conda run --no-capture-output -n sam3 python temporal_distillation/teacher/generate.py \
        --data-root "$DATA_ROOT" --out-dir "$EVAL_OUT_DIR" --checkpoint "$SAM3_CKPT" \
        --prompts "$PROMPTS" --modes "$mode" --benchmark-only --max-videos "$BENCHMARK_VIDEOS"
done

export PYTHONPATH="$EFFICIENTVIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
for mode in image video; do
    srun .venv/bin/python -m temporal_distillation.student.evaluate \
        --data-root "$DATA_ROOT" --out-dir "$EVAL_OUT_DIR" \
        --model "$mode" --checkpoint "$STUDENT_ROOT/$mode/best.pt" --batch-size "${BATCH_SIZE:-8}" \
        --benchmark-only --max-videos "$BENCHMARK_VIDEOS"
done
