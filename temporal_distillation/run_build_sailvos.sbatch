#!/bin/bash
# Score SAIL-VOS occlusion from the annotation ZIPs, choose the splits, and write manifest + masks.
# Both steps resume, so a timed-out run can simply be resubmitted.
# Submit from the repository root. Images are added afterwards by run_sailvos_images.sbatch.
#SBATCH --job-name=sailvos-build
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=temporal_distillation/logs/%x_%j.out
#SBATCH --error=temporal_distillation/logs/%x_%j.err

set -euo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
RAW=${SAILVOS_RAW:?set SAILVOS_RAW to the folder with the official SAIL-VOS downloads}
OUT=${SAILVOS_OUT:-temporal_distillation/data/sailvos}
PY=.venv/bin/python
if [[ ! -f $RAW/sailvos_scores.json ]]; then
    srun $PY -m temporal_distillation.build_sailvos score \
        "$RAW"/sailvos_train_annotations.zip "$RAW"/sailvos_val_annotations.zip \
        --output "$RAW"/sailvos_scores.json --workers "$SLURM_CPUS_PER_TASK"
fi
images=()
if [[ -f $RAW/image_index.json ]]; then images=(--images "$RAW"/image_index.json); fi
reuse=()
if [[ -n ${SAILVOS_REUSE:-} ]]; then reuse=(--reuse "$SAILVOS_REUSE"); fi
preferred=()
if [[ -n ${SAILVOS_PREFERRED_MANIFEST:-} ]]; then preferred=(--preferred-manifest "$SAILVOS_PREFERRED_MANIFEST"); fi
if [[ ! -f $OUT/manifest.json ]]; then
    srun $PY -m temporal_distillation.build_sailvos prepare "$RAW"/sailvos_scores.json \
        --output "$OUT" --workers "$SLURM_CPUS_PER_TASK" "${images[@]}" "${reuse[@]}" "${preferred[@]}"
fi
if [[ ! -f $OUT/object_labels.json || ! -f $OUT/prompts.json || ! -f $OUT/target_instances.json ]]; then
    srun $PY -m temporal_distillation.sailvos_labels \
        "$RAW"/sailvos_train_annotations.zip "$RAW"/sailvos_val_annotations.zip --output "$OUT"
fi
