#!/bin/bash
# Reproduce the exact committed SAIL-VOS subset in another user's storage.
# Submit from repository root, with .venv containing numpy, pillow and scipy:
#   SAILVOS_OUT=/path/to/sailvos sbatch temporal_distillation/run_sailvos_handoff.sbatch
#SBATCH --job-name=sailvos-handoff
#SBATCH --partition=mit_data_transfer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=temporal_distillation/logs/%x_%j.out
#SBATCH --error=temporal_distillation/logs/%x_%j.err
set -euo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
export REPO="$PWD"
export SAILVOS_OUT=${SAILVOS_OUT:?set SAILVOS_OUT to the desired dataset directory}
RAW=${SAILVOS_RAW:-${SAILVOS_OUT}_raw}
MANIFEST=${SAILVOS_MANIFEST:-temporal_distillation/manifests/sailvos.json}
PY=.venv/bin/python
mkdir -p "$RAW" "$SAILVOS_OUT" temporal_distillation/logs
BOX=https://uofi.box.com/shared/static
fetch() {
    local name=$1 url=$2
    if [[ ! -f "$RAW/$name" ]]; then
        curl -sSfL --retry 5 "$BOX/$url" -o "$RAW/$name.partial"
        mv "$RAW/$name.partial" "$RAW/$name"
    fi
}
fetch sailvos_train_annotations.zip lpk44na77obt02h4ry1gmzxadb17x217.zip
fetch sailvos_val_annotations.zip rdz38pn6479vjhai4s444ejd004u2dgu.zip
ann=("$RAW/sailvos_train_annotations.zip" "$RAW/sailvos_val_annotations.zip")
$PY -m temporal_distillation.build_sailvos materialize "$MANIFEST" "${ann[@]}" \
    --output "$SAILVOS_OUT" --workers 6
$PY -m temporal_distillation.sailvos_labels "${ann[@]}" --output "$SAILVOS_OUT"
# This streams all official image archive parts without storing the original TARs.
bash temporal_distillation/run_sailvos_images.sbatch
