#!/bin/bash
# Activate a separately prepared SAIL-VOS revision only after transfer succeeds.
# Submit from repo root with an afterok dependency on the image job.
#SBATCH --job-name=sailvos-activate
#SBATCH --partition=mit_data_transfer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=temporal_distillation/logs/%x_%j.out
#SBATCH --error=temporal_distillation/logs/%x_%j.err

set -euo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
NEW=${SAILVOS_OUT:?set SAILVOS_OUT to the staging dataset}
CURRENT=${SAILVOS_CURRENT:-temporal_distillation/data/sailvos}
BACKUP=${SAILVOS_BACKUP:?set SAILVOS_BACKUP to a new backup path}
PY=.venv/bin/python
$PY -m temporal_distillation.build_sailvos verify --output "$NEW"
$PY - "$NEW" "$CURRENT" "$BACKUP" <<'PY'
import json
import os
from pathlib import Path
import shutil
import sys
from temporal_distillation.build_sailvos import CUTOFFS, TARGETS

new, current, backup = map(Path, sys.argv[1:])
assert len({p.resolve() for p in (new, current, backup)}) == 3
if not current.is_dir() or backup.exists():
    raise FileExistsError(f"Expected current dataset and unused backup: {current}, {backup}")
manifest = json.loads((new / "manifest.json").read_text())
labels = json.loads((new / "object_labels.json").read_text())
prompts = json.loads((new / "prompts.json").read_text())
targets = json.loads((new / "target_instances.json").read_text())
assert manifest["band_cutoffs"] == list(CUTOFFS)
assert set(manifest["videos"]) == set(labels) == set(prompts)
assert len(targets) == sum(len(v["selected_frame_ids"]) for v in manifest["videos"].values())
assert all(t["text_prompt"] for t in targets)
assert len({(t["video_id"], t["frame_id"]) for t in targets}) == len(targets)
assert {(t["video_id"], t["frame_id"]) for t in targets} == {
    (v, f) for v, d in manifest["videos"].items() for f in d["selected_frame_ids"]}
assert len(manifest["videos"]) == sum(n for n, _ in TARGETS.values())
for split, (n, counts) in TARGETS.items():
    assert sum(v["split"] == split for v in manifest["videos"].values()) == n
    assert tuple(manifest["split_counts"][split][k] for k in ("low", "medium", "high")) == counts
for video, data in manifest["videos"].items():
    for frame in data["frames"]:
        assert set(frame["object_scores"]) <= set(labels[video])

# Preserve the old dataset; common videos are hard linked rather than copied.
current.rename(backup)
try:
    new.rename(current)
except Exception:
    backup.rename(current)
    raise

# Refresh the tracked metadata copies only after successful activation.
for src, dst in (
    ("manifest.json", "sailvos.json"),
    ("object_labels.json", "sailvos_object_labels.json"),
    ("prompts.json", "prompts_sailvos.json"),
    ("target_instances.json", "sailvos_target_instances.json"),
):
    dest = Path("temporal_distillation/manifests") / dst
    partial = dest.with_suffix(".json.partial")
    shutil.copyfile(current / src, partial)
    os.replace(partial, dest)
print(f"Activated {current}; prior dataset retained at {backup}", flush=True)
PY
