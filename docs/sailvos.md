# SAIL-VOS storage and maintenance

For the fixed selection used in the experiment, follow the [reproduction instructions](reproduction.md#1-prepare-the-fixed-selection). Run all commands from the repository root.

## Video splits

| Split | Videos | Selected frames | Low [0%, 20%) | Medium [20%, 40%) | High [40%, 60%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 80 | 2,000 | 667 | 666 | 667 |
| Validation | 20 | 500 | 167 | 166 | 167 |
| Eval | 35 | 875 | 292 | 291 | 292 |

The [manifest](../temporal_distillation/manifests/sailvos.json), [target IDs](../temporal_distillation/manifests/sailvos_target_instances.json) and [prompts](../temporal_distillation/manifests/prompts_sailvos.json) specify the exact selection.

## Storage layout

The prepared folder contains `manifest.json`, `JPEGImages/<video_id>/<frame_id>.jpg` for every video frame, `Annotations/<video_id>/<frame_id>.png` for the selected frames (16-bit object IDs, background 0), `Annotations/<video_id>/unselected.zip` containing the remaining visible PNG masks, and `Amodal/<video_id>.npz` (bit-packed per-object amodal masks). Packing preserves all annotations while reducing inode usage. It also contains `object_labels.json`, `prompts.json`, and `target_instances.json`. The standard dataset reader supports the packed layout; use `frame.read_mask()` to load any frame's visible mask, whether loose or packed:

```python
from temporal_distillation.mose_dataset import MoseDataset, SAILVOS_ROOT
from temporal_distillation.build_sailvos import read_amodal_masks
from PIL import Image

dataset = MoseDataset(SAILVOS_ROOT)
video_id = dataset.video_ids("train")[0]
frame = dataset.select_frames(video_id)[0]
with Image.open(frame.mask_path) as visible:
    amodal = read_amodal_masks(SAILVOS_ROOT / "Amodal" / f"{video_id}.npz",
                               frame.frame_id, visible.width)

labels = dataset.object_labels(video_id)
target_id = dataset.target_object_id(video_id)
prompt = labels[target_id]["prompt"]  # None if the source name is ambiguous
if prompt:
    matching_ids = dataset.object_ids_for_prompt(video_id, prompt)
```

The raw annotation folder name and model identifier are preserved for every object. `Ped` and `Vehicle` provide the broad categories `person` and `vehicle`; prop prompts such as `sofa` and `office chair` are conservative translations of simulator asset names, **not human-written ground-truth captions**. Unmapped objects have a null prompt rather than an invented label. `target_instances.json` contains exactly one target per selected frame, always the same numeric instance ID within a video. `prompts.json` supplies one prompt per video in the teacher's existing list format. A prompt may match multiple instances; match predictions to the fixed numeric ground-truth ID. The teacher evaluation/export and student dataset readers honor the fixed target when present, while legacy MOSE manifests retain all-instance behavior.

If a recipient needs all visible masks as standalone PNGs and has sufficient inode quota, restore the loose layout:

```bash
.venv/bin/python -m temporal_distillation.sailvos_compact_masks --unpack --output /path/to/my/sailvos
```

## Label review and alternative selections

To recover labels for an existing prepared dataset without reading or rewriting any images or masks:

```bash
.venv/bin/python -m temporal_distillation.sailvos_labels \
  "$SAILVOS_RAW/sailvos_train_annotations.zip" "$SAILVOS_RAW/sailvos_val_annotations.zip"
```

For manual labeling, open the generated `temporal_distillation/data/sailvos_labeling.html` in a browser. It groups unresolved selected targets by raw asset name, displays representative original and visible-mask crops, and exports a JSON mapping of model names to text prompts. The file is self-contained and stays on the project's storage. To regenerate it after the images are ready:

```bash
.venv/bin/python -m temporal_distillation.sailvos_label_review \
  --manifest temporal_distillation/data/sailvos/manifest.json \
  --data-root temporal_distillation/data/sailvos \
  --annotations "$SAILVOS_RAW/sailvos_train_annotations.zip" "$SAILVOS_RAW/sailvos_val_annotations.zip" \
  --out temporal_distillation/data/sailvos_label_items.json \
  --html temporal_distillation/data/sailvos_labeling.html
```

Apply the exported mapping using the same `sailvos_labels` command above with `--manual-labels /path/to/sailvos_manual_labels.json`. This regenerates the label, target and prompt metadata without modifying images, masks or selections.

To rebuild the exact current fixed-track selection, use the [handoff job](reproduction.md#1-prepare-the-fixed-selection). The older exploratory frame-maximum builder can still score source annotations and generate a starting pool; place `sailvos_train_annotations.zip` and `sailvos_val_annotations.zip` in `SAILVOS_RAW`. From the repository root, using a `.venv` with NumPy, Pillow and SciPy:

```bash
mkdir -p temporal_distillation/logs
export SAILVOS_RAW=/path/to/official/sailvos/annotations
sbatch temporal_distillation/run_build_sailvos.sbatch
# After the annotation job finishes successfully:
sbatch temporal_distillation/run_sailvos_images.sbatch

# Check the prepared dataset after the transfer job finishes:
.venv/bin/python -m temporal_distillation.build_sailvos verify
```

The image job streams the official Box archive parts in order, keeping only the chosen videos' frames as JPEGs rather than storing the entire 181 GB download. It requests eight CPUs (the transfer queue's per-job limit). If interrupted, resubmit it to skip existing JPEGs; the archives must still be streamed again. The final verification checks that every manifest frame has a matching JPEG and visible mask and that each video has an amodal archive. The prepared data stays on shared storage rather than in Git.

To revise an existing dataset, set `SAILVOS_OUT` to a separate staging directory and `SAILVOS_REUSE` to the existing complete dataset for the annotation job. The builder reclassifies cached continuous scores, prefers the existing video assignments, and hard-links matching video sequences. Use the same staging output for the image job. After it succeeds, `run_sailvos_activate.sbatch` verifies and activates the revision, preserves the old dataset at `SAILVOS_BACKUP`, and refreshes the tracked metadata copies. Do not use the staging dataset for inference before verification.
