# MOSE v1 for temporal distillation

The prepared data is under `temporal_distillation/data/mosev1`. It uses three disjoint subsets of the fully annotated MOSE v1 training release. Training has 80 videos, validation has 20, and eval has 40. Each video contributes 25 saved frames and retains its complete JPEG and mask sequence. The pilot videos are excluded from validation and eval. [Official release and annotations](https://github.com/henghuiding/MOSE-api#-download)

For each visible object, the score is `1 - min(1, area / p95)`, where `p95` is the 95th percentile of the object's positive mask areas across the entire video. The highest object score determines the frame's level. Low is `[0, 0.2)`, medium is `[0.2, 0.4)`, and high is `[0.4, 0.6)`. Frames with no visible object or scores of 0.6 and above remain in the video and are excluded from the saved selections. Training has 667 low, 666 medium, and 667 high frames. Validation and eval are balanced as closely as the available frames allow.

## SAM 3 handoff

Use the prepared `mosev1` folder from shared project storage for inference. The committed [split manifest](temporal_distillation/manifests/mosev1.json) records the exact video IDs and the 25 saved frame IDs per video. Keep the prepared folder's `manifest.json` next to its `JPEGImages` and `Annotations` folders. You can pass another absolute dataset path to `MoseDataset` if you store the folder elsewhere.

The split manifest is derived from the MOSE v1 dataset by Ding et al. (ICCV 2023), released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). [Dataset source](https://mose.video/MOSEv1/)

## Image frames

Run from the workspace root. The Python reader uses the standard library.

```python
from temporal_distillation.mose_dataset import MoseDataset

dataset = MoseDataset()
video_id = dataset.video_ids("train")[0]
selection = dataset.select_frames(video_id)  # The saved 25 frames
for frame in selection:
    print(frame.image_path, frame.mask_path, frame.level, frame.object_scores)

# Search the entire video for matching frames
high_video = next(
    video for video in dataset.video_ids("train")
    if sum(frame.level == "high" for frame in dataset.get_video(video).frames) >= 5
)
high_selection = dataset.select_frames(high_video, count=5, occlusion="high")
```

The API returns frames in chronological order. An unfiltered request with a smaller count samples deterministically from the saved 25. A filtered request samples deterministically from all matching frames in the video. Requests exceeding the available count raise an error with the number available.

## Match SAM 3 predictions to the image selection

Use the same `selection` object for both workflows. SAM 3 receives the entire JPEG directory. The adapter collects predictions by SAM 3's zero-based `frame_index` and returns them in image order. An empty prediction payload is a result. A missing selected index raises an error. If the stream returns an index more than once, the last result is used. [SAM 3 video predictor](https://github.com/facebookresearch/sam3/blob/main/README.md)

```python
from temporal_distillation.mose_dataset import select_video_predictions

# predictor is your initialized SAM 3 video predictor.
video = dataset.get_video(video_id)
session = predictor.handle_request({
    "type": "start_session",
    "resource_path": str(video.jpeg_directory),
})["session_id"]

try:
    predictor.handle_request({
        "type": "add_prompt",
        "session_id": session,
        "frame_index": 0,
        "text": prompt,  # Use the text prompt for your target object.
    })
    stream = predictor.handle_stream_request({
        "type": "propagate_in_video",
        "session_id": session,
        "propagation_direction": "forward",
        "start_frame_index": 0,
    })
    matched = select_video_predictions(selection, stream)
finally:
    predictor.handle_request({"type": "close_session", "session_id": session})
```

## Rebuild

The preparation tools use NumPy, Pillow, and SciPy with `scipy.optimize.milp`. The command also accepts the training tarball or extracted training directory. The default pilot manifest records the videos already reviewed. Use `--pilot` to specify its location if moved and `--output` to build into a new directory.

```text
python -m pip install numpy pillow scipy
python -m temporal_distillation.build_mose prepare temporal_distillation/data/MOSE_release.zip
```

The output contains `manifest.json`, `JPEGImages/<video_id>`, and `Annotations/<video_id>`. The manifest stores the split, the saved frame IDs, and the score records for every frame in each selected video.

If rebuilding from the official archive, compare the video IDs, split membership, and saved frame IDs against the committed manifest before comparing predictions across runs.

## SAIL-VOS dataset

The prepared SAIL-VOS subset is under `temporal_distillation/data/sailvos`. The revised builder targets 135 distinct videos from the official training and validation releases, with 25 selected frames per video and their complete annotated image sequences. The installed split and its cutoffs are recorded in the [SAIL-VOS manifest](temporal_distillation/manifests/sailvos.json); an existing dataset remains active until a staged revision passes verification and is activated.

Unlike MOSE, SAIL-VOS provides amodal masks directly. For each visible object, occlusion is `1 - visible_area / amodal_area`, clipped to `[0, 1]`. **One fixed ground-truth object ID and one text prompt are selected per video.** Its own occlusion score determines the frame level: low `[0, 0.2)`, medium `[0.2, 0.4)`, high `[0.4, 0.6)`. Frames scoring 0.6 or higher, with the target invisible, or with an unusable target amodal mask are retained in the sequence but excluded from selection. Other objects do not set the target's occlusion level.

The target must have a known text prompt. The allocation preserves the existing 135 video IDs and split assignments, maximizes per-video band coverage, and retains exactly the requested split and band counts. 131 videos contain all three bands and four contain two bands; 128 videos contribute at least five frames in each band. Each video contributes exactly 25 frames of its own target.

| Split | Videos | Selected frames | Low | Medium | High |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 80 | 2,000 | 667 | 666 | 667 |
| Validation | 20 | 500 | 167 | 166 | 167 |
| Eval | 35 | 875 | 292 | 291 | 292 |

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

To rebuild the exact current fixed-track selection, use the independent handoff below. The older exploratory frame-maximum builder can still score source annotations and generate a starting pool; place `sailvos_train_annotations.zip` and `sailvos_val_annotations.zip` in `SAILVOS_RAW`. From the repository root, using a `.venv` with NumPy, Pillow and SciPy:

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

### Independent teacher handoff

The committed [manifest](temporal_distillation/manifests/sailvos.json), [target instances](temporal_distillation/manifests/sailvos_target_instances.json), and [prompts](temporal_distillation/manifests/prompts_sailvos.json) identify the exact experiment selection. A recipient with repository access can recreate it in their own storage without access to the original prepared folder:

```bash
mkdir -p temporal_distillation/logs
SAILVOS_OUT=/path/to/my/sailvos sbatch temporal_distillation/run_sailvos_handoff.sbatch
```

The job downloads the two official annotation ZIPs, materializes the exact committed manifest (no reallocation), generates the target and prompt metadata, streams the official image archives, and verifies both the image sequences and packed visible masks. It resumes from already prepared annotations and JPEGs on resubmission. The annotation ZIPs are cached in `${SAILVOS_OUT}_raw` by default; override `SAILVOS_RAW` to reuse existing copies. The job uses the repository's `.venv` with NumPy, Pillow, and SciPy.

If a recipient needs all visible masks as standalone PNGs and has sufficient inode quota, restore the loose layout:

```bash
.venv/bin/python -m temporal_distillation.sailvos_compact_masks --unpack --output /path/to/my/sailvos
```

For teacher inference, use the complete JPEG sequence in video mode and only the selected frames in image mode. Use the identical single per-video prompt in both modes and retain all predicted instances. The one fixed ground-truth instance is recorded in `target_instances.json` and in each video's manifest entry; match predictions to that ID downstream. Do not reuse teacher predictions or student training pairs from the previous frame-maximum selection, since both the selected frames and the target IDs changed.

## Final evaluation

Run from the outer repository root, using the teacher and student environments described in their READMEs. No new dependencies or changes to training/checkpoint selection are needed.

```bash
DATA=/path/to/prepared/mose
TEACHER=/path/to/teacher_outputs
STUDENT=/path/to/student_outputs
PRETRAINED=/path/to/efficientvit_sam_l0.pt
RESULTS=eval_outputs
PROMPTS=temporal_distillation/manifests/prompts_mose.json
SAM3=/path/to/sam3.pt
```

### Accuracy (all selected frames of the held-out `eval` split)

Use the SAM 3 environment to generate missing held-out masks. Score the saved masks with `.venv`. The `--final-eval` flag writes per-object held-out scores. Use `--write-pairs` to create training pairs.

```bash
python temporal_distillation/teacher/generate.py --data-root "$DATA" \
  --out-dir "$TEACHER" --splits eval --prompts "$PROMPTS" --checkpoint "$SAM3"
.venv/bin/python temporal_distillation/teacher/evaluate_teacher.py --data-root "$DATA" \
  --out-dir "$TEACHER" --final-eval
```

In the student environment, add the EfficientViT submodule to `PYTHONPATH`.
Each trained student loads its complete model state from `best.pt`. The optional
pretrained baseline uses the original EfficientViT weights.

```bash
export PYTHONPATH="$PWD/efficientvit${PYTHONPATH:+:$PYTHONPATH}"
for mode in image video; do
  python -m temporal_distillation.student.evaluate --data-root "$DATA" \
    --model "$mode" --checkpoint "$STUDENT/$mode/best.pt" --out-dir "$RESULTS"
done
# Optional, recommended: original student before distillation.
python -m temporal_distillation.student.evaluate --data-root "$DATA" \
  --pretrained-checkpoint "$PRETRAINED" --model pretrained --out-dir "$RESULTS"
```

Each model writes a `*_eval.jsonl` file, one row per visible GT object in each selected frame. Final teacher evaluation requires both modes for every eval video. With raw detections, it uses one-to-one IoU matching and retains every positive-overlap assignment. Unmatched GT objects score zero. Students use GT boxes and all GT objects, not just teacher-matched pairs. Boundary F1 uses inner mask contours and a tolerance of 0.8% of the image diagonal, rounded up to a minimum of one pixel; it is not the exact DAVIS implementation. Occlusion bins retain the existing frame-level definition. These are GT-object segmentation scores, not detection precision scores.

Teacher generation checks that video propagation returns every selected frame. If older eval outputs may have missing frames, regenerate both eval modes with `--overwrite`. Saved masks record detections only, so the evaluator treats frames with no saved detections as misses.

Use `.venv` to score saved assignments from a packed teacher archive such as `teacher_full_eval`.

```bash
.venv/bin/python temporal_distillation/teacher/evaluate_teacher.py --final-eval \
  --data-root mosev1 --packed-root teacher_full_eval --out-dir eval_outputs/run2
```

The archive stores both modes in `masks/<video>.npz`. Point `compare.py` at the two teacher JSONL files in `--out-dir`. The report labels these scores as archived assignments. Raw-detection evaluation can retain positive-overlap matches that the archive omitted.

### Engaging SLURM

From the repo root on the Engaging login node, submit the complete accuracy evaluation.

```bash
sbatch temporal_distillation/run_eval.sbatch
```

The launcher reads [config/eval.yaml](config/eval.yaml), which defaults to `mosev1`,
`student_outputs/run2`, and the packed `teacher_full_eval` archive. Edit that file
or pass another YAML config as the first argument to the script. The launcher saves
a copy of the config in `logs/` and logs the three job IDs to `slurm-<jobid>.out`.
The CPU teacher job and GPU student job can run in parallel. After both succeed,
the summary job writes `summary.json` and `summary.md` under `eval_out_dir`, which
defaults to `eval_outputs/run2`. The launcher and all three jobs use `.venv`, and
the student job also uses the EfficientViT submodule.

To evaluate raw teacher detections, set `teacher_format: raw` and point `teacher_root`
at the directory containing `image/` and `video/`. If the detections still need
generation, use the `sam3` Conda environment or submit the existing generation array
job, then submit the evaluation launcher after it succeeds.

```bash
REPO="$PWD/temporal_distillation" DATA_ROOT="$PWD/mosev1" \
  OUT_DIR=/path/to/teacher_outputs CKPT=/path/to/sam3.pt \
  PROMPTS="$PWD/temporal_distillation/manifests/prompts_mose.json" SPLIT_FILE= \
  EXTRA_ARGS="--splits eval" sbatch --array=0-3 temporal_distillation/teacher/run_array.sbatch
```

### Efficiency (optional separate run, no predictions saved)

On Engaging, submit the single-GPU benchmark with the same dataset, checkpoint
and output paths as in the evaluation config.
It defaults to three clips. Set `BENCHMARK_VIDEOS=40` for the full MOSE eval split.
Set `include_benchmarks: true` in the eval config to include existing benchmark
JSON files in a new evaluation summary. To update a report from existing accuracy
scores, use the aggregate command below.

```bash
DATA_ROOT="$PWD/mosev1" STUDENT_ROOT="$PWD/student_outputs/run2" \
  EVAL_OUT_DIR="$PWD/eval_outputs/run2" SAM3_CKPT=/path/to/sam3.pt \
  sbatch temporal_distillation/run_benchmark.sbatch
```

Use the same GPU model and full video sequences for each model. For a quick benchmark use the first 3 sorted eval clips in every command; remove `--max-videos 3` everywhere to use the full eval split. Run each command in a fresh process on one visible GPU, without SLURM array sharding. In the teacher environment:

```bash
for mode in image video; do
  python temporal_distillation/teacher/generate.py --data-root "$DATA" \
    --out-dir "$RESULTS" --prompts "$PROMPTS" --checkpoint "$SAM3" \
    --modes "$mode" --benchmark-only --max-videos 3
done
```

In the student environment:

```bash
for mode in image video; do
  python -m temporal_distillation.student.evaluate --data-root "$DATA" \
    --model "$mode" --checkpoint "$STUDENT/$mode/best.pt" --out-dir "$RESULTS" \
    --benchmark-only --max-videos 3
done
```

Both pipelines warm up on the first complete clip, synchronize CUDA around each measured clip, and exclude model initialization, GT prompt preparation, metrics, and prediction file writes. They include input reading, preprocessing, prompts, model inference and CPU output handling (teacher additionally stacks its returned masks). Video session creation/cleanup is timed. Students process all GT boxes for each frame using the existing model forward (which repeats image encoding per object); frames without boxes are read but need no forward pass. Teacher text prompts and student GT-box prompts are different workloads, and precisions may differ; these are pipeline comparisons, not matched model-kernel benchmarks. Latency is amortized clip time per frame, not interactive or first-frame latency. Peak GPU memory is the maximum PyTorch allocated memory in the measuring process (including weights); it excludes allocator reservations, non-PyTorch allocations, and any other process. Verify SAM 3 uses the measuring GPU/process before interpreting its memory. CPU smoke runs report null for GPU memory. The old `timing.jsonl` remains unchanged and is not used for benchmarking.

### Aggregate

```bash
.venv/bin/python -m temporal_distillation.compare \
  --results "$TEACHER"/teacher_*_eval.jsonl "$RESULTS"/student_*_eval.jsonl \
  --benchmarks "$RESULTS"/*_benchmark.json \
  --output "$RESULTS"/summary.json
```

Omit the `--benchmarks` line if not benchmarking. The aggregator checks identical object-frame keys and occlusion bins across models; benchmark reports must share the same GPU name and clip list/frame counts. It reports overall and per-bin IoU, boundary F1, sample counts, teacher/student video-minus-image IoU differences, and optional efficiency metrics. It also writes a Markdown results table beside the JSON. Missing bins are null. Results from fake models are for tests only.

Run tests with `python -m pytest -q temporal_distillation/tests`.

## SAIL-VOS soft-label student experiment

Run from the repository root with the student environment and EfficientViT checkout installed.
Set the scratch paths in `config/student_sailvos.yaml` and `config/eval_sailvos.yaml` for your cluster.
Both configs must use the same prepared data directory, and the evaluation `student_root` must
match the training `output_root`. Use a fresh output root for a new experiment.

```bash
mkdir -p logs
prep_job=$(sbatch --parsable temporal_distillation/student/run_prepare.sbatch config/student_sailvos.yaml)
```

The preparation job requests eight CPUs and processes up to eight videos concurrently.
Preparation reads the fixed selection and raw `image/<video>.npz` and `video/<video>.npz`
predictions. It assumes both teachers processed the selected frames with the agreed prompts
and stored genuine probabilities or logits. The artifacts do not record a per-frame processing
receipt. The script writes the shared 2,000-row `train_targets.jsonl` at `paths.pairs`
and a sibling `train_target_diagnostics.json` with coverage, misses, and IoU by mode and bin.
Each group's `video_minus_image` entry reports differences in best-overlap IoU and
positive-overlap coverage in percentage points, with pointwise 95% percentile intervals.
The bootstrap draws 80 training videos with replacement 10,000 times (seed 0), keeps
both-teacher misses, and weights each sampled target frame equally. Each bin records
how many draws contained at least one of its frames.
A processed target with zero overlap contributes a zero mask to the ordinary training loss.

In the same shell, queue both training jobs and evaluation. Each training job waits for preparation to succeed.

```bash
image_job=$(sbatch --parsable --dependency="afterok:${prep_job%%;*}" --export=ALL,TEACHER_MODE=image temporal_distillation/student/run_train.sbatch config/student_sailvos.yaml)
video_job=$(sbatch --parsable --dependency="afterok:${prep_job%%;*}" --export=ALL,TEACHER_MODE=video temporal_distillation/student/run_train.sbatch config/student_sailvos.yaml)
sbatch --dependency="afterok:${image_job%%;*}:${video_job%%;*}" temporal_distillation/run_eval.sbatch config/eval_sailvos.yaml
```

Evaluation uses each arm's `best.pt` and the fixed held-out targets. The comparison checks
both training configurations, initial decoder hashes, manifest hashes and each epoch's
sample order. Find `student_{image,video}_eval.jsonl`, `summary.json` and `summary.md`
in the configured `eval_out_dir`. The paired differences for IoU and boundary F1 are in
percentage points, with intervals from 10,000 paired video bootstrap draws.

The SAIL-VOS summary leads with held-out student performance and includes a second
section for teacher supervision on the training set. The comparison job reads
`train_target_diagnostics.json` beside the manifest recorded in the training configs.
The Markdown shows teacher best-overlap IoU, coverage, paired differences with
confidence intervals, and joint detection counts. The JSON includes the original
diagnostics under `teacher_supervision`.
