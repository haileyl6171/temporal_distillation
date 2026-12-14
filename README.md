# Temporal Knowledge Distillation for Efficient Single-Frame Video Segmentation

**Can a student learn from video while seeing only one frame at inference?** On SAIL-VOS, the video-trained student gained **2.55 percentage points in mean IoU**, **3.77 in boundary F1** and **4.09 in foreground recall** over image supervision.

## Results

On 875 test frames from 35 held-out videos, the video-trained student achieved higher mean IoU in each occlusion band. The overall 95% confidence interval excludes zero, but each band’s interval includes zero.

| Occlusion | Image-trained mIoU | Video-trained mIoU | Difference (pp) | 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: |
| Low | 48.47% | 51.18% | +2.70 | [−0.67, 6.41] |
| Medium | 32.08% | 34.50% | +2.42 | [−1.62, 6.36] |
| High | 37.78% | 40.29% | +2.52 | [−1.50, 7.14] |
| **Overall** | **39.45%** | **42.00%** | **+2.55** | **[0.35, 4.84]** |

SAM 3’s video advantage grew with occlusion on the training set. The student’s estimated gain stayed close to 2.5 points across all three test bands.

![Video minus image mIoU in percentage points. Teacher gains rise from 2.28 to 8.71 as occlusion increases. Student gains range from 2.42 to 2.70.](docs/occlusion-gains.png)

[Full student and teacher results](docs/results.md) include boundary F1, foreground recovery, failure rates and confidence intervals.

## Method

We run SAM 3 in two modes on SAIL-VOS and train one EfficientViT-SAM-L0 student on each set of temperature-calibrated soft masks. At inference, both students see just **one RGB frame and a box** derived from the target’s visible ground-truth mask.

| Student | How SAM 3 generates training masks |
| --- | --- |
| Image-trained | Segments each selected frame independently. |
| Video-trained | Tracks through the full clip with memory and saves masks for the same frames. |

Both runs share the same teacher prompts, training frames, boxes, sample order, initialization and optimization budget. We freeze the image and prompt encoders and train only the mask decoder with pixelwise binary cross-entropy. When a teacher misses the target, its student receives an all-zero mask for that frame.

## SAIL-VOS dataset

SAIL-VOS provides a visible mask and an amodal mask that includes hidden regions. We use both to measure occlusion as `1 − visible area / amodal area`. **Students predict the visible mask.**

Each video contributes 25 frames of one fixed target. The splits share no videos. We exclude frames with an invisible target, an unusable amodal mask or at least 60% occlusion from selection. The video teacher still sees the full sequence.

| Split | Videos | Selected frames | Low [0%, 20%) | Medium [20%, 40%) | High [40%, 60%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 80 | 2,000 | 667 | 666 | 667 |
| Validation | 20 | 500 | 167 | 166 | 167 |
| Eval | 35 | 875 | 292 | 291 | 292 |

The [manifest](temporal_distillation/manifests/sailvos.json), [target IDs](temporal_distillation/manifests/sailvos_target_instances.json) and [prompts](temporal_distillation/manifests/prompts_sailvos.json) specify the exact selection.

## Quick start

For the full experiment, follow the [one-time GPU setup](docs/reproduction.md#one-time-setup). You’ll need a Linux machine with CUDA and access to SAM 3 weights or [existing teacher predictions](docs/reproduction.md#run-locally). Preparing the dataset from scratch streams about 181 GB of image archives.

The reported runs used [per-teacher calibration](docs/reproduction.md#paper-calibration), which is off by default. After setup, choose one command from the repository root.

| Command | What it does |
| --- | --- |
| `bash run_experiment.sh` | Run the full experiment locally on one GPU. |
| `bash run_experiment.sh --slurm` | Submit the experiment to Engaging. |
| `bash run_experiment.sh --smoke` | Run [CPU checks](docs/reproduction.md#cpu-smoke-test) with synthetic data. |
| `bash run_experiment.sh --dry-run` | Preview paths and stages with PyYAML installed. |

## Further reading

- [Setup, launcher options and manual commands](docs/reproduction.md)
- [Evaluation metrics and confidence intervals](docs/reproduction.md#final-evaluation)
- [SAIL-VOS storage and label review](docs/sailvos.md)
- [Earlier MOSE experiments and benchmarks](docs/mose.md)
