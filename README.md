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
