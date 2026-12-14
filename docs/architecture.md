# System architecture

## 1. Goals

HallVision provides one runtime contract for:

1. offline analysis of recorded videos;
2. real-time camera analysis;
3. replaceable segmentation models;
4. reproducible per-frame features and diagnostics;
5. workstation-to-Jetson deployment.

## 2. Scope boundary

The included checkpoints target **axial end-face ring and facula segmentation**.
Side-view plume divergence angle is a separate visual task and requires:

- side-view labeled data;
- a plow boundary or plume-cone model;
- nozzle-axis detection;
- camera calibration and physical scale;
- an explicit intensity threshold for the plume boundary.

The runtime rejects an incompatible `view.mode` instead of silently applying an
end-face model to side-view video.

## 3. Pipeline

```text
Video | Camera | Image sequence
              |
              v
        FrameSource
              |
              v
      RoiTransformer
  crop + resize / letterbox
              |
              v
     SegmentationModel
   U-Net | DINOv2 | future TRT
              |
      +-------+--------+
      |                |
      v                v
 FeatureExtractor   Visualizer
      |                |
      v                v
 StateDiagnosis     preview.mp4
      |
      v
 frames.csv | frames.jsonl | summary.json
```

## 4. Contracts

### Acquisition

`FrameSource` yields `(source_frame_index, timestamp_seconds, BGR image)`.
Source-specific metadata such as FPS, resolution, stride, and camera index is
preserved in the run summary.

### ROI

`RoiTransformer.prepare()` returns:

- source-resolution crop;
- square model image;
- source rectangle;
- content rectangle inside a letterboxed model input.

All overlays are mapped back to source coordinates.

### Model

```python
output = model.predict(model_image_bgr)
output.ring_probability
output.facula_probability
```

A backend must not read videos, modify diagnosis rules, or write experiment files.
This keeps future ONNX/TensorRT backends interchangeable.

### Features

Features depend only on the model image, probability maps, thresholds, and
connected-component configuration. They are deterministic and logged per frame.

### Diagnosis

Two levels are kept separate:

- operating state: `off`, `on`, `uncertain`;
- health state: `uncalibrated`, `normal`, `attention`.

Reference scoring uses median and MAD-derived robust scale. This prevents the
system from claiming health conclusions before a reference distribution exists.

## 5. Output schema

`frames.csv` is the primary analysis table. `frames.jsonl` preserves nested
diagnostic scores. `summary.json` is the audit record for model, source,
configuration, latency, state counts, and feature distributions.

Semantic PNG values:

- `0`: background;
- `1`: ring;
- `2`: facula.

## 6. Extending the project

### New segmentation model

1. Implement the segmentation contract in `src/hallvision/models/`.
2. Register the backend in `factory.py`.
3. Add model metadata and a reproducible test fixture.
4. Validate preprocessing and output probability semantics.
5. Update the model card and supported view mode.

### New view mode

1. Add a separate feature profile.
2. Add separate labels and checkpoints.
3. Keep existing axial metrics unchanged.
4. Add view-specific camera calibration and acceptance criteria.

### TensorRT backend

The TensorRT adapter should expose the same probability outputs and must pass a
per-frame numerical comparison against the PyTorch backend.
