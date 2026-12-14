# Jetson Orin Nano deployment

## Recommended first target

Deploy the lightweight U-Net first. DINOv2 remains the offline accuracy reference
and teacher model until its Orin latency and power cost are measured.

## Target pipeline

```text
USB/CSI camera
      |
GStreamer acquisition
      |
latest-frame buffer
      |
ROI + preprocessing
      |
TensorRT FP16 engine
      |
mask cleanup + features + diagnosis
      |
display / JSONL / network event
```

## Realtime acquisition rules

- Use a bounded latest-frame buffer, not an unbounded queue.
- Drop stale frames when inference is slower than acquisition.
- Report decode, preprocess, inference, postprocess, and end-to-end latency
  separately.
- Use P50/P95, peak memory, power, and thermal behavior in acceptance reports.

## TensorRT acceptance checklist

- FP16 output agreement against PyTorch.
- Held-out cycle Dice change.
- P50/P95 engine latency.
- End-to-end frame rate.
- Power mode and thermal throttling.
- 30-minute stability.
- Automatic camera and engine recovery after restart.

## Side-view plume prerequisites

Before implementing divergence angle on an edge device, freeze:

- camera-to-thruster distance and angle;
- lens and distortion calibration;
- nozzle-axis detection method;
- side-view ROI and letterbox policy;
- intensity threshold defining the plume boundary;
- pixel-to-physical-angle conversion.
