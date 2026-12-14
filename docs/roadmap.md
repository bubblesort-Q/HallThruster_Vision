# Roadmap

## 1.0.0 — Framework baseline

- [x] modular acquisition, ROI, inference, features, diagnosis, and export;
- [x] video, image-sequence, and camera sources;
- [x] U-Net and DINOv2 adapters;
- [x] semantic masks, probability maps, records, and summaries;
- [x] environment-based local assets;
- [x] unit tests and GitHub CI;
- [x] engineering and deployment documentation.

## 1.1 — Axial monitoring validation

- [ ] human-reviewed clean held-out set;
- [ ] checkpoint release manifests and checksums;
- [ ] stable-ON reference profile;
- [ ] long-run resource stability test;
- [ ] small-facula benchmark;
- [ ] output schema compatibility tests.

## 1.2 — Jetson deployment

- [ ] ONNX export validation;
- [ ] TensorRT FP16 backend;
- [ ] GStreamer camera source;
- [ ] latest-frame scheduling;
- [ ] board-level latency/power/thermal report;
- [ ] PyTorch vs TensorRT numerical regression.

## 2.0 — Side-view plume analysis

- [ ] side-view data and annotation protocol;
- [ ] nozzle-axis and scale calibration;
- [ ] plume-cone segmentation model;
- [ ] divergence angle and plume length features;
- [ ] intensity-to-physical-quantity calibration study;
- [ ] fusion with voltage, current, flow, and magnetic-field data.
