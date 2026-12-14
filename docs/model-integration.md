# Model integration guide

## Required behavior

Every segmentation adapter implements:

```python
class SegmentationModel:
    input_size: int
    view_mode: str
    device_name: str
    checkpoint: Path | None

    def predict(self, image_bgr: np.ndarray) -> ModelFrameOutput: ...

    def warmup(self) -> None: ...
```

The output contains two full-resolution probability maps in the normalized range
`[0, 1]`, matching the square model input.

## U-Net contract

- input: 512×512 BGR;
- scale: divide by 255;
- normalization: per-frame/per-channel pooled mean and standard deviation;
- outputs: ring and facula logits;
- probabilities: sigmoid.

## DINOv2 contract

- input: 518×518 RGB;
- backbone: DINOv2 ViT-S/14, frozen;
- normalization: ImageNet mean and standard deviation;
- outputs: ring and facula logits from the lightweight decoder.

## Adding an ONNX or TensorRT backend

1. Freeze preprocessing into a documented adapter.
2. Export probability outputs or apply sigmoid after engine execution.
3. Verify batch size, dynamic dimensions, and NCHW layout.
4. Compare at least 100 frames against PyTorch:
   - maximum absolute error;
   - mean absolute error;
   - mask disagreement ratio.
5. Record engine build versions and target device.
6. Preserve the same `ModelFrameOutput` contract.

## Checkpoint loading

Do not load untrusted pickle-based checkpoints. Release weights with checksums and
document the framework version. Model files are excluded by `.gitignore`.
