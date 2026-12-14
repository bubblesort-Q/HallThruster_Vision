# Model card

## Task

Hall thruster axial end-face segmentation with two outputs:

- `ring`;
- `facula`.

## Included adapters

### U-Net

- 512×512 input;
- two segmentation heads;
- preferred edge deployment candidate.

### DINOv2 ViT-S/14 + decoder

- 518×518 input;
- frozen DINOv2 backbone;
- lightweight DPT-style decoder;
- preferred offline accuracy reference.

Exact trained metrics belong to the checkpoint release, not the framework source
tree. Add metric records under `models/` or a dedicated release artifact.

## Known limitations

- Strong sensitivity to camera view, scale, and ROI.
- Small facula recall needs separate validation.
- Cross-device color and exposure robustness is incomplete.
- End-face checkpoints cannot be used for side-view plume geometry.
- Health anomaly statistics remain uncalibrated until a reference profile is
  supplied.
