# Test1 side-view plume training

This folder contains the independent U-Net and frozen-DINOv2 experiment for
the side-view `test1.mp4` data. It does not reuse the axial-endface ring model.

Classes:

- `plume`: the completed `plume` polygons and the legacy reviewed
  `bright_core` polygons normalized to `plume`;
- `cathode`: independently visible cathode glow.

Frames `238–242` are retained in the dataset but excluded from training
because their reviewed JSON files contain no valid polygon.

Prepare the merged local dataset:

```powershell
$env:HALLVISION_TEST1_MANUAL_ANNOTATIONS = "D:\datasets\test1\manual\images"
$env:HALLVISION_TEST1_REVIEWED_ANNOTATIONS = "D:\datasets\test1\reviewed\images"
python training\test1_plume\prepare_dataset.py
```

Train U-Net:

```powershell
python training\test1_plume\train_segmentation.py --model unet
```

Train DINOv2:

```powershell
python training\test1_plume\train_segmentation.py --model dinov2
```

Render the comparison video:

```powershell
python training\test1_plume\make_comparison_video.py `
  --video data\raw\test1.mp4
```
