from __future__ import annotations

from .base import ModelLoadError, SegmentationModel
from .dinov2 import DinoV2SegmentationModel
from .unet import UNetSegmentationModel


def build_model(
    kind: str,
    checkpoint: str,
    device: str,
    input_size: int,
    repo_path: str | None = None,
    pretrain_path: str | None = None,
) -> SegmentationModel:
    if kind == "unet":
        if input_size % 16 != 0:
            raise ModelLoadError("U-Net input_size must be divisible by 16")
        return UNetSegmentationModel(checkpoint=checkpoint, device=device)
    if kind == "dinov2":
        if not repo_path or not pretrain_path:
            raise ModelLoadError("DINOv2 requires repo_path and pretrain_path")
        return DinoV2SegmentationModel(
            checkpoint=checkpoint,
            repo_path=repo_path,
            pretrain_path=pretrain_path,
            device=device,
        )
    raise ModelLoadError(f"unsupported model backend: {kind}")
