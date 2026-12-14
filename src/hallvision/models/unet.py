from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from .base import ModelFrameOutput, ModelLoadError, SegmentationModel


def _load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet2(nn.Module):
    """Two-head U-Net matching the existing ring/facula checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.e1 = ConvBlock(3, 32)
        self.e2 = ConvBlock(32, 64)
        self.e3 = ConvBlock(64, 128)
        self.e4 = ConvBlock(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.bott = ConvBlock(256, 384)
        self.u4 = nn.ConvTranspose2d(384, 256, 2, 2)
        self.d4 = ConvBlock(512, 256)
        self.u3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.d3 = ConvBlock(256, 128)
        self.u2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.d2 = ConvBlock(128, 64)
        self.u1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.d1 = ConvBlock(64, 32)
        self.h_ring = nn.Conv2d(32, 1, 1)
        self.h_fac = nn.Conv2d(32, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        bottleneck = self.bott(self.pool(e4))
        d4 = self.d4(torch.cat([self.u4(bottleneck), e4], 1))
        d3 = self.d3(torch.cat([self.u3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.h_ring(d1), self.h_fac(d1)


class UNetSegmentationModel(SegmentationModel):
    kind = "unet"
    input_size = 512

    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        path = Path(checkpoint).resolve()
        if not path.is_file():
            raise ModelLoadError(f"checkpoint does not exist: {path}")
        if device == "auto":
            selected = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            selected = device
        if selected == "cuda" and not torch.cuda.is_available():
            raise ModelLoadError("CUDA was requested, but torch.cuda is unavailable")

        self.device = torch.device(selected)
        self.device_name = selected
        self.checkpoint = path
        payload = _load_checkpoint(path, self.device)
        state = payload.get("model", payload) if isinstance(payload, dict) else payload
        self.model = UNet2()
        try:
            self.model.load_state_dict(state)
        except RuntimeError as exc:
            raise ModelLoadError(f"U-Net checkpoint is incompatible: {exc}") from exc
        self.model.to(self.device).eval()
        self.checkpoint_metadata = {
            key: value
            for key, value in payload.items()
            if key != "model" and isinstance(value, (str, int, float, bool))
        } if isinstance(payload, dict) else {}

    def predict(self, image_bgr: np.ndarray) -> ModelFrameOutput:
        if image_bgr.shape[:2] != (self.input_size, self.input_size):
            image_bgr = cv2.resize(
                image_bgr,
                (self.input_size, self.input_size),
                interpolation=cv2.INTER_AREA,
            )
        image = image_bgr.astype(np.float32) / 255.0
        image = (image - image.mean()) / (image.std() + 1e-6)
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        tensor = tensor[None].to(self.device)
        with torch.inference_mode():
            ring_logits, facula_logits = self.model(tensor)
            ring = torch.sigmoid(ring_logits)[0, 0].float().cpu().numpy()
            facula = torch.sigmoid(facula_logits)[0, 0].float().cpu().numpy()
        return ModelFrameOutput(ring_probability=ring, facula_probability=facula)

    def warmup(self) -> None:
        self.predict(
            np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        )

    def description(self) -> dict[str, object]:
        description = super().description()
        description["checkpoint_metadata"] = self.checkpoint_metadata
        return description
