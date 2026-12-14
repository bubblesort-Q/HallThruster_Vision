from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import ModelFrameOutput, ModelLoadError, SegmentationModel
from .unet import _load_checkpoint


class Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, size: int) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.net(x)


class DinoSeg(nn.Module):
    def __init__(self, repo_path: Path, pretrain_path: Path, input_size: int):
        super().__init__()
        repo_text = str(repo_path)
        if repo_text not in sys.path:
            sys.path.insert(0, repo_text)
        try:
            from dinov2.models.vision_transformer import vit_small
        except ImportError as exc:
            raise ModelLoadError(
                f"cannot import DINOv2 from repo_path: {repo_path}"
            ) from exc

        self.backbone = vit_small(
            patch_size=14,
            img_size=input_size,
            init_values=1.0,
            block_chunks=0,
        )
        state = _load_checkpoint(pretrain_path, torch.device("cpu"))
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        try:
            self.backbone.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ModelLoadError(f"DINOv2 pretrained weights are incompatible: {exc}") from exc
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()

        self.proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(384, 64, 1, bias=False),
                    nn.GroupNorm(8, 64),
                    nn.GELU(),
                )
                for _ in range(4)
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.u1 = Up(128, 96)
        self.u2 = Up(96, 64)
        self.u3 = Up(64, 48)
        self.u4 = Up(48, 32)
        self.h_ring = nn.Conv2d(32, 1, 1)
        self.h_fac = nn.Conv2d(32, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            features = self.backbone.get_intermediate_layers(
                x, n=[2, 5, 8, 11], reshape=True
            )
        projected = [
            layer(feature)
            for layer, feature in zip(self.proj, features, strict=True)
        ]
        z = self.fuse(torch.cat(projected, 1))
        z = self.u1(z, 74)
        z = self.u2(z, 148)
        z = self.u3(z, 296)
        z = self.u4(z, 518)
        return self.h_ring(z), self.h_fac(z)


class DinoV2SegmentationModel(SegmentationModel):
    kind = "dinov2"
    input_size = 518
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(
        self,
        checkpoint: str | Path,
        repo_path: str | Path,
        pretrain_path: str | Path,
        device: str = "auto",
    ):
        path = Path(checkpoint).resolve()
        repo = Path(repo_path).resolve()
        pretrain = Path(pretrain_path).resolve()
        for label, candidate in (
            ("checkpoint", path),
            ("model repo", repo),
            ("pretrained weights", pretrain),
        ):
            if not candidate.exists():
                raise ModelLoadError(f"DINOv2 {label} does not exist: {candidate}")
        if device == "auto":
            selected = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            selected = device
        if selected == "cuda" and not torch.cuda.is_available():
            raise ModelLoadError("CUDA was requested, but torch.cuda is unavailable")

        self.device = torch.device(selected)
        self.device_name = selected
        self.checkpoint = path
        self.model = DinoSeg(repo, pretrain, self.input_size)
        payload = _load_checkpoint(path, self.device)
        state = payload.get("decoder", payload) if isinstance(payload, dict) else payload
        try:
            result = self.model.load_state_dict(state, strict=False)
        except RuntimeError as exc:
            raise ModelLoadError(f"DINOv2 decoder checkpoint is incompatible: {exc}") from exc
        unexpected = list(result.unexpected_keys)
        if unexpected:
            raise ModelLoadError(
                f"DINOv2 decoder contains unexpected keys: {unexpected[:5]}"
            )
        self.model.to(self.device).eval()
        self.checkpoint_metadata = {
            key: value
            for key, value in payload.items()
            if key != "decoder" and isinstance(value, (str, int, float, bool))
        } if isinstance(payload, dict) else {}

    def predict(self, image_bgr: np.ndarray) -> ModelFrameOutput:
        if image_bgr.shape[:2] != (self.input_size, self.input_size):
            image_bgr = cv2.resize(
                image_bgr,
                (self.input_size, self.input_size),
                interpolation=cv2.INTER_AREA,
            )
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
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
