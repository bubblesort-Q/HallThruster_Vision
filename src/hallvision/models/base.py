from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class ModelLoadError(RuntimeError):
    """Raised when a segmentation backend cannot be initialized."""


@dataclass(frozen=True)
class ModelFrameOutput:
    ring_probability: np.ndarray
    facula_probability: np.ndarray


class SegmentationModel:
    kind = "base"
    input_size = 0
    view_mode = "axial_endface"
    device_name = "unknown"
    checkpoint: Path | None = None

    def predict(self, image_bgr: np.ndarray) -> ModelFrameOutput:
        raise NotImplementedError

    def warmup(self) -> None:
        """Run one untimed inference so online latency excludes first-use setup."""

    def description(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "input_size": self.input_size,
            "device": self.device_name,
            "checkpoint": str(self.checkpoint) if self.checkpoint else None,
            "view_mode": self.view_mode,
        }
