from __future__ import annotations

import platform
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from . import __version__
from .config import load_config


def environment_report(config_path: str | Path | None = None) -> dict[str, object]:
    report: dict[str, object] = {
        "hallvision_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ],
    }
    if config_path is not None:
        config = load_config(config_path)
        report["config"] = {
            "path": str(config.path),
            "name": config.name,
            "view_mode": config.view_mode,
            "model_kind": config.model.kind,
            "checkpoint": config.model.checkpoint,
            "input_size": config.model.input_size,
        }
    return report
