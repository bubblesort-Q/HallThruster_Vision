from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_unet_config(
    directory: Path,
    *,
    checkpoint_value: str | None = None,
    extra_model: dict[str, Any] | None = None,
) -> Path:
    checkpoint = directory / "model.pt"
    checkpoint.write_bytes(b"placeholder")
    model = {
        "kind": "unet",
        "checkpoint": checkpoint_value or str(checkpoint),
        "input_size": 512,
        "device": "auto",
        "ring_threshold": 0.5,
        "facula_threshold": 0.45,
    }
    if extra_model:
        model.update(extra_model)
    payload = {
        "schema_version": 1,
        "name": "test-unet",
        "view": {"mode": "axial_endface"},
        "roi": {
            "mode": "absolute",
            "x": 0,
            "y": 0,
            "width": 512,
            "height": 512,
            "source_size": [512, 512],
            "require_source_size": True,
            "resize_mode": "stretch",
        },
        "model": model,
        "features": {},
        "diagnosis": {
            "enabled": True,
            "reference_profile": None,
        },
        "runtime": {},
    }
    target = directory / "config.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


def write_dinov2_config(directory: Path) -> Path:
    checkpoint = directory / "decoder.pt"
    pretrain = directory / "pretrain.pth"
    repo = directory / "dinov2-repo"
    checkpoint.write_bytes(b"placeholder")
    pretrain.write_bytes(b"placeholder")
    repo.mkdir()
    payload = {
        "schema_version": 1,
        "name": "test-dinov2",
        "view": {"mode": "axial_endface"},
        "roi": {
            "mode": "absolute",
            "x": 0,
            "y": 0,
            "width": 518,
            "height": 518,
            "source_size": [518, 518],
            "require_source_size": True,
            "resize_mode": "stretch",
        },
        "model": {
            "kind": "dinov2",
            "checkpoint": str(checkpoint),
            "input_size": 518,
            "device": "cpu",
            "ring_threshold": 0.5,
            "facula_threshold": 0.45,
            "repo_path": str(repo),
            "pretrain_path": str(pretrain),
        },
        "features": {},
        "diagnosis": {"enabled": True, "reference_profile": None},
        "runtime": {},
    }
    target = directory / "dinov2.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target
