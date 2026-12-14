from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a pipeline configuration is invalid."""


def _get(mapping: dict[str, Any], key: str, default: Any = None) -> Any:
    value = mapping.get(key, default)
    return default if value is None else value


def _resolve_path(value: str | None, base_dir: Path) -> str | None:
    if value is None:
        return None
    expanded = os.path.expandvars(str(value))
    unresolved = re.search(r"\$\{[^}]+\}|%[^%]+%", expanded)
    if unresolved:
        raise ConfigError(f"unresolved environment variable in path: {unresolved.group(0)}")
    path = Path(expanded).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


@dataclass(frozen=True)
class RoiConfig:
    mode: str = "absolute"
    x: float = 0.0
    y: float = 0.0
    width: float = 1.0
    height: float = 1.0
    source_size: tuple[int, int] | None = None
    require_source_size: bool = False
    resize_mode: str = "stretch"
    interpolation: str = "area"
    pad_value: int = 0

    def validate(self, input_size: int) -> None:
        if self.mode not in {"absolute", "normalized"}:
            raise ConfigError("roi.mode must be 'absolute' or 'normalized'")
        if self.width <= 0 or self.height <= 0:
            raise ConfigError("roi.width and roi.height must be positive")
        if self.mode == "normalized":
            if not (0 <= self.x < 1 and 0 <= self.y < 1):
                raise ConfigError("normalized ROI origin must be in [0, 1)")
            if self.x + self.width > 1.000001 or self.y + self.height > 1.000001:
                raise ConfigError("normalized ROI must stay inside the frame")
        if self.resize_mode not in {"stretch", "letterbox"}:
            raise ConfigError("roi.resize_mode must be 'stretch' or 'letterbox'")
        if self.interpolation not in {"area", "linear", "nearest"}:
            raise ConfigError("roi.interpolation must be area, linear, or nearest")
        if input_size <= 0:
            raise ConfigError("model.input_size must be positive")


@dataclass(frozen=True)
class ModelConfig:
    kind: str = "unet"
    checkpoint: str = ""
    input_size: int = 512
    device: str = "auto"
    ring_threshold: float = 0.5
    facula_threshold: float = 0.45
    repo_path: str | None = None
    pretrain_path: str | None = None

    def validate(self, view_mode: str) -> None:
        if self.kind not in {"unet", "dinov2"}:
            raise ConfigError("model.kind currently supports 'unet' and 'dinov2'")
        if not self.checkpoint:
            raise ConfigError("model.checkpoint is required")
        if not Path(self.checkpoint).is_file():
            raise ConfigError(f"model checkpoint does not exist: {self.checkpoint}")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ConfigError("model.device must be auto, cpu, or cuda")
        if not (0 < self.ring_threshold < 1 and 0 < self.facula_threshold < 1):
            raise ConfigError("segmentation thresholds must be between 0 and 1")
        if view_mode != "axial_endface":
            raise ConfigError(
                "The current checkpoints were trained only for view mode "
                "'axial_endface'. Side-view plume analysis needs a separate model."
            )
        if self.kind == "dinov2":
            if not self.repo_path or not Path(self.repo_path).is_dir():
                raise ConfigError("DINOv2 model requires an existing model.repo_path")
            if not self.pretrain_path or not Path(self.pretrain_path).is_file():
                raise ConfigError("DINOv2 model requires an existing model.pretrain_path")
            if self.input_size != 518:
                raise ConfigError("The current DINOv2 ViT-S/14 checkpoint requires input_size=518")


@dataclass(frozen=True)
class FeatureConfig:
    ring_component_min_area: int = 32
    facula_component_min_area: int = 20
    morph_open_kernel: int = 3

    def validate(self) -> None:
        if min(
            self.ring_component_min_area,
            self.facula_component_min_area,
            self.morph_open_kernel,
        ) < 0:
            raise ConfigError("feature thresholds must be non-negative")


@dataclass(frozen=True)
class DiagnosisConfig:
    enabled: bool = True
    off_mean_intensity: float = 5.0
    min_ring_area_ratio: float = 0.02
    min_ring_confidence: float = 0.20
    reference_profile: str | None = None
    z_attention: float = 4.0
    reference_features: tuple[str, ...] = (
        "ring_area_ratio",
        "ring_ellipse_major_px",
        "ring_ellipse_minor_px",
        "ring_width_px",
        "ring_mean_intensity",
        "ring_p99_intensity",
        "facula_count",
        "facula_area_ratio",
    )

    def validate(self) -> None:
        if self.off_mean_intensity < 0:
            raise ConfigError("diagnosis.off_mean_intensity must be non-negative")
        if not 0 <= self.min_ring_area_ratio <= 1:
            raise ConfigError("diagnosis.min_ring_area_ratio must be in [0, 1]")
        if not 0 <= self.min_ring_confidence <= 1:
            raise ConfigError("diagnosis.min_ring_confidence must be in [0, 1]")
        if self.z_attention <= 0:
            raise ConfigError("diagnosis.z_attention must be positive")
        if self.reference_profile and not Path(self.reference_profile).is_file():
            raise ConfigError(
                f"diagnosis.reference_profile does not exist: {self.reference_profile}"
            )


@dataclass(frozen=True)
class RuntimeConfig:
    frame_stride: int = 1
    max_frames: int | None = None
    preview_video: bool = True
    preview_scale: float = 0.25
    preview_every: int = 50
    mask_every: int = 50
    display: bool = False
    output_fps: float | None = None

    def validate(self) -> None:
        if self.frame_stride < 1:
            raise ConfigError("runtime.frame_stride must be at least 1")
        if self.max_frames is not None and self.max_frames < 1:
            raise ConfigError("runtime.max_frames must be positive or null")
        if not 0 < self.preview_scale <= 1:
            raise ConfigError("runtime.preview_scale must be in (0, 1]")
        if self.preview_every < 0:
            raise ConfigError("runtime.preview_every must be non-negative")
        if self.mask_every < 0:
            raise ConfigError("runtime.mask_every must be non-negative")
        if self.output_fps is not None and self.output_fps <= 0:
            raise ConfigError("runtime.output_fps must be positive")


@dataclass(frozen=True)
class PipelineConfig:
    path: Path
    name: str
    view_mode: str
    roi: RoiConfig
    model: ModelConfig
    features: FeatureConfig
    diagnosis: DiagnosisConfig
    runtime: RuntimeConfig
    sample_source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        self.roi.validate(self.model.input_size)
        self.model.validate(self.view_mode)
        self.features.validate()
        self.diagnosis.validate()
        self.runtime.validate()


def load_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"configuration does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ConfigError("configuration root must be an object")

    base_dir = config_path.parent
    roi_raw = _get(raw, "roi", {})
    model_raw = _get(raw, "model", {})
    feature_raw = _get(raw, "features", {})
    diagnosis_raw = _get(raw, "diagnosis", {})
    runtime_raw = _get(raw, "runtime", {})
    view_raw = _get(raw, "view", {})

    source_size_value = roi_raw.get("source_size")
    source_size = None
    if source_size_value is not None:
        if not isinstance(source_size_value, list) or len(source_size_value) != 2:
            raise ConfigError("roi.source_size must be [width, height]")
        source_size = (int(source_size_value[0]), int(source_size_value[1]))

    roi = RoiConfig(
        mode=str(_get(roi_raw, "mode", "absolute")),
        x=float(_get(roi_raw, "x", 0.0)),
        y=float(_get(roi_raw, "y", 0.0)),
        width=float(_get(roi_raw, "width", source_size[0] if source_size else 1.0)),
        height=float(_get(roi_raw, "height", source_size[1] if source_size else 1.0)),
        source_size=source_size,
        require_source_size=bool(_get(roi_raw, "require_source_size", False)),
        resize_mode=str(_get(roi_raw, "resize_mode", "stretch")),
        interpolation=str(_get(roi_raw, "interpolation", "area")),
        pad_value=int(_get(roi_raw, "pad_value", 0)),
    )
    model = ModelConfig(
        kind=str(_get(model_raw, "kind", "unet")).lower(),
        checkpoint=_resolve_path(model_raw.get("checkpoint"), base_dir) or "",
        input_size=int(_get(model_raw, "input_size", 512)),
        device=str(_get(model_raw, "device", "auto")).lower(),
        ring_threshold=float(_get(model_raw, "ring_threshold", 0.5)),
        facula_threshold=float(_get(model_raw, "facula_threshold", 0.45)),
        repo_path=_resolve_path(model_raw.get("repo_path"), base_dir),
        pretrain_path=_resolve_path(model_raw.get("pretrain_path"), base_dir),
    )
    features = FeatureConfig(
        ring_component_min_area=int(_get(feature_raw, "ring_component_min_area", 32)),
        facula_component_min_area=int(_get(feature_raw, "facula_component_min_area", 20)),
        morph_open_kernel=int(_get(feature_raw, "morph_open_kernel", 3)),
    )
    diagnosis = DiagnosisConfig(
        enabled=bool(_get(diagnosis_raw, "enabled", True)),
        off_mean_intensity=float(_get(diagnosis_raw, "off_mean_intensity", 5.0)),
        min_ring_area_ratio=float(_get(diagnosis_raw, "min_ring_area_ratio", 0.02)),
        min_ring_confidence=float(_get(diagnosis_raw, "min_ring_confidence", 0.20)),
        reference_profile=_resolve_path(diagnosis_raw.get("reference_profile"), base_dir),
        z_attention=float(_get(diagnosis_raw, "z_attention", 4.0)),
        reference_features=tuple(
            _get(
                diagnosis_raw,
                "reference_features",
                [
                    "ring_area_ratio",
                    "ring_ellipse_major_px",
                    "ring_ellipse_minor_px",
                    "ring_width_px",
                    "ring_mean_intensity",
                    "ring_p99_intensity",
                    "facula_count",
                    "facula_area_ratio",
                ],
            )
        ),
    )
    runtime = RuntimeConfig(
        frame_stride=int(_get(runtime_raw, "frame_stride", 1)),
        max_frames=runtime_raw.get("max_frames"),
        preview_video=bool(_get(runtime_raw, "preview_video", True)),
        preview_scale=float(_get(runtime_raw, "preview_scale", 0.25)),
        preview_every=int(_get(runtime_raw, "preview_every", 50)),
        mask_every=int(_get(runtime_raw, "mask_every", 50)),
        display=bool(_get(runtime_raw, "display", False)),
        output_fps=runtime_raw.get("output_fps"),
    )
    sample_source = raw.get("sample_source")
    if sample_source is not None:
        sample_source = os.path.expandvars(str(sample_source))
        unresolved = re.search(r"\$\{[^}]+\}|%[^%]+%", sample_source)
        if unresolved:
            raise ConfigError(
                f"unresolved environment variable in sample_source: {unresolved.group(0)}"
            )
    config = PipelineConfig(
        path=config_path,
        name=str(_get(raw, "name", config_path.stem)),
        view_mode=str(_get(view_raw, "mode", "axial_endface")),
        roi=roi,
        model=model,
        features=features,
        diagnosis=diagnosis,
        runtime=runtime,
        sample_source=str(sample_source) if sample_source else None,
        metadata={
            "schema_version": raw.get("schema_version", 1),
            "view": view_raw,
            "project": raw.get("project", {}),
        },
    )
    config.validate()
    return config
