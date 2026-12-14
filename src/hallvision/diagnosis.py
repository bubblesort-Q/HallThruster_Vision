from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import DiagnosisConfig


class DiagnosisError(ValueError):
    """Raised when a reference profile cannot be built or applied."""


@dataclass(frozen=True)
class ReferenceStat:
    center: float
    scale: float
    count: int


@dataclass(frozen=True)
class ReferenceProfile:
    path: Path | None
    stats: dict[str, ReferenceStat]

    def score(self, features: dict[str, float | int | None]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for name, stat in self.stats.items():
            value = features.get(name)
            if value is None or not math.isfinite(float(value)) or stat.scale <= 0:
                continue
            scores[name] = abs(float(value) - stat.center) / stat.scale
        return scores


def _finite_values(rows: Iterable[dict[str, str]], name: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        raw = row.get(name, "")
        if raw is None or str(raw).strip() == "":
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def build_reference_profile(
    features_csv: str | Path,
    output_json: str | Path,
    feature_names: Iterable[str],
    state_column: str = "operating_state",
    state_value: str = "on",
    min_samples: int = 5,
) -> ReferenceProfile:
    source = Path(features_csv).resolve()
    target = Path(output_json).resolve()
    if not source.is_file():
        raise DiagnosisError(f"feature CSV does not exist: {source}")
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise DiagnosisError("feature CSV has no rows")

    if state_column in rows[0]:
        rows = [row for row in rows if row.get(state_column) == state_value]
    if not rows:
        raise DiagnosisError(
            f"no rows with {state_column}={state_value!r} were found"
        )

    stats: dict[str, ReferenceStat] = {}
    for name in feature_names:
        values = _finite_values(rows, name)
        if len(values) < min_samples:
            continue
        array = np.asarray(values, np.float64)
        median = float(np.median(array))
        mad = float(np.median(np.abs(array - median)))
        scale = 1.4826 * mad
        if scale <= 1e-9:
            scale = float(array.std(ddof=1)) if array.size > 1 else 0.0
        stats[name] = ReferenceStat(center=median, scale=scale, count=len(values))
    if not stats:
        raise DiagnosisError("no reference features had enough finite samples")

    payload = {
        "schema_version": 1,
        "source": str(source),
        "state_filter": {state_column: state_value},
        "sample_rows": len(rows),
        "features": {
            name: {
                "center": stat.center,
                "scale": stat.scale,
                "count": stat.count,
            }
            for name, stat in stats.items()
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return load_reference_profile(target)


def load_reference_profile(path: str | Path | None) -> ReferenceProfile | None:
    if path is None:
        return None
    source = Path(path).resolve()
    if not source.is_file():
        raise DiagnosisError(f"reference profile does not exist: {source}")
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    stats: dict[str, ReferenceStat] = {}
    for name, raw in payload.get("features", {}).items():
        try:
            stats[name] = ReferenceStat(
                center=float(raw["center"]),
                scale=float(raw["scale"]),
                count=int(raw["count"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DiagnosisError(f"invalid reference statistic for {name}") from exc
    if not stats:
        raise DiagnosisError(f"reference profile has no usable features: {source}")
    return ReferenceProfile(path=source, stats=stats)


def operating_state(
    features: dict[str, float | int | None], config: DiagnosisConfig
) -> str:
    mean_intensity = features.get("roi_mean_intensity")
    ring_ratio = features.get("ring_area_ratio")
    ring_confidence = features.get("ring_confidence")
    if mean_intensity is None or float(mean_intensity) < config.off_mean_intensity:
        return "off"
    if ring_ratio is None or float(ring_ratio) < config.min_ring_area_ratio:
        return "uncertain"
    if (
        ring_confidence is None
        or float(ring_confidence) < config.min_ring_confidence
    ):
        return "uncertain"
    return "on"


def diagnose(
    features: dict[str, float | int | None],
    config: DiagnosisConfig,
    profile: ReferenceProfile | None,
) -> dict[str, object]:
    state = operating_state(features, config)
    if not config.enabled:
        return {
            "operating_state": state,
            "diagnostic_state": "disabled",
            "flags": [],
            "reference_scores": {},
        }
    if state == "off":
        return {
            "operating_state": state,
            "diagnostic_state": "off",
            "flags": [],
            "reference_scores": {},
        }
    if state == "uncertain":
        return {
            "operating_state": state,
            "diagnostic_state": "uncertain",
            "flags": ["ring_not_detected"],
            "reference_scores": {},
        }
    if profile is None:
        return {
            "operating_state": state,
            "diagnostic_state": "uncalibrated",
            "flags": [],
            "reference_scores": {},
        }
    scores = profile.score(features)
    flags = [
        f"reference_outlier:{name}"
        for name, score in scores.items()
        if score > config.z_attention
    ]
    return {
        "operating_state": state,
        "diagnostic_state": "attention" if flags else "normal",
        "flags": flags,
        "reference_scores": scores,
    }
