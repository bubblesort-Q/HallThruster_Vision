from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import FeatureConfig
from .models.base import ModelFrameOutput
from .roi import PreparedFrame


FEATURE_NAMES = (
    "roi_mean_intensity",
    "background_mean_intensity",
    "ring_area_px",
    "ring_area_ratio",
    "ring_confidence",
    "ring_cx_norm",
    "ring_cy_norm",
    "ring_ellipse_major_px",
    "ring_ellipse_minor_px",
    "ring_ellipticity",
    "ring_orientation_deg",
    "ring_solidity",
    "ring_width_px",
    "ring_mean_intensity",
    "ring_p95_intensity",
    "ring_p99_intensity",
    "facula_count",
    "facula_area_px",
    "facula_area_ratio",
    "facula_max_area_px",
    "facula_confidence",
    "color_b_mean",
    "color_g_mean",
    "color_r_mean",
)


@dataclass(frozen=True)
class FeatureResult:
    values: dict[str, float | int | None]
    ring_mask: np.ndarray
    facula_mask: np.ndarray
    content_rect: tuple[int, int, int, int]


def _largest_component(mask: np.ndarray, min_area: int) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return np.zeros_like(mask, dtype=np.uint8)
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[component, cv2.CC_STAT_AREA] < min_area:
        return np.zeros_like(mask, dtype=np.uint8)
    return (labels == component).astype(np.uint8)


def _clean_mask(
    probability: np.ndarray,
    threshold: float,
    min_area: int,
    open_kernel: int,
) -> tuple[np.ndarray, np.ndarray]:
    mask = (probability >= threshold).astype(np.uint8)
    if open_kernel > 1:
        kernel = np.ones((open_kernel, open_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = _largest_component(mask, min_area)
    return mask, probability * mask


def _ellipse_features(mask: np.ndarray) -> dict[str, float | None]:
    result: dict[str, float | None] = {
        "cx_norm": None,
        "cy_norm": None,
        "major_px": None,
        "minor_px": None,
        "ellipticity": None,
        "orientation_deg": None,
        "width_px": None,
        "solidity": None,
    }
    if not mask.any():
        return result
    height, width = mask.shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return result
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5 or cv2.contourArea(contour) <= 0:
        return result
    (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
    major = float(max(axis_a, axis_b))
    minor = float(min(axis_a, axis_b))
    area = float(cv2.contourArea(contour))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    result.update(
        {
            "cx_norm": float(cx / max(width, 1)),
            "cy_norm": float(cy / max(height, 1)),
            "major_px": major,
            "minor_px": minor,
            "ellipticity": float(minor / major) if major > 0 else None,
            "orientation_deg": float(angle),
            "solidity": float(area / hull_area) if hull_area > 0 else None,
        }
    )

    ys, xs = np.nonzero(mask)
    radii = np.hypot(xs - cx, ys - cy)
    if radii.size:
        r10, r90 = np.percentile(radii, [10, 90])
        result["width_px"] = float(r90 - r10)
    return result


def extract_features(
    prepared: PreparedFrame,
    output: ModelFrameOutput,
    config: FeatureConfig,
    ring_threshold: float,
    facula_threshold: float,
) -> FeatureResult:
    left, top, width, height = prepared.content_rect
    image = prepared.model_image[top : top + height, left : left + width]
    ring_probability = output.ring_probability[top : top + height, left : left + width]
    facula_probability = output.facula_probability[
        top : top + height, left : left + width
    ]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    roi_area = float(width * height)

    ring_mask, ring_score_map = _clean_mask(
        ring_probability,
        ring_threshold,
        config.ring_component_min_area,
        config.morph_open_kernel,
    )
    facula_binary = (facula_probability >= facula_threshold).astype(np.uint8)
    if config.morph_open_kernel > 1:
        kernel = np.ones((config.morph_open_kernel, config.morph_open_kernel), np.uint8)
        facula_binary = cv2.morphologyEx(facula_binary, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        facula_binary, connectivity=8
    )
    facula_areas: list[int] = []
    facula_mask = np.zeros_like(facula_binary)
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area >= config.facula_component_min_area:
            facula_areas.append(area)
            facula_mask[labels == component] = 1

    ring_area = int(ring_mask.sum())
    ring_values = gray[ring_mask.astype(bool)]
    background_values = gray[~ring_mask.astype(bool)]
    ellipse = _ellipse_features(ring_mask)
    ring_confidence = (
        float(ring_score_map[ring_mask.astype(bool)].mean()) if ring_area else None
    )
    facula_total = int(sum(facula_areas))
    facula_confidence = (
        float(facula_probability[facula_mask.astype(bool)].mean())
        if facula_total
        else None
    )

    values: dict[str, float | int | None] = {
        "roi_mean_intensity": float(gray.mean()),
        "background_mean_intensity": (
            float(background_values.mean()) if background_values.size else None
        ),
        "ring_area_px": ring_area,
        "ring_area_ratio": float(ring_area / roi_area) if roi_area else None,
        "ring_confidence": ring_confidence,
        "ring_cx_norm": ellipse["cx_norm"],
        "ring_cy_norm": ellipse["cy_norm"],
        "ring_ellipse_major_px": ellipse["major_px"],
        "ring_ellipse_minor_px": ellipse["minor_px"],
        "ring_ellipticity": ellipse["ellipticity"],
        "ring_orientation_deg": ellipse["orientation_deg"],
        "ring_width_px": ellipse["width_px"],
        "ring_solidity": ellipse["solidity"],
        "ring_mean_intensity": (
            float(ring_values.mean()) if ring_values.size else None
        ),
        "ring_p95_intensity": (
            float(np.percentile(ring_values, 95)) if ring_values.size else None
        ),
        "ring_p99_intensity": (
            float(np.percentile(ring_values, 99)) if ring_values.size else None
        ),
        "facula_count": len(facula_areas),
        "facula_area_px": facula_total,
        "facula_area_ratio": float(facula_total / roi_area) if roi_area else None,
        "facula_max_area_px": max(facula_areas) if facula_areas else 0,
        "facula_confidence": facula_confidence,
        "color_b_mean": float(image[:, :, 0].mean()),
        "color_g_mean": float(image[:, :, 1].mean()),
        "color_r_mean": float(image[:, :, 2].mean()),
    }
    return FeatureResult(
        values=values,
        ring_mask=ring_mask,
        facula_mask=facula_mask,
        content_rect=prepared.content_rect,
    )
