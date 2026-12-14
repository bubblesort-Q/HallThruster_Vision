from __future__ import annotations

import cv2
import numpy as np

from .features import FeatureResult
from .roi import PreparedFrame, RoiTransformer


STATE_COLORS = {
    "on": (80, 230, 80),
    "off": (180, 180, 180),
    "uncertain": (0, 190, 255),
    "attention": (0, 80, 255),
    "normal": (80, 230, 80),
    "uncalibrated": (230, 200, 80),
    "disabled": (180, 180, 180),
}


def _fit_preview_size(width: int, height: int, scale: float) -> tuple[int, int]:
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def render_preview(
    frame: np.ndarray,
    prepared: PreparedFrame,
    features: FeatureResult,
    diagnosis: dict[str, object],
    transformer: RoiTransformer,
    inference_ms: float,
    preview_scale: float,
) -> np.ndarray:
    source_h, source_w = frame.shape[:2]
    preview_w, preview_h = _fit_preview_size(source_w, source_h, preview_scale)
    preview = cv2.resize(frame, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
    sx = preview_w / source_w
    sy = preview_h / source_h
    roi_x, roi_y, roi_w, roi_h = prepared.source_rect
    px = int(round(roi_x * sx))
    py = int(round(roi_y * sy))
    pw = max(1, int(round(roi_w * sx)))
    ph = max(1, int(round(roi_h * sy)))

    masks = [features.ring_mask, features.facula_mask]
    colors = [(255, 140, 20), (30, 255, 100)]
    left, top, content_w, content_h = features.content_rect
    for mask, color in zip(masks, colors, strict=True):
        full_mask = np.zeros((prepared.model_size, prepared.model_size), np.uint8)
        full_mask[top : top + content_h, left : left + content_w] = mask
        crop_mask = transformer.model_to_crop(
            full_mask, prepared, interpolation=cv2.INTER_NEAREST
        )
        if crop_mask.shape != (ph, pw):
            crop_mask = cv2.resize(
                crop_mask, (pw, ph), interpolation=cv2.INTER_NEAREST
            )
        if not crop_mask.any():
            continue
        color_layer = np.zeros((ph, pw, 3), np.uint8)
        color_layer[crop_mask.astype(bool)] = color
        region = preview[py : py + ph, px : px + pw]
        blended = cv2.addWeighted(region, 0.72, color_layer, 0.28, 0)
        preview[py : py + ph, px : px + pw] = blended
        contours, _ = cv2.findContours(
            crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        shifted = [contour + np.array([[[px, py]]]) for contour in contours]
        cv2.drawContours(preview, shifted, -1, color, 2, cv2.LINE_AA)

    cv2.rectangle(preview, (px, py), (px + pw - 1, py + ph - 1), (80, 220, 255), 1)
    operating = str(diagnosis.get("operating_state", "unknown"))
    diagnostic = str(diagnosis.get("diagnostic_state", "unknown"))
    color = STATE_COLORS.get(diagnostic, STATE_COLORS.get(operating, (255, 255, 255)))
    cv2.putText(
        preview,
        f"{operating.upper()} / {diagnostic}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        color,
        2,
        cv2.LINE_AA,
    )
    roi_mean = features.values.get("roi_mean_intensity")
    ring_ratio = features.values.get("ring_area_ratio")
    facula_count = features.values.get("facula_count")
    detail = (
        f"I={roi_mean:.1f}  ring={float(ring_ratio or 0):.3f}  "
        f"fac={facula_count}  infer={inference_ms:.1f}ms"
    )
    cv2.putText(
        preview,
        detail,
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return preview
