from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import RoiConfig


class RoiError(ValueError):
    """Raised when a frame cannot be mapped into the configured ROI."""


@dataclass(frozen=True)
class PreparedFrame:
    crop: np.ndarray
    model_image: np.ndarray
    source_size: tuple[int, int]
    source_rect: tuple[int, int, int, int]
    content_rect: tuple[int, int, int, int]
    model_size: int
    resize_mode: str

    @property
    def content_width(self) -> int:
        return self.content_rect[2]

    @property
    def content_height(self) -> int:
        return self.content_rect[3]


class RoiTransformer:
    def __init__(self, config: RoiConfig, model_size: int):
        self.config = config
        self.model_size = model_size

    def source_rect(self, image: np.ndarray) -> tuple[int, int, int, int]:
        if image.ndim < 2:
            raise RoiError("frame must have at least two dimensions")
        source_h, source_w = image.shape[:2]
        if self.config.require_source_size and self.config.source_size is not None:
            expected_w, expected_h = self.config.source_size
            if (source_w, source_h) != (expected_w, expected_h):
                raise RoiError(
                    "source size does not match the calibrated ROI: "
                    f"got {source_w}x{source_h}, expected {expected_w}x{expected_h}"
                )

        if self.config.mode == "normalized":
            x = int(round(self.config.x * source_w))
            y = int(round(self.config.y * source_h))
            width = int(round(self.config.width * source_w))
            height = int(round(self.config.height * source_h))
        else:
            x = int(round(self.config.x))
            y = int(round(self.config.y))
            width = int(round(self.config.width))
            height = int(round(self.config.height))

        if width < 2 or height < 2:
            raise RoiError(f"ROI is too small: {width}x{height}")
        if x < 0 or y < 0 or x + width > source_w or y + height > source_h:
            raise RoiError(
                f"ROI {(x, y, width, height)} lies outside source frame "
                f"{source_w}x{source_h}"
            )
        return x, y, width, height

    def _interpolation(self, source_w: int, source_h: int) -> int:
        if self.config.interpolation == "nearest":
            return cv2.INTER_NEAREST
        if self.config.interpolation == "linear":
            return cv2.INTER_LINEAR
        if source_w > self.model_size or source_h > self.model_size:
            return cv2.INTER_AREA
        return cv2.INTER_LINEAR

    def prepare(self, image: np.ndarray) -> PreparedFrame:
        source_h, source_w = image.shape[:2]
        rect = self.source_rect(image)
        x, y, width, height = rect
        crop = image[y : y + height, x : x + width].copy()
        interpolation = self._interpolation(width, height)

        if self.config.resize_mode == "stretch":
            model_image = cv2.resize(
                crop, (self.model_size, self.model_size), interpolation=interpolation
            )
            content_rect = (0, 0, self.model_size, self.model_size)
        else:
            scale = min(self.model_size / width, self.model_size / height)
            content_w = max(1, int(round(width * scale)))
            content_h = max(1, int(round(height * scale)))
            resized = cv2.resize(
                crop, (content_w, content_h), interpolation=interpolation
            )
            model_image = np.full(
                (self.model_size, self.model_size, crop.shape[2]),
                self.config.pad_value,
                dtype=crop.dtype,
            )
            left = (self.model_size - content_w) // 2
            top = (self.model_size - content_h) // 2
            model_image[top : top + content_h, left : left + content_w] = resized
            content_rect = (left, top, content_w, content_h)

        return PreparedFrame(
            crop=crop,
            model_image=model_image,
            source_size=(source_w, source_h),
            source_rect=rect,
            content_rect=content_rect,
            model_size=self.model_size,
            resize_mode=self.config.resize_mode,
        )

    def model_content(self, model_array: np.ndarray, prepared: PreparedFrame) -> np.ndarray:
        left, top, width, height = prepared.content_rect
        return model_array[top : top + height, left : left + width]

    def model_to_crop(
        self,
        model_array: np.ndarray,
        prepared: PreparedFrame,
        interpolation: int = cv2.INTER_LINEAR,
    ) -> np.ndarray:
        content = self.model_content(model_array, prepared)
        crop_w = prepared.source_rect[2]
        crop_h = prepared.source_rect[3]
        return cv2.resize(content, (crop_w, crop_h), interpolation=interpolation)
