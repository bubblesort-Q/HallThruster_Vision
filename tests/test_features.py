from __future__ import annotations

import unittest

import cv2
import numpy as np

from hallvision.config import DiagnosisConfig, FeatureConfig
from hallvision.diagnosis import operating_state
from hallvision.features import extract_features
from hallvision.models.base import ModelFrameOutput
from hallvision.roi import PreparedFrame


class FeatureTests(unittest.TestCase):
    def test_synthetic_ring_and_facula(self) -> None:
        size = 128
        image = np.zeros((size, size, 3), np.uint8)
        cv2.circle(image, (64, 64), 48, (180, 180, 180), 10, cv2.LINE_AA)
        cv2.circle(image, (96, 64), 5, (255, 255, 255), -1)
        ring_probability = np.zeros((size, size), np.float32)
        cv2.circle(ring_probability, (64, 64), 48, 0.95, 10)
        facula_probability = np.zeros((size, size), np.float32)
        cv2.circle(facula_probability, (96, 64), 5, 0.9, -1)
        prepared = PreparedFrame(
            crop=image,
            model_image=image,
            source_size=(size, size),
            source_rect=(0, 0, size, size),
            content_rect=(0, 0, size, size),
            model_size=size,
            resize_mode="stretch",
        )
        result = extract_features(
            prepared,
            ModelFrameOutput(ring_probability, facula_probability),
            FeatureConfig(
                ring_component_min_area=20,
                facula_component_min_area=10,
                morph_open_kernel=3,
            ),
            ring_threshold=0.5,
            facula_threshold=0.45,
        )
        self.assertGreater(result.values["ring_area_ratio"], 0.1)
        self.assertEqual(result.values["facula_count"], 1)
        self.assertGreater(result.values["ring_ellipse_major_px"], 80)
        self.assertEqual(
            operating_state(result.values, DiagnosisConfig()), "on"
        )

    def test_dark_frame_is_off(self) -> None:
        image = np.ones((64, 64, 3), np.uint8)
        probability = np.ones((64, 64), np.float32) * 0.9
        prepared = PreparedFrame(
            crop=image,
            model_image=image,
            source_size=(64, 64),
            source_rect=(0, 0, 64, 64),
            content_rect=(0, 0, 64, 64),
            model_size=64,
            resize_mode="stretch",
        )
        result = extract_features(
            prepared,
            ModelFrameOutput(probability, np.zeros_like(probability)),
            FeatureConfig(),
            ring_threshold=0.5,
            facula_threshold=0.45,
        )
        self.assertEqual(
            operating_state(result.values, DiagnosisConfig(off_mean_intensity=5)),
            "off",
        )


if __name__ == "__main__":
    unittest.main()
