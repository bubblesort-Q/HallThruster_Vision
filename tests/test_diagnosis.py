from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from hallvision.config import DiagnosisConfig
from hallvision.diagnosis import (
    build_reference_profile,
    diagnose,
    load_reference_profile,
)
from tests.helpers import write_dinov2_config


class DiagnosisTests(unittest.TestCase):
    def test_reference_profile_detects_outlier(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "frames.csv"
            output = Path(temp_dir) / "reference.json"
            rows = []
            for index in range(12):
                rows.append(
                    {
                        "operating_state": "on",
                        "ring_area_ratio": str(0.30 + index * 0.0002),
                        "ring_mean_intensity": str(140 + index * 0.1),
                        "facula_count": "3",
                    }
                )
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            profile = build_reference_profile(
                source,
                output,
                ["ring_area_ratio", "ring_mean_intensity", "facula_count"],
            )
            self.assertEqual(len(profile.stats), 3)
            self.assertIsNotNone(load_reference_profile(output))
            features = {
                "roi_mean_intensity": 60.0,
                "ring_area_ratio": 0.9,
                "ring_confidence": 0.9,
                "ring_mean_intensity": 140.5,
                "facula_count": 3,
            }
            result = diagnose(
                features,
                DiagnosisConfig(z_attention=4.0),
                profile,
            )
            self.assertEqual(result["operating_state"], "on")
            self.assertEqual(result["diagnostic_state"], "attention")
            self.assertTrue(result["flags"])

    def test_uncalibrated_state_is_explicit(self) -> None:
        result = diagnose(
            {
                "roi_mean_intensity": 60.0,
                "ring_area_ratio": 0.3,
                "ring_confidence": 0.9,
            },
            DiagnosisConfig(),
            None,
        )
        self.assertEqual(result["diagnostic_state"], "uncalibrated")

    def test_repository_dinov2_config_is_valid(self) -> None:
        from hallvision.config import load_config

        with tempfile.TemporaryDirectory() as temp_dir:
            config = load_config(write_dinov2_config(Path(temp_dir)))
            self.assertEqual(config.model.kind, "dinov2")
            self.assertEqual(config.model.input_size, 518)


if __name__ == "__main__":
    unittest.main()
