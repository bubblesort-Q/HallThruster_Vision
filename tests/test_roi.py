from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hallvision.config import ConfigError, RoiConfig, load_config
from hallvision.roi import RoiError, RoiTransformer
from tests.helpers import write_unet_config


class RoiTransformerTests(unittest.TestCase):
    def test_absolute_roi_and_coordinate_mapping(self) -> None:
        image = np.zeros((80, 100, 3), np.uint8)
        transformer = RoiTransformer(
            RoiConfig(
                mode="absolute",
                x=10,
                y=8,
                width=40,
                height=20,
                source_size=(100, 80),
                require_source_size=True,
                resize_mode="stretch",
            ),
            32,
        )
        prepared = transformer.prepare(image)
        self.assertEqual(prepared.source_rect, (10, 8, 40, 20))
        self.assertEqual(prepared.model_image.shape, (32, 32, 3))
        mapped = transformer.model_to_crop(
            np.ones((32, 32), np.float32), prepared
        )
        self.assertEqual(mapped.shape, (20, 40))

    def test_letterbox_preserves_aspect_ratio(self) -> None:
        transformer = RoiTransformer(
            RoiConfig(
                mode="absolute",
                width=40,
                height=20,
                resize_mode="letterbox",
            ),
            32,
        )
        prepared = transformer.prepare(np.zeros((20, 40, 3), np.uint8))
        self.assertEqual(prepared.content_rect, (0, 8, 32, 16))

    def test_source_size_mismatch_is_rejected(self) -> None:
        transformer = RoiTransformer(
            RoiConfig(
                mode="absolute",
                width=40,
                height=20,
                source_size=(100, 80),
                require_source_size=True,
            ),
            32,
        )
        with self.assertRaises(RoiError):
            transformer.prepare(np.zeros((81, 100, 3), np.uint8))

    def test_repository_unet_config_is_valid(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = load_config(write_unet_config(Path(temp_dir)))
            self.assertEqual(config.model.kind, "unet")
            self.assertEqual(config.model.input_size, 512)
            self.assertEqual(config.view_mode, "axial_endface")

    def test_environment_path_is_expanded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            config_path = write_unet_config(
                directory,
                checkpoint_value="${TEST_CHECKPOINT}",
            )
            checkpoint = directory / "model.pt"
            with patch.dict("os.environ", {"TEST_CHECKPOINT": str(checkpoint)}):
                config = load_config(config_path)
            self.assertEqual(config.model.checkpoint, str(checkpoint.resolve()))

    def test_unresolved_environment_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            config_path = write_unet_config(
                directory,
                checkpoint_value="${MISSING_CHECKPOINT}",
            )
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(ConfigError):
                    load_config(config_path)


if __name__ == "__main__":
    unittest.main()
