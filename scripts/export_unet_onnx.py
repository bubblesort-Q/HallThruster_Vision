#!/usr/bin/env python3
"""Export the U-Net probability model to ONNX.

The exported graph receives a normalized float32 NCHW tensor and returns two
probability maps. Image resizing and normalization remain in the deployment
preprocessing adapter.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from hallvision.models.unet import UNet2, _load_checkpoint


class ProbabilityUNet(nn.Module):
    def __init__(self, network: UNet2):
        super().__init__()
        self.network = network

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ring, facula = self.network(image)
        return torch.sigmoid(ring), torch.sigmoid(facula)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = _load_checkpoint(checkpoint, torch.device("cpu"))
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    network = UNet2()
    network.load_state_dict(state)
    model = ProbabilityUNet(network).eval()
    sample = torch.zeros(1, 3, args.input_size, args.input_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        sample,
        output,
        input_names=["image"],
        output_names=["ring_probability", "facula_probability"],
        opset_version=args.opset,
        dynamic_axes={
            "image": {0: "batch"},
            "ring_probability": {0: "batch"},
            "facula_probability": {0: "batch"},
        },
    )
    print(f"exported: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
