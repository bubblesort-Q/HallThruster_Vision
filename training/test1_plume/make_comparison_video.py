#!/usr/bin/env python3
"""Render a U-Net versus frozen-DINOv2 comparison video for test1.mp4."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hallvision.models.dinov2 import DinoSeg  # noqa: E402
from hallvision.models.unet import UNet2  # noqa: E402


MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)
STD = np.asarray([0.229, 0.224, 0.225], np.float32)
PANEL_W = 480
PANEL_H = 272
HEADER = 50
REPEAT = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "test1.mp4",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=PROJECT_ROOT / "models" / "test1_plume",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "outputs"
            / "test1_plume"
            / "unet_vs_dinov2_test1.mp4"
        ),
    )
    parser.add_argument("--samples", type=int, default=252)
    parser.add_argument(
        "--dinov2-repo",
        type=Path,
        default=Path(
            os.environ.get(
                "HALLVISION_DINOV2_REPO",
                PROJECT_ROOT / "models" / "upstream" / "dinov2",
            )
        ),
    )
    parser.add_argument(
        "--dinov2-weights",
        type=Path,
        default=Path(
            os.environ.get(
                "HALLVISION_DINOV2_PRETRAIN",
                PROJECT_ROOT
                / "models"
                / "pretrained"
                / "dinov2_vits14_pretrain.pth",
            )
        ),
    )
    return parser.parse_args()


def load_unet(path: Path, device: torch.device) -> tuple[UNet2, tuple[float, float]]:
    payload = torch.load(path, map_location=device, weights_only=True)
    model = UNet2()
    model.load_state_dict(payload["model"])
    thresholds = tuple(float(value) for value in payload["thresholds"])
    return model.to(device).eval(), thresholds


def load_dino(
    path: Path,
    repo: Path,
    weights: Path,
    device: torch.device,
) -> tuple[DinoSeg, tuple[float, float]]:
    payload = torch.load(path, map_location=device, weights_only=True)
    model = DinoSeg(repo, weights, input_size=518)
    model.load_state_dict(payload["decoder"], strict=False)
    thresholds = tuple(float(value) for value in payload["thresholds"])
    return model.to(device).eval(), thresholds


def infer_unet(
    model: UNet2,
    frame: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    resized = cv2.resize(
        frame, (512, 512), interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0
    resized = (resized - resized.mean()) / (resized.std() + 1e-6)
    tensor = torch.from_numpy(
        np.ascontiguousarray(resized.transpose(2, 0, 1))
    )[None].to(device)
    with torch.inference_mode(), torch.amp.autocast(
        "cuda", enabled=device.type == "cuda"
    ):
        plume_logits, cathode_logits = model(tensor)
        probability = torch.stack(
            [
                torch.sigmoid(plume_logits)[0, 0],
                torch.sigmoid(cathode_logits)[0, 0],
            ]
        ).float().cpu().numpy()
    return probability


def infer_dino(
    model: DinoSeg,
    frame: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    resized = cv2.resize(
        frame, (518, 518), interpolation=cv2.INTER_AREA
    )
    resized = (
        cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        / 255.0
        - MEAN
    ) / STD
    tensor = torch.from_numpy(
        np.ascontiguousarray(resized.transpose(2, 0, 1))
    )[None].to(device)
    with torch.inference_mode(), torch.amp.autocast(
        "cuda", enabled=device.type == "cuda"
    ):
        plume_logits, cathode_logits = model(tensor)
        probability = torch.stack(
            [
                torch.sigmoid(plume_logits)[0, 0],
                torch.sigmoid(cathode_logits)[0, 0],
            ]
        ).float().cpu().numpy()
    return probability


def overlay(
    frame: np.ndarray,
    probability: np.ndarray,
    thresholds: tuple[float, float],
    plume_color: tuple[int, int, int],
    cathode_color: tuple[int, int, int],
) -> np.ndarray:
    base = cv2.resize(
        frame, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA
    )
    output = base.copy()
    for channel in range(2):
        probability_map = cv2.resize(
            probability[channel],
            (PANEL_W, PANEL_H),
            interpolation=cv2.INTER_LINEAR,
        )
        mask = (
            probability_map >= thresholds[channel]
        ).astype(np.uint8)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        color = plume_color if channel == 0 else cathode_color
        layer = np.zeros_like(output)
        layer[mask.astype(bool)] = color
        output = cv2.addWeighted(output, 0.68, layer, 0.32, 0)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(output, contours, -1, color, 2, cv2.LINE_AA)
    return output


def header(timestamp: float) -> np.ndarray:
    canvas = np.zeros((HEADER, PANEL_W * 2, 3), np.uint8)
    cv2.putText(
        canvas,
        "U-Net",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "plume blue / cathode green",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (190, 190, 190),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "DINOv2",
        (PANEL_W + 10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "plume orange / cathode yellow",
        (PANEL_W + 10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (190, 190, 190),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"test1  t={timestamp:.1f}s",
        (PANEL_W * 2 - 180, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    unet, unet_thresholds = load_unet(
        args.models / "unet" / "model_best.pt", device
    )
    dino, dino_thresholds = load_dino(
        args.models / "dinov2" / "model_best.pt",
        args.dinov2_repo,
        args.dinov2_weights,
        device,
    )
    print(
        f"thresholds U-Net={unet_thresholds} DINOv2={dino_thresholds}",
        flush=True,
    )

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 29.97
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // max(args.samples, 1))
    sampled_indices = list(
        range(0, min(total_frames, step * args.samples), step)
    )
    output_fps = max(0.1, source_fps / step * REPEAT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (PANEL_W * 2, PANEL_H + HEADER),
    )
    if not writer.isOpened():
        raise SystemExit(f"Could not create video: {args.output}")
    print(
        f"source fps={source_fps:.3f} total={total_frames} "
        f"step={step} samples={len(sampled_indices)} "
        f"output_fps={output_fps:.3f}",
        flush=True,
    )

    started = time.time()
    written = 0
    for order, source_index in enumerate(sampled_indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, source_index)
        ok, frame = capture.read()
        if not ok:
            break
        unet_probability = infer_unet(unet, frame, device)
        dino_probability = infer_dino(dino, frame, device)
        left = overlay(
            frame,
            unet_probability,
            unet_thresholds,
            (255, 80, 0),
            (0, 255, 0),
        )
        right = overlay(
            frame,
            dino_probability,
            dino_thresholds,
            (0, 128, 255),
            (0, 255, 255),
        )
        canvas = np.vstack(
            [
                header(source_index / source_fps),
                np.hstack([left, right]),
            ]
        )
        for _ in range(REPEAT):
            writer.write(canvas)
            written += 1
        if (order + 1) % 10 == 0 or order + 1 == len(sampled_indices):
            elapsed = time.time() - started
            print(
                f"samples {order + 1}/{len(sampled_indices)} "
                f"video_frames={written} elapsed={elapsed:.1f}s",
                flush=True,
            )

    capture.release()
    writer.release()
    result = {
        "video": str(args.video),
        "output": str(args.output),
        "source_fps": source_fps,
        "source_frames": total_frames,
        "sample_step": step,
        "samples_processed": order + 1 if sampled_indices else 0,
        "video_frames": written,
        "output_fps": output_fps,
        "unet_thresholds": unet_thresholds,
        "dinov2_thresholds": dino_thresholds,
    }
    (args.output.parent / "video_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
