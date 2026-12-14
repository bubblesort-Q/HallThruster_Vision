from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import PipelineConfig
from .diagnosis import diagnose, load_reference_profile
from .features import FEATURE_NAMES, extract_features
from .io import open_source
from .models import build_model
from .roi import RoiTransformer
from .visualize import render_preview


@dataclass(frozen=True)
class AnalysisResult:
    output_dir: Path
    frames_csv: Path
    frames_jsonl: Path
    summary_json: Path
    preview_video: Path | None
    frames_processed: int


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _prepare_output_dir(path: str | Path, force: bool) -> Path:
    output = Path(path).expanduser().resolve()
    if output.exists() and any(output.iterdir()) and not force:
        raise FileExistsError(
            f"output directory is not empty: {output}; choose another path or pass --force"
        )
    output.mkdir(parents=True, exist_ok=True)
    return output


def _summarize_features(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    names = set(FEATURE_NAMES) | {"ring_solidity"}
    for name in sorted(names):
        values = []
        for row in rows:
            value = row.get(name)
            if value is None or value == "":
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                values.append(number)
        if values:
            array = np.asarray(values, np.float64)
            summary[name] = {
                "count": int(array.size),
                "mean": float(array.mean()),
                "min": float(array.min()),
                "p05": float(np.percentile(array, 5)),
                "p50": float(np.percentile(array, 50)),
                "p95": float(np.percentile(array, 95)),
                "max": float(array.max()),
            }
    return summary


def analyze(
    config: PipelineConfig,
    source: str | int,
    output_dir: str | Path,
    device: str | None = None,
    frame_stride: int | None = None,
    max_frames: int | None = None,
    preview_video: bool | None = None,
    preview_scale: float | None = None,
    preview_every: int | None = None,
    mask_every: int | None = None,
    display: bool | None = None,
    force: bool = False,
) -> AnalysisResult:
    output = _prepare_output_dir(output_dir, force=force)
    stride = frame_stride or config.runtime.frame_stride
    limit = config.runtime.max_frames if max_frames is None else max_frames
    write_video = (
        config.runtime.preview_video if preview_video is None else preview_video
    )
    scale = config.runtime.preview_scale if preview_scale is None else preview_scale
    save_every = (
        config.runtime.preview_every if preview_every is None else preview_every
    )
    save_mask_every = config.runtime.mask_every if mask_every is None else mask_every
    show = config.runtime.display if display is None else display
    selected_device = (device or config.model.device).lower()

    model = build_model(
        kind=config.model.kind,
        checkpoint=config.model.checkpoint,
        device=selected_device,
        input_size=config.model.input_size,
        repo_path=config.model.repo_path,
        pretrain_path=config.model.pretrain_path,
    )
    model.warmup()
    transformer = RoiTransformer(config.roi, model.input_size)
    reference = load_reference_profile(config.diagnosis.reference_profile)
    frame_source = open_source(source, stride=stride)
    preview_dir = output / "previews"
    preview_dir.mkdir(exist_ok=True)
    mask_dir = output / "masks"
    mask_dir.mkdir(exist_ok=True)
    frames_csv = output / "frames.csv"
    frames_jsonl = output / "frames.jsonl"
    summary_json = output / "summary.json"
    preview_video_path = output / "preview.mp4"

    base_fields = [
        "frame_index",
        "timestamp_s",
        "operating_state",
        "diagnostic_state",
        "flags",
        "max_reference_z",
        "inference_ms",
        "total_ms",
    ]
    fields = base_fields + list(FEATURE_NAMES)
    rows: list[dict[str, Any]] = []
    writer = None
    processing_start = time.perf_counter()
    first_timestamp: float | None = None
    last_timestamp: float | None = None
    video_writer = None
    warnings: list[str] = []

    with frames_csv.open("w", encoding="utf-8-sig", newline="") as csv_handle, frames_jsonl.open(
        "w", encoding="utf-8"
    ) as jsonl_handle:
        csv_writer = csv.DictWriter(csv_handle, fieldnames=fields, extrasaction="ignore")
        csv_writer.writeheader()
        try:
            for processed, packet in enumerate(frame_source):
                if limit is not None and processed >= limit:
                    break
                if first_timestamp is None:
                    first_timestamp = packet.timestamp_s
                last_timestamp = packet.timestamp_s
                frame_start = time.perf_counter()
                prepared = transformer.prepare(packet.image)
                inference_start = time.perf_counter()
                model_output = model.predict(prepared.model_image)
                inference_ms = (time.perf_counter() - inference_start) * 1000.0
                feature_result = extract_features(
                    prepared=prepared,
                    output=model_output,
                    config=config.features,
                    ring_threshold=config.model.ring_threshold,
                    facula_threshold=config.model.facula_threshold,
                )
                diagnosis = diagnose(
                    feature_result.values, config.diagnosis, reference
                )
                scores = diagnosis.get("reference_scores", {})
                max_score = max(scores.values()) if scores else None
                total_ms = (time.perf_counter() - frame_start) * 1000.0
                flags = diagnosis.get("flags", [])
                row: dict[str, Any] = {
                    "frame_index": packet.index,
                    "timestamp_s": round(packet.timestamp_s, 6),
                    "operating_state": diagnosis["operating_state"],
                    "diagnostic_state": diagnosis["diagnostic_state"],
                    "flags": ";".join(flags),
                    "max_reference_z": (
                        round(float(max_score), 6) if max_score is not None else None
                    ),
                    "inference_ms": round(inference_ms, 3),
                    "total_ms": round(total_ms, 3),
                }
                for name, value in feature_result.values.items():
                    row[name] = round(float(value), 6) if isinstance(value, float) else value
                rows.append(row)
                csv_writer.writerow(row)
                csv_handle.flush()
                json_record = {
                    **row,
                    "reference_scores": {
                        name: round(float(score), 6)
                        for name, score in scores.items()
                    },
                }
                jsonl_handle.write(json.dumps(_json_safe(json_record), ensure_ascii=False) + "\n")
                jsonl_handle.flush()

                preview = render_preview(
                    frame=packet.image,
                    prepared=prepared,
                    features=feature_result,
                    diagnosis=diagnosis,
                    transformer=transformer,
                    inference_ms=inference_ms,
                    preview_scale=scale,
                )
                if save_every > 0 and processed % save_every == 0:
                    cv2.imwrite(
                        str(preview_dir / f"frame_{packet.index:08d}.jpg"),
                        preview,
                        [cv2.IMWRITE_JPEG_QUALITY, 90],
                    )
                if save_mask_every > 0 and processed % save_mask_every == 0:
                    semantic = np.zeros(feature_result.ring_mask.shape, np.uint8)
                    semantic[feature_result.ring_mask.astype(bool)] = 1
                    semantic[feature_result.facula_mask.astype(bool)] = 2
                    cv2.imwrite(
                        str(mask_dir / f"semantic_{packet.index:08d}.png"),
                        semantic,
                    )
                    left, top, width, height = feature_result.content_rect
                    ring_probability = model_output.ring_probability[
                        top : top + height, left : left + width
                    ]
                    facula_probability = model_output.facula_probability[
                        top : top + height, left : left + width
                    ]
                    cv2.imwrite(
                        str(mask_dir / f"ring_probability_{packet.index:08d}.png"),
                        np.clip(ring_probability * 255.0, 0, 255).astype(np.uint8),
                    )
                    cv2.imwrite(
                        str(mask_dir / f"facula_probability_{packet.index:08d}.png"),
                        np.clip(facula_probability * 255.0, 0, 255).astype(np.uint8),
                    )
                if write_video:
                    if video_writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        output_fps = config.runtime.output_fps or (
                            float(frame_source.metadata["fps"]) / stride
                        )
                        video_writer = cv2.VideoWriter(
                            str(preview_video_path),
                            fourcc,
                            max(float(output_fps), 0.1),
                            (preview.shape[1], preview.shape[0]),
                        )
                        if not video_writer.isOpened():
                            warnings.append("OpenCV could not open the preview video writer")
                            video_writer = None
                    if video_writer is not None:
                        video_writer.write(preview)
                if show:
                    cv2.imshow("HallVision", preview)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                if processed and processed % 50 == 0:
                    print(
                        f"processed={processed} frame={packet.index} "
                        f"state={diagnosis['operating_state']} "
                        f"infer={inference_ms:.1f}ms"
                    )
        finally:
            frame_source.close()
            if video_writer is not None:
                video_writer.release()
            if show:
                cv2.destroyAllWindows()

    if not rows:
        raise RuntimeError("the source produced no analyzable frames")

    processing_seconds = time.perf_counter() - processing_start
    operation_counts = Counter(row["operating_state"] for row in rows)
    diagnostic_counts = Counter(row["diagnostic_state"] for row in rows)
    latency_values = np.asarray([float(row["inference_ms"]) for row in rows])
    summary = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "name": config.name,
            "path": str(config.path),
            "view_mode": config.view_mode,
            "roi": {
                "mode": config.roi.mode,
                "x": config.roi.x,
                "y": config.roi.y,
                "width": config.roi.width,
                "height": config.roi.height,
                "resize_mode": config.roi.resize_mode,
            },
        },
        "model": model.description(),
        "source": {
            **frame_source.metadata,
            "requested_path": None if isinstance(source, int) else str(source),
        },
        "frames_processed": len(rows),
        "first_timestamp_s": first_timestamp,
        "last_timestamp_s": last_timestamp,
        "processing_seconds": processing_seconds,
        "throughput_fps": len(rows) / max(processing_seconds, 1e-9),
        "inference_latency_ms": {
            "mean": float(latency_values.mean()),
            "p50": float(np.percentile(latency_values, 50)),
            "p95": float(np.percentile(latency_values, 95)),
            "max": float(latency_values.max()),
        },
        "operating_state_counts": dict(operation_counts),
        "diagnostic_state_counts": dict(diagnostic_counts),
        "feature_summary": _summarize_features(rows),
        "warnings": warnings,
        "outputs": {
            "frames_csv": str(frames_csv),
            "frames_jsonl": str(frames_jsonl),
            "previews": str(preview_dir),
            "masks": str(mask_dir),
            "preview_video": (
                str(preview_video_path)
                if video_writer is not None or preview_video_path.exists()
                else None
            ),
        },
    }
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(summary), handle, ensure_ascii=False, indent=2)
    return AnalysisResult(
        output_dir=output,
        frames_csv=frames_csv,
        frames_jsonl=frames_jsonl,
        summary_json=summary_json,
        preview_video=preview_video_path if preview_video_path.exists() else None,
        frames_processed=len(rows),
    )
