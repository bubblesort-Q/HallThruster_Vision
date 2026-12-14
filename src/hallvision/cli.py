from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config
from .diagnosis import DiagnosisError, build_reference_profile
from .environment import environment_report
from .io import SourceError
from .models.base import ModelLoadError
from .pipeline import analyze
from .roi import RoiError


def _default_output(source: str, config_name: str) -> Path:
    text = str(source)
    if text.isdigit():
        stem = f"camera_{text}"
    else:
        stem = Path(text).stem or "source"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("runs") / f"{stamp}_{stem}_{config_name}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hallvision",
        description="Hall thruster vision analysis pipeline",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze", help="Run ROI, segmentation, features, and diagnosis"
    )
    analyze_parser.add_argument("--config", required=True, help="Pipeline JSON config")
    analyze_parser.add_argument(
        "--source",
        default=None,
        help="Video path, image directory, or camera index such as 0",
    )
    analyze_parser.add_argument("--output", default=None, help="Output run directory")
    analyze_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    analyze_parser.add_argument("--stride", type=int, default=None)
    analyze_parser.add_argument("--max-frames", type=int, default=None)
    analyze_parser.add_argument("--preview-scale", type=float, default=None)
    analyze_parser.add_argument("--preview-every", type=int, default=None)
    analyze_parser.add_argument("--mask-every", type=int, default=None)
    analyze_parser.add_argument("--no-video", action="store_true")
    analyze_parser.add_argument("--display", action="store_true")
    analyze_parser.add_argument("--force", action="store_true")

    validate_parser = subparsers.add_parser("validate-config", help="Validate a config")
    validate_parser.add_argument("--config", required=True)

    doctor_parser = subparsers.add_parser(
        "doctor", help="Report runtime environment and optional config status"
    )
    doctor_parser.add_argument("--config", default=None)

    calibrate_parser = subparsers.add_parser(
        "calibrate", help="Build a reference profile from an ON-state feature CSV"
    )
    calibrate_parser.add_argument("--features", required=True)
    calibrate_parser.add_argument("--output", required=True)
    calibrate_parser.add_argument("--config", default=None)
    calibrate_parser.add_argument(
        "--feature",
        action="append",
        default=None,
        help="Reference feature name; repeat for multiple features",
    )
    calibrate_parser.add_argument("--min-samples", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            print(
                json.dumps(
                    environment_report(args.config),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "validate-config":
            config = load_config(args.config)
            payload = {
                "valid": True,
                "name": config.name,
                "view_mode": config.view_mode,
                "model": config.model.kind,
                "checkpoint": config.model.checkpoint,
                "input_size": config.model.input_size,
                "roi": {
                    "mode": config.roi.mode,
                    "x": config.roi.x,
                    "y": config.roi.y,
                    "width": config.roi.width,
                    "height": config.roi.height,
                    "source_size": config.roi.source_size,
                },
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if args.command == "calibrate":
            config = load_config(args.config) if args.config else None
            names = args.feature
            if not names:
                names = (
                    list(config.diagnosis.reference_features)
                    if config
                    else [
                        "ring_area_ratio",
                        "ring_ellipse_major_px",
                        "ring_ellipse_minor_px",
                        "ring_width_px",
                        "ring_mean_intensity",
                        "ring_p99_intensity",
                        "facula_count",
                        "facula_area_ratio",
                    ]
                )
            profile = build_reference_profile(
                features_csv=args.features,
                output_json=args.output,
                feature_names=names,
                min_samples=args.min_samples,
            )
            print(
                json.dumps(
                    {
                        "profile": str(profile.path),
                        "features": len(profile.stats),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        config = load_config(args.config)
        source = args.source or config.sample_source
        if source is None:
            parser.error("--source is required when the config has no sample_source")
        output = Path(args.output) if args.output else _default_output(source, config.name)
        result = analyze(
            config=config,
            source=source,
            output_dir=output,
            device=args.device,
            frame_stride=args.stride,
            max_frames=args.max_frames,
            preview_video=False if args.no_video else None,
            preview_scale=args.preview_scale,
            preview_every=args.preview_every,
            mask_every=args.mask_every,
            display=True if args.display else None,
            force=args.force,
        )
        print(
            json.dumps(
                {
                    "output_dir": str(result.output_dir),
                    "frames": result.frames_processed,
                    "summary": str(result.summary_json),
                    "frames_csv": str(result.frames_csv),
                    "preview_video": (
                        str(result.preview_video) if result.preview_video else None
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except (
        ConfigError,
        DiagnosisError,
        FileExistsError,
        ModelLoadError,
        RoiError,
        SourceError,
        RuntimeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
