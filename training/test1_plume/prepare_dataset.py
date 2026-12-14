#!/usr/bin/env python3
"""Merge reviewed test1 plume annotations into a self-contained dataset."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path


LABEL_MAP = {
    "plume": "plume",
    "bright_core": "plume",
    "cathode": "cathode",
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manual",
        type=Path,
        default=Path(
            os.environ.get(
                "HALLVISION_TEST1_MANUAL_ANNOTATIONS",
                root
                / "data"
                / "annotations"
                / "test1_plume"
                / "images",
            )
        ),
    )
    parser.add_argument(
        "--reviewed-proposals",
        type=Path,
        default=Path(
            os.environ.get(
                "HALLVISION_TEST1_REVIEWED_ANNOTATIONS",
                root
                / "data"
                / "annotations"
                / "test1_plume"
                / "ai_proposals"
                / "trained_unet_round1"
                / "images",
            )
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "data" / "processed" / "test1_plume",
    )
    return parser.parse_args()


def split_for_frame(frame_id: int) -> str:
    if 238 <= frame_id <= 242:
        return "ignore"
    if 27 <= frame_id <= 43 or frame_id == 251:
        return "test"
    if 198 <= frame_id <= 236 or frame_id in (249, 250):
        return "val"
    return "train"


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        if destination.exists():
            destination.unlink()
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> int:
    args = parse_args()
    manual_dir = args.manual.resolve()
    proposal_dir = args.reviewed_proposals.resolve()
    output = args.output.resolve()
    images_out = output / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    manual_json = {
        int(path.stem.split("_")[-1]): path
        for path in manual_dir.glob("frame_*.json")
    }
    proposal_json = {
        int(path.stem.split("_")[-1]): path
        for path in proposal_dir.glob("frame_*.json")
    }
    available_ids = sorted(set(manual_json) | set(proposal_json))
    if not available_ids:
        raise SystemExit("No annotations found.")

    rows = []
    label_counts = Counter()
    split_counts = Counter()
    source_counts = Counter()
    empty_frames = []

    for frame_id in range(max(available_ids) + 1):
        image_source = manual_dir / f"frame_{frame_id:06d}.png"
        if not image_source.exists():
            image_source = proposal_dir / f"frame_{frame_id:06d}.png"
        json_source = manual_json.get(frame_id) or proposal_json.get(frame_id)
        if not image_source.exists() or json_source is None:
            raise SystemExit(
                f"Missing image or annotation for frame {frame_id:06d}"
            )

        data = json.loads(json_source.read_text(encoding="utf-8"))
        normalized_shapes = []
        frame_labels = Counter()
        for shape in data.get("shapes", []):
            original_label = str(shape.get("label", ""))
            mapped_label = LABEL_MAP.get(original_label)
            if mapped_label is None:
                continue
            normalized = dict(shape)
            normalized["label"] = mapped_label
            attributes = dict(normalized.get("attributes") or {})
            attributes["original_label"] = original_label
            normalized["attributes"] = attributes
            normalized_shapes.append(normalized)
            frame_labels[mapped_label] += 1
            label_counts[mapped_label] += 1

        data["shapes"] = normalized_shapes
        data["description"] = (
            "test1 side-view plume dataset; bright_core normalized to plume"
        )
        if not normalized_shapes:
            empty_frames.append(frame_id)

        image_destination = images_out / image_source.name
        json_destination = images_out / f"frame_{frame_id:06d}.json"
        copy_file(image_source, image_destination)
        json_destination.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        split = split_for_frame(frame_id)
        valid = bool(normalized_shapes) and split != "ignore"
        if not normalized_shapes:
            split = "ignore"
        split_counts[split] += 1
        source = "manual" if frame_id in manual_json else "reviewed_proposal"
        source_counts[source] += 1
        rows.append(
            {
                "frame_id": frame_id,
                "filename": image_source.name,
                "split": split,
                "valid": str(valid).lower(),
                "plume": int(frame_labels["plume"] > 0),
                "cathode": int(frame_labels["cathode"] > 0),
                "source": source,
                "original_labels": "|".join(sorted(frame_labels)),
            }
        )

    manifest_path = output / "split_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "frames": len(rows),
        "label_shapes": dict(label_counts),
        "split_counts": dict(split_counts),
        "source_counts": dict(source_counts),
        "empty_frames": empty_frames,
        "normalization": LABEL_MAP,
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"dataset: {images_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
