from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2


IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


class SourceError(RuntimeError):
    """Raised when a video, camera, or image sequence cannot be opened."""


@dataclass(frozen=True)
class FramePacket:
    index: int
    timestamp_s: float
    image: object


class FrameSource:
    metadata: dict[str, object]

    def __iter__(self) -> Iterator[FramePacket]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class OpenCVSource(FrameSource):
    def __init__(self, source: str | int, stride: int = 1):
        self.source = source
        self.stride = max(1, stride)
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise SourceError(f"cannot open video source: {source}")
        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or not fps == fps:
            fps = 30.0
        frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.metadata = {
            "type": "camera" if isinstance(source, int) else "video",
            "path": None if isinstance(source, int) else str(Path(source).resolve()),
            "camera_index": source if isinstance(source, int) else None,
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "frame_stride": self.stride,
        }

    def __iter__(self) -> Iterator[FramePacket]:
        index = 0
        while True:
            if index % self.stride:
                if not self.capture.grab():
                    break
                index += 1
                continue
            ok, image = self.capture.read()
            if not ok or image is None:
                break
            yield FramePacket(
                index=index,
                timestamp_s=index / float(self.metadata["fps"]),
                image=image,
            )
            index += 1

    def close(self) -> None:
        self.capture.release()


class ImageDirectorySource(FrameSource):
    def __init__(self, directory: str | Path, stride: int = 1, fps: float = 10.0):
        self.directory = Path(directory).resolve()
        if not self.directory.is_dir():
            raise SourceError(f"image directory does not exist: {self.directory}")
        self.files = sorted(
            path
            for path in self.directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not self.files:
            raise SourceError(f"no image files found in: {self.directory}")
        self.stride = max(1, stride)
        probe = cv2.imread(str(self.files[0]), cv2.IMREAD_COLOR)
        if probe is None:
            raise SourceError(f"cannot read first image: {self.files[0]}")
        height, width = probe.shape[:2]
        self.metadata = {
            "type": "image_sequence",
            "path": str(self.directory),
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": len(self.files),
            "frame_stride": self.stride,
        }

    def __iter__(self) -> Iterator[FramePacket]:
        for index in range(0, len(self.files), self.stride):
            image = cv2.imread(str(self.files[index]), cv2.IMREAD_COLOR)
            if image is None:
                raise SourceError(f"cannot read image: {self.files[index]}")
            yield FramePacket(
                index=index,
                timestamp_s=index / float(self.metadata["fps"]),
                image=image,
            )


def open_source(source: str | int, stride: int = 1, directory_fps: float = 10.0) -> FrameSource:
    if isinstance(source, int):
        return OpenCVSource(source, stride=stride)
    source_text = str(source).strip()
    if source_text.isdigit():
        return OpenCVSource(int(source_text), stride=stride)
    path = Path(source_text).expanduser()
    if path.is_dir():
        return ImageDirectorySource(path, stride=stride, fps=directory_fps)
    if not path.is_file():
        raise SourceError(f"source does not exist: {path}")
    return OpenCVSource(str(path.resolve()), stride=stride)
