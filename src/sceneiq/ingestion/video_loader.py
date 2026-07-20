"""Video → frame iterator.

Phase 1 task: deterministic, configurable frame sampling so every later module
sees the same frames given the same config (essential for reproducible eval).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Frame:
    """A single sampled frame from a video."""

    frame_index: int          # original index in the source video
    timestamp_ms: float        # presentation timestamp
    bgr: object               # numpy.ndarray (HxWx3, uint8). Type-erased to keep this file numpy-free at import time.


def iter_frames(
    video_path: Path | str,
    *,
    stride: int = 10,
    max_frames: int | None = None,
    resize_height: int | None = None,
) -> Iterator[Frame]:
    """Yield frames from a video file.

    Args:
        video_path: path to a video file readable by OpenCV
        stride: yield every Nth frame
        max_frames: cap the number of frames yielded (after stride)
        resize_height: if given, resize so frame height = this value (preserves aspect)

    Yields:
        Frame instances in chronological order.
    """
    try:
        import cv2  # local import keeps `import sceneiq` cheap
    except ImportError as e:
        raise ImportError("opencv-python is required for video ingestion.") from e

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(path)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    yielded = 0
    idx = -1
    try:
        while True:
            idx += 1
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride != 0:
                continue
            if resize_height and resize_height > 0:
                h, w = bgr.shape[:2]
                if h != resize_height:
                    new_w = int(round(w * (resize_height / h)))
                    bgr = cv2.resize(bgr, (new_w, resize_height), interpolation=cv2.INTER_AREA)
            timestamp_ms = (idx / fps) * 1000.0
            yield Frame(frame_index=idx, timestamp_ms=timestamp_ms, bgr=bgr)
            yielded += 1
            if max_frames and yielded >= max_frames:
                break
    finally:
        cap.release()
