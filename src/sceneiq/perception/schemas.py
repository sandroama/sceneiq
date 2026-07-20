"""Shared schemas for perception modules."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BoundingBox:
    """Pixel-space bounding box."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


@dataclass(frozen=True)
class Detection:
    """A single object detection in a single frame."""

    frame_index: int
    timestamp_ms: float
    label: str
    confidence: float
    bbox: BoundingBox
    track_id: int | None = None  # set by the tracker (Phase 3)


@dataclass
class FrameDetections:
    """All detections in one frame."""

    frame_index: int
    timestamp_ms: float
    detections: list[Detection] = field(default_factory=list)
