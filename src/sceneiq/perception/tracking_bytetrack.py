"""Deprecated alias — the tracker was never ByteTrack. Use ``sceneiq.perception.greedy_iou``."""

from __future__ import annotations

import warnings

from sceneiq.perception.greedy_iou import GreedyIoUTracker, track_video

warnings.warn(
    "sceneiq.perception.tracking_bytetrack is deprecated; import "
    "sceneiq.perception.greedy_iou.GreedyIoUTracker instead",
    DeprecationWarning,
    stacklevel=2,
)

ByteTracker = GreedyIoUTracker

__all__ = ["ByteTracker", "GreedyIoUTracker", "track_video"]
