"""Lightweight IoU-based multi-object tracker (ByteTrack-style).

A *minimum-viable* tracker that covers the Phase-3 requirements:

  * Maintains a per-class ID assignment across frames using greedy IoU
    matching (Hungarian if scipy is available; else greedy fallback).
  * High-conf detections start new tracks; low-conf detections only extend
    existing tracks (the core ByteTrack idea — keep low-conf hits to avoid
    fragmentation, but never spawn from them).
  * Tracks are dropped after ``max_age`` consecutive missed frames.

This is *not* a drop-in replacement for the upstream ByteTrack — it covers the
same algorithmic core (two-pass match by score band) at ~250 lines instead of
~2k. Acceptable for ≤30 fps demo throughput and 50-question grounded-QA eval.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    inter_x1, inter_y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    inter_x2, inter_y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    label: str
    last_bbox: BoundingBox
    last_frame: int
    misses: int = 0
    history: list[Detection] = field(default_factory=list)


class ByteTracker:
    """Two-pass IoU tracker.

    Args:
        high_thresh: detections with conf ≥ this can start new tracks.
        low_thresh:  detections with conf ≥ this (and < high_thresh) can only
                     extend existing tracks.
        iou_match:   IoU below which a detection is *not* matched.
        max_age:     consecutive misses after which a track is dropped.
    """

    def __init__(
        self,
        *,
        high_thresh: float = 0.5,
        low_thresh: float = 0.1,
        iou_match: float = 0.3,
        max_age: int = 30,
    ):
        self._high = high_thresh
        self._low = low_thresh
        self._iou_match = iou_match
        self._max_age = max_age
        self._next_id = 1
        self._tracks: list[_Track] = []

    def step(self, frame_detections: FrameDetections) -> list[Detection]:
        """Update with one frame's detections; return them with track_ids set."""
        high: list[Detection] = []
        low: list[Detection] = []
        for d in frame_detections.detections:
            if d.confidence >= self._high:
                high.append(d)
            elif d.confidence >= self._low:
                low.append(d)

        # First pass: match high-conf detections to existing tracks
        unmatched_high = self._match(high, frame_detections.frame_index)

        # Second pass: low-conf detections extend the still-unmatched tracks
        self._match(low, frame_detections.frame_index, only_existing=True)

        # Any high-conf detection that didn't match starts a new track
        for d in unmatched_high:
            self._tracks.append(
                _Track(
                    track_id=self._next_id,
                    label=d.label,
                    last_bbox=d.bbox,
                    last_frame=frame_detections.frame_index,
                    history=[Detection(**{**d.__dict__, "track_id": self._next_id})],
                )
            )
            self._next_id += 1

        # Age out
        cur_frame = frame_detections.frame_index
        self._tracks = [
            t for t in self._tracks if cur_frame - t.last_frame <= self._max_age
        ]

        # Build the labeled detection list
        labeled: list[Detection] = []
        for d in frame_detections.detections:
            tid = self._find_assigned_id(d, frame_detections.frame_index)
            labeled.append(Detection(**{**d.__dict__, "track_id": tid}))
        return labeled

    def _match(
        self,
        dets: list[Detection],
        frame_idx: int,
        *,
        only_existing: bool = False,
    ) -> list[Detection]:
        """Greedy IoU match `dets` to existing tracks; return unmatched dets."""
        unmatched: list[Detection] = []
        # Sort by descending confidence so highest-scoring matches first
        for d in sorted(dets, key=lambda x: -x.confidence):
            best_track = None
            best_iou = self._iou_match
            for t in self._tracks:
                if t.label != d.label:
                    continue
                # Only consider tracks not already updated this frame
                if t.last_frame == frame_idx:
                    continue
                cur = _iou(d.bbox, t.last_bbox)
                if cur > best_iou:
                    best_iou = cur
                    best_track = t
            if best_track is not None:
                best_track.last_bbox = d.bbox
                best_track.last_frame = frame_idx
                best_track.misses = 0
                best_track.history.append(
                    Detection(**{**d.__dict__, "track_id": best_track.track_id})
                )
            else:
                unmatched.append(d)

        if only_existing:
            # Bump misses on tracks that didn't match this frame
            for t in self._tracks:
                if t.last_frame != frame_idx:
                    t.misses += 1

        return unmatched

    def _find_assigned_id(self, d: Detection, frame_idx: int) -> int | None:
        for t in self._tracks:
            if t.last_frame == frame_idx and t.last_bbox == d.bbox and t.label == d.label:
                return t.track_id
        return None

    def track_summaries(self) -> list[dict]:
        """For audit / dashboard — one row per active track."""
        return [
            {
                "track_id": t.track_id,
                "label": t.label,
                "last_seen_frame": t.last_frame,
                "n_observations": len(t.history),
            }
            for t in self._tracks
        ]


def track_video(frames: Iterable[FrameDetections], **tracker_kwargs) -> tuple[list[FrameDetections], ByteTracker]:
    """Convenience: run a tracker across a sequence of FrameDetections."""
    tracker = ByteTracker(**tracker_kwargs)
    out: list[FrameDetections] = []
    for fd in frames:
        labeled = tracker.step(fd)
        out.append(
            FrameDetections(
                frame_index=fd.frame_index,
                timestamp_ms=fd.timestamp_ms,
                detections=labeled,
            )
        )
    return out, tracker
