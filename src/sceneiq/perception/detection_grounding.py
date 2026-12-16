"""Open-vocabulary detector wrapper.

GroundingDINO is GPU-heavy and its public weights are ~700 MB, so the
dashboard / smoke / tests run on ``MockGroundingDetector`` — a deterministic,
offline implementation of the open-vocab ``detect`` interface. The mock is
*not* pixel-grounded; it exists so the downstream pipeline sees the same shape
of data a real detector would produce.

A real GroundingDINO backend is a documented future drop-in (mirroring how
``SAM2Segmenter``, ``DepthAnythingV2Estimator`` and ``Qwen2VLReasoner`` are
framed in their modules): it only needs to expose the same ``detect`` /
``detect_many`` methods, after which no other part of the pipeline changes.
That GPU path has not been run — see NEXT_STEPS.md.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from sceneiq.ingestion.video_loader import Frame
from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections

_DEFAULT_PROMPT = "person. backpack. bag. box. car. truck. forklift."


class MockGroundingDetector:
    """Deterministic open-vocab mock — produces a synthetic detection per term.

    Used for offline tests + the smoke pipeline. The detection bboxes are not
    grounded in pixels (they are tiled across the frame); accuracy is *not*
    the point. The point is that the pipeline downstream sees the same shape
    of data it would from the real detector.
    """

    def __init__(self, prompt: str = _DEFAULT_PROMPT, conf: float = 0.72):
        # 0.72 sits comfortably above the default GreedyIoUTracker.high_thresh (0.5)
        # so the smoke pipeline produces tracks. Real detectors will produce a
        # mix of high/low conf detections — that's where the two-pass match
        # in the tracker pays off.
        self._terms = [t.strip().rstrip(".") for t in prompt.split(".") if t.strip()]
        self._conf = conf

    def detect(self, frame: Frame) -> FrameDetections:
        h, w = (240, 320) if frame.bgr is None else frame.bgr.shape[:2]
        n = max(1, len(self._terms))
        cell_w = max(8, w // n)
        detections: list[Detection] = []
        for i, term in enumerate(self._terms):
            x1 = i * cell_w
            x2 = min(w - 1, x1 + cell_w - 4)
            y1 = max(0, h // 4)
            y2 = min(h - 1, h * 3 // 4)
            detections.append(
                Detection(
                    frame_index=frame.frame_index,
                    timestamp_ms=frame.timestamp_ms,
                    label=term,
                    confidence=self._conf,
                    bbox=BoundingBox(x1, y1, x2, y2),
                )
            )
        return FrameDetections(
            frame_index=frame.frame_index,
            timestamp_ms=frame.timestamp_ms,
            detections=detections,
        )

    def detect_many(self, frames: Iterable[Frame]) -> list[FrameDetections]:
        return [self.detect(f) for f in frames]

    @staticmethod
    def parse_prompt(prompt: str) -> list[str]:
        return [t.strip() for t in re.split(r"[.,;]", prompt) if t.strip()]
