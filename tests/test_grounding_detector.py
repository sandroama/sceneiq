"""Tests for the mock open-vocab detector — deterministic, offline."""

import numpy as np

from sceneiq.ingestion.video_loader import Frame
from sceneiq.perception.detection_grounding import MockGroundingDetector


def _frame(h: int = 240, w: int = 320) -> Frame:
    return Frame(frame_index=0, timestamp_ms=0.0, bgr=np.zeros((h, w, 3), dtype=np.uint8))


def test_default_prompt_yields_term_per_class():
    det = MockGroundingDetector()
    fd = det.detect(_frame())
    labels = [d.label for d in fd.detections]
    assert "person" in labels
    assert "backpack" in labels


def test_custom_prompt_only_emits_named_classes():
    det = MockGroundingDetector(prompt="apple. banana.")
    fd = det.detect(_frame())
    labels = sorted({d.label for d in fd.detections})
    assert labels == ["apple", "banana"]


def test_detect_many_preserves_frame_order():
    det = MockGroundingDetector()
    frames = [Frame(frame_index=i, timestamp_ms=i * 33.3, bgr=_frame().bgr) for i in range(5)]
    out = det.detect_many(frames)
    assert [fd.frame_index for fd in out] == [0, 1, 2, 3, 4]
