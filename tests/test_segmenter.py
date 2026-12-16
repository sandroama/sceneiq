"""Tests for the MockSegmenter (Phase-2 wiring)."""

import numpy as np

from sceneiq.ingestion.video_loader import Frame
from sceneiq.perception.schemas import BoundingBox, Detection
from sceneiq.perception.segmentation_sam2 import MockSegmenter


def _frame() -> Frame:
    return Frame(
        frame_index=0,
        timestamp_ms=0.0,
        bgr=np.zeros((120, 160, 3), dtype=np.uint8),
    )


def test_mock_segmenter_returns_one_mask_per_detection():
    seg = MockSegmenter()
    dets = [
        Detection(
            frame_index=0,
            timestamp_ms=0.0,
            label="person",
            confidence=0.9,
            bbox=BoundingBox(10, 10, 50, 80),
        ),
        Detection(
            frame_index=0,
            timestamp_ms=0.0,
            label="bag",
            confidence=0.7,
            bbox=BoundingBox(60, 30, 100, 90),
        ),
    ]
    out = seg.segment(_frame(), dets)
    assert len(out) == 2
    for md in out:
        assert md.mask.shape == (120, 160)


def test_mock_segmenter_clamps_out_of_bounds_bbox():
    seg = MockSegmenter()
    dets = [
        Detection(
            frame_index=0,
            timestamp_ms=0.0,
            label="x",
            confidence=0.9,
            bbox=BoundingBox(-10, -10, 1000, 1000),
        )
    ]
    out = seg.segment(_frame(), dets)
    # The mask is the full frame and is non-zero in the clamped region
    assert (out[0].mask == 255).any()
