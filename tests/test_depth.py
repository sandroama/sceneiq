"""Tests for the heuristic depth estimator + DepthEstimator interface."""

import numpy as np

from sceneiq.ingestion.video_loader import Frame
from sceneiq.perception.depth_estimator import (
    HeuristicDepthEstimator,
    get_depth_estimator,
)
from sceneiq.perception.schemas import BoundingBox, Detection


def _frame() -> Frame:
    return Frame(frame_index=0, timestamp_ms=0.0, bgr=np.zeros((100, 200, 3), dtype=np.uint8))


def test_heuristic_depth_returns_correct_shape():
    est = HeuristicDepthEstimator()
    depth = est.estimate(_frame())
    assert depth.shape == (100, 200)


def test_per_detection_returns_scalar_per_box():
    est = HeuristicDepthEstimator()
    detections = [
        Detection(
            frame_index=0,
            timestamp_ms=0.0,
            label="person",
            confidence=0.9,
            bbox=BoundingBox(10, 10, 50, 50),
        )
    ]
    rows = est.per_detection(_frame(), detections)
    assert len(rows) == 1
    assert 0.0 <= rows[0].mean_depth <= 1.0


def test_factory_returns_heuristic_by_default():
    est = get_depth_estimator()
    assert isinstance(est, HeuristicDepthEstimator)
