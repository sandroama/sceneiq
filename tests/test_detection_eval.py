"""Detection evaluation harness tests."""

from sceneiq.evaluation.detection_eval import (
    GroundTruthBox,
    evaluate_detections,
    iou,
    summary_table,
)
from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections


def test_iou_perfect_overlap():
    a = BoundingBox(0, 0, 10, 10)
    b = BoundingBox(0, 0, 10, 10)
    assert iou(a, b) == 1.0


def test_iou_no_overlap():
    a = BoundingBox(0, 0, 5, 5)
    b = BoundingBox(50, 50, 60, 60)
    assert iou(a, b) == 0.0


def test_iou_partial_overlap_in_range():
    a = BoundingBox(0, 0, 10, 10)
    b = BoundingBox(5, 5, 15, 15)
    assert 0.0 < iou(a, b) < 1.0


def _make_pred(frame_idx: int, label: str, bbox: BoundingBox, conf: float = 0.9) -> Detection:
    return Detection(
        frame_index=frame_idx, timestamp_ms=0.0, label=label, confidence=conf, bbox=bbox
    )


def test_evaluate_detections_perfect_match():
    bbox = BoundingBox(0, 0, 10, 10)
    preds = [
        FrameDetections(
            frame_index=0,
            timestamp_ms=0.0,
            detections=[_make_pred(0, "person", bbox)],
        )
    ]
    gold = [GroundTruthBox(frame_index=0, label="person", bbox=bbox)]
    metrics = evaluate_detections(preds, gold, iou_threshold=0.5)
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.iou_mean == 1.0


def test_evaluate_detections_label_mismatch_is_fp_fn():
    bbox = BoundingBox(0, 0, 10, 10)
    preds = [
        FrameDetections(
            frame_index=0,
            timestamp_ms=0.0,
            detections=[_make_pred(0, "car", bbox)],
        )
    ]
    gold = [GroundTruthBox(frame_index=0, label="person", bbox=bbox)]
    metrics = evaluate_detections(preds, gold, iou_threshold=0.5)
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0


def test_summary_table_includes_f1():
    metrics = evaluate_detections([], [], iou_threshold=0.5)
    s = summary_table(metrics)
    assert "F1" in s
