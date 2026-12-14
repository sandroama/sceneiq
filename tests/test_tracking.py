"""GreedyIoUTracker tests."""

from sceneiq.perception.greedy_iou import GreedyIoUTracker, track_video
from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections


def _det(frame_idx: int, label: str, bbox: BoundingBox, conf: float = 0.9) -> Detection:
    return Detection(
        frame_index=frame_idx, timestamp_ms=0.0, label=label, confidence=conf, bbox=bbox
    )


def test_tracker_assigns_ids_consistently():
    """Two adjacent frames with overlapping boxes → same track id."""
    fd0 = FrameDetections(0, 0.0, [_det(0, "person", BoundingBox(10, 10, 50, 80))])
    fd1 = FrameDetections(1, 33.0, [_det(1, "person", BoundingBox(15, 12, 55, 82))])
    out, tracker = track_video([fd0, fd1], iou_match=0.3)
    ids_seen = {d.track_id for fd in out for d in fd.detections}
    assert len(ids_seen) == 1


def test_tracker_distinct_objects_get_distinct_ids():
    fd0 = FrameDetections(
        0,
        0.0,
        [
            _det(0, "person", BoundingBox(10, 10, 50, 80)),
            _det(0, "backpack", BoundingBox(200, 200, 250, 240)),
        ],
    )
    out, tracker = track_video([fd0])
    ids = {d.track_id for d in out[0].detections}
    assert len(ids) == 2


def test_tracker_low_conf_only_extends_existing():
    """High-conf detection on frame 0 starts a track; low-conf on frame 1 extends it."""
    fd0 = FrameDetections(0, 0.0, [_det(0, "person", BoundingBox(10, 10, 50, 80), conf=0.9)])
    fd1 = FrameDetections(
        1,
        33.0,
        [_det(1, "person", BoundingBox(11, 11, 51, 81), conf=0.2)],
    )
    out, tracker = track_video([fd0, fd1], high_thresh=0.5, low_thresh=0.1, iou_match=0.3)
    assert out[0].detections[0].track_id is not None
    assert out[1].detections[0].track_id == out[0].detections[0].track_id


def test_tracker_track_summaries_shape():
    tracker = GreedyIoUTracker()
    tracker.step(FrameDetections(0, 0.0, [_det(0, "person", BoundingBox(10, 10, 50, 80))]))
    summaries = tracker.track_summaries()
    assert summaries
    assert summaries[0]["label"] == "person"


def test_expired_track_cannot_match_after_frame_gap():
    box = BoundingBox(10, 10, 50, 80)
    tracker = GreedyIoUTracker(max_age=2)

    def observe(i):
        return tracker.step(FrameDetections(i, i * 33.0, [_det(i, "person", box)]))[0].track_id

    first = observe(0)
    assert observe(2) == first
    assert observe(5) != first
