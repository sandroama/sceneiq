"""Tests for the memory layer (trajectories + change events)."""

from sceneiq.memory.change_detector import detect_changes
from sceneiq.memory.object_track import build_trajectories
from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections


def _make_frames():
    return [
        FrameDetections(
            i,
            i * 33.0,
            [
                Detection(
                    frame_index=i,
                    timestamp_ms=i * 33.0,
                    label="person",
                    confidence=0.9,
                    bbox=BoundingBox(10 + i * 5, 10, 50 + i * 5, 80),
                    track_id=1,
                )
            ],
        )
        for i in range(5)
    ]


def test_build_trajectories_groups_by_track_id():
    frames = _make_frames()
    trajs = build_trajectories(frames)
    assert len(trajs) == 1
    assert trajs[0].track_id == 1
    assert trajs[0].n_observations == 5
    assert trajs[0].first_seen_frame == 0
    assert trajs[0].last_seen_frame == 4


def test_change_detector_flags_appears_and_moved():
    frames = _make_frames()
    trajs = build_trajectories(frames)
    # _make_frames shifts the bbox by 5px per frame → centroid Δ = 5 → use threshold=4
    events = detect_changes(trajs, final_frame_index=4, move_threshold_px=4)
    kinds = {e.kind for e in events}
    assert "appears" in kinds
    assert "moved" in kinds


def test_change_detector_flags_disappears_when_stale():
    frames = _make_frames()
    trajs = build_trajectories(frames)
    events = detect_changes(trajs, final_frame_index=200, stale_threshold=10, move_threshold_px=200)
    assert any(e.kind == "disappears" for e in events)


def test_avg_bbox_returns_int_corners():
    frames = _make_frames()
    trajs = build_trajectories(frames)
    bbox = trajs[0].avg_bbox
    assert bbox is not None
    assert all(isinstance(v, int) for v in (bbox.x1, bbox.y1, bbox.x2, bbox.y2))
