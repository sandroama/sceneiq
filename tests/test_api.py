"""FastAPI smoke tests via in-process TestClient."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sceneiq.api.main import app

client = TestClient(app)


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path_factory.mktemp("video") / "smoke.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    for i in range(20):
        frame = np.full((120, 160, 3), (i * 10 % 255, 80, 200), dtype=np.uint8)
        cv2.rectangle(frame, (i, 30), (i + 50, 90), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_health_returns_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_upload_then_ask(synthetic_video: Path):
    with synthetic_video.open("rb") as f:
        r = client.post(
            "/v1/upload",
            files={"file": ("smoke.mp4", f, "video/mp4")},
            data={"stride": "3", "max_frames": "10"},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    video_id = body["video_id"]
    assert body["n_frames"] > 0

    r2 = client.get(
        "/v1/ask",
        params={"video_id": video_id, "question": "Where did the person go?"},
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert "answer" in body2
    assert isinstance(body2["evidence"], list)


def test_scene_summary_shape(synthetic_video: Path):
    """Pin the documented /v1/scene/{id} payload shape (see docs/API.md)."""
    with synthetic_video.open("rb") as f:
        up = client.post(
            "/v1/upload",
            files={"file": ("smoke.mp4", f, "video/mp4")},
            data={"stride": "3", "max_frames": "10"},
        )
    assert up.status_code == 200, up.text
    video_id = up.json()["video_id"]

    r = client.get(f"/v1/scene/{video_id}")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"n_frames", "n_tracks", "n_events", "tracks", "events"}
    assert isinstance(body["tracks"], list) and isinstance(body["events"], list)
    assert len(body["tracks"]) <= 8 and len(body["events"]) <= 20
    assert body["tracks"], "synthetic video should yield at least one track"
    track = body["tracks"][0]
    assert set(track) == {
        "track_id",
        "label",
        "n_observations",
        "first_seen_frame",
        "last_seen_frame",
    }
    if body["events"]:
        event = body["events"][0]
        assert set(event) == {"kind", "track_id", "label", "frame_index", "detail"}
        assert event["kind"] in {"appears", "disappears", "moved"}


def test_ask_evidence_frame_shape(synthetic_video: Path):
    """Pin the documented evidence-frame schema (see docs/API.md)."""
    with synthetic_video.open("rb") as f:
        up = client.post(
            "/v1/upload",
            files={"file": ("smoke.mp4", f, "video/mp4")},
            data={"stride": "3", "max_frames": "10"},
        )
    video_id = up.json()["video_id"]

    r = client.get(
        "/v1/ask",
        params={"video_id": video_id, "question": "Where did the person go?"},
    )
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"video_id", "question", "answer", "confidence", "evidence"}
    assert 0.0 <= body["confidence"] <= 1.0
    for ev in body["evidence"]:
        assert set(ev) == {"frame_index", "track_id", "label", "note"}
        assert isinstance(ev["frame_index"], int)


def test_ask_unknown_video_id_returns_404():
    r = client.get("/v1/ask", params={"video_id": "nope", "question": "?"})
    assert r.status_code == 404


def test_scene_summary_unknown_id_returns_404():
    r = client.get("/v1/scene/nope")
    assert r.status_code == 404
