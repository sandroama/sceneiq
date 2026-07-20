"""Test video loader on a synthetic in-memory video. No network."""

from pathlib import Path

import pytest


def _make_synthetic(path: Path, n_frames: int = 12) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    for i in range(n_frames):
        frame = np.full((120, 160, 3), (i * 10 % 255, 50, 200), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_iter_frames_yields_with_stride(tmp_path: Path):
    pytest.importorskip("cv2")
    from sceneiq.ingestion.video_loader import iter_frames

    video_path = tmp_path / "smoke.mp4"
    _make_synthetic(video_path, n_frames=20)

    frames = list(iter_frames(video_path, stride=5, max_frames=5))
    assert 0 < len(frames) <= 5
    indices = [f.frame_index for f in frames]
    # stride=5 → expect 0, 5, 10, 15
    assert all(i % 5 == 0 for i in indices)


def test_iter_frames_resizes_to_target_height(tmp_path: Path):
    pytest.importorskip("cv2")
    from sceneiq.ingestion.video_loader import iter_frames

    video_path = tmp_path / "smoke2.mp4"
    _make_synthetic(video_path, n_frames=10)

    f = next(iter_frames(video_path, stride=1, max_frames=1, resize_height=60))
    assert f.bgr.shape[0] == 60


def test_iter_frames_missing_file_raises(tmp_path: Path):
    pytest.importorskip("cv2")
    from sceneiq.ingestion.video_loader import iter_frames

    with pytest.raises(FileNotFoundError):
        list(iter_frames(tmp_path / "does_not_exist.mp4"))
