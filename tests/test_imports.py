"""Smoke test: package imports cleanly without pulling in heavy ML deps."""


def test_top_level_import():
    import sceneiq

    assert sceneiq.__version__


def test_subpackages_importable():
    from sceneiq import api, evaluation, ingestion, memory, perception, reasoning

    assert all([api, evaluation, ingestion, memory, perception, reasoning])


def test_schemas_roundtrip():
    from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections

    bbox = BoundingBox(0, 0, 100, 50)
    assert bbox.area == 5000

    det = Detection(
        frame_index=10,
        timestamp_ms=333.3,
        label="person",
        confidence=0.92,
        bbox=bbox,
    )
    assert det.label == "person"

    fd = FrameDetections(
        frame_index=10,
        timestamp_ms=333.3,
        detections=[det],
    )
    assert len(fd.detections) == 1
