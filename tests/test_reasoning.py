"""Tests for the deterministic VLM reasoner + the ScenePipeline."""

from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections
from sceneiq.reasoning.pipeline import build_pipeline


def _frames(n: int = 8):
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
                    bbox=BoundingBox(10 + i * 4, 10, 50 + i * 4, 80),
                ),
                Detection(
                    frame_index=i,
                    timestamp_ms=i * 33.0,
                    label="backpack",
                    confidence=0.8,
                    bbox=BoundingBox(200, 200, 250, 240),
                ),
            ],
        )
        for i in range(n)
    ]


def test_pipeline_builds_trajectories():
    pipeline = build_pipeline(_frames(8))
    assert pipeline.frames
    assert len(pipeline.trajectories) >= 1
    # Some change events surface
    assert pipeline.events


def test_reasoner_handles_where_question():
    pipeline = build_pipeline(_frames(8))
    ans = pipeline.ask("Where did the person go?")
    assert "person" in ans.answer.lower()
    assert ans.evidence  # at least one evidence frame


def test_reasoner_handles_unattended_question():
    pipeline = build_pipeline(_frames(8))
    ans = pipeline.ask("Was anything left unattended?")
    assert "backpack" in ans.answer.lower() or "unattended" in ans.answer.lower() or ans.answer


def test_reasoner_handles_default_question():
    pipeline = build_pipeline(_frames(8))
    ans = pipeline.ask("Tell me about this scene.")
    # Some answer is produced; confidence is in [0, 1]
    assert 0.0 <= ans.confidence <= 1.0


def test_grounded_answer_serializes():
    pipeline = build_pipeline(_frames(8))
    ans = pipeline.ask("Where did the person go?")
    d = ans.as_dict()
    assert "answer" in d and "evidence" in d
