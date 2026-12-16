"""Phase 6 — ablation runner tests."""

from pathlib import Path

import pytest

from sceneiq.evaluation.ablation_runner import (
    SCENE_QA_GOLD,
    VARIANTS,
    AblationReport,
    QuestionResult,
    _render_rqg3,
    run_ablation,
    write_reports,
)


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    path = tmp_path_factory.mktemp("video") / "ablation.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    for i in range(20):
        frame = np.full((120, 160, 3), (i * 10 % 255, 80, 200), dtype=np.uint8)
        cv2.rectangle(frame, (i, 30), (i + 50, 90), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_variants_have_expected_names():
    names = [v.name for v in VARIANTS]
    assert names == [
        "V1_detection_only",
        "V2_with_tracking",
        "V3_with_change_events",
        "V4_full",
    ]


def test_qa_gold_is_non_empty():
    assert len(SCENE_QA_GOLD) >= 3


def test_run_ablation_returns_one_summary_per_variant(synthetic_video: Path):
    report = run_ablation(synthetic_video, stride=2, max_frames=8)
    assert isinstance(report, AblationReport)
    assert len(report.summaries) == len(VARIANTS)
    for s in report.summaries:
        assert 0.0 <= s.answer_accuracy <= 1.0
        assert 0.0 <= s.citation_grounding_accuracy <= 1.0


def test_tracking_lifts_accuracy(synthetic_video: Path):
    """V2 (with tracking) should answer more questions than V1 on this video."""
    report = run_ablation(synthetic_video, stride=2, max_frames=8)
    by_name = {s.variant: s for s in report.summaries}
    assert (
        by_name["V2_with_tracking"].answer_accuracy >= by_name["V1_detection_only"].answer_accuracy
    )


def test_rqg3_taxonomy_does_not_collapse_duplicate_question_texts():
    """The same question text asked of two clips must stay two paired outcomes.

    Regression: the taxonomy used to key on question text, so the second
    occurrence silently overwrote the first — undercounting V4 misses and
    cross-pairing one clip's V4 miss with another clip's V1 outcome.
    """

    def row(variant: str, ok: bool) -> QuestionResult:
        return QuestionResult(
            variant=variant,
            question="Was anything removed?",  # identical text on both clips
            answer="",
            confidence=0.5,
            evidence_frames=[],
            latency_ms=0.0,
            answer_match=ok,
            citation_match=True,
        )

    # Clip 1: V1 fails too → perception. Clip 2: V1 passes, V2 fails → tracking.
    rows = [
        row("V1_detection_only", False),
        row("V1_detection_only", True),
        row("V2_with_tracking", True),
        row("V2_with_tracking", False),
        row("V3_with_change_events", True),
        row("V3_with_change_events", True),
        row("V4_full", False),
        row("V4_full", False),
    ]
    md = _render_rqg3(AblationReport(summaries=[], rows=rows))
    assert "| perception | 1 | 50% |" in md
    assert "| tracking | 1 | 50% |" in md
    assert "| reasoning | 0 | 0% |" in md


def test_write_reports_emits_three_md_files(synthetic_video: Path, tmp_path: Path):
    report = run_ablation(synthetic_video, stride=2, max_frames=8)
    rqg1, rqg2, rqg3, _json = write_reports(report, tmp_path)
    for p in (rqg1, rqg2, rqg3, _json):
        assert p.exists() and p.stat().st_size > 0
    assert "Variant" in rqg1.read_text()
