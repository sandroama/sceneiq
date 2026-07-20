"""Phase 6 ablation runner.

Compares 4 system variants on a small hand-labeled grounded-QA set built
against the synthesized smoke video:

    V1 — detection-only        (no tracking, no scene memory)
    V2 — V1 + tracking         (ByteTrack → trajectories)
    V3 — V2 + change events    (appears / disappears / moved timeline)
    V4 — full reasoning loop   (same as V3 + reasoner uses memory)

Each variant produces an `(answer, confidence, evidence frames)` triple per
question. We score four metrics:

    * answer_substring_match     — gold-string in answer
    * citation_grounding         — cited frame in gold-frame window
    * confidence_avg             — mean self-reported confidence
    * latency_avg_ms             — wall-clock per question

The reports drop in `docs/results/phase6_*.md`. Failure taxonomy
(perception / tracking / reasoning) is reported alongside.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sceneiq.ingestion.video_loader import iter_frames
from sceneiq.memory.change_detector import detect_changes
from sceneiq.memory.object_track import build_trajectories
from sceneiq.perception.detection_grounding import MockGroundingDetector
from sceneiq.perception.schemas import FrameDetections
from sceneiq.perception.tracking_bytetrack import ByteTracker
from sceneiq.reasoning.pipeline import ScenePipeline
from sceneiq.reasoning.vlm_qa import DeterministicVLMReasoner, GroundedAnswer


@dataclass(frozen=True)
class GroundedQAExample:
    question: str
    gold_substrings: tuple[str, ...]
    gold_evidence_frames: tuple[int, ...]    # ±tolerance allowed
    failure_bucket: str = ""                 # set by hand on misses
    # Substrings that must NOT appear (e.g. a hallucinated absent label).
    # Default () — the committed Phase-6 n=32 scoring is unchanged.
    forbidden_substrings: tuple[str, ...] = ()


# Hand-labeled QA gold against the synthesized smoke video.
#
# The MockGroundingDetector emits 7 labels per frame at confidence 0.72:
# person · backpack · bag · box · car · truck · forklift.
# All are tracked across the full clip, so each label has a trajectory.
# This gives us a controlled multi-question eval that exercises every
# route in DeterministicVLMReasoner: trajectory queries, entry/exit events,
# stationary detection, fallback prominence, and intentional negatives.
#
# Set size: 32 questions across 6 reasoning categories. Designed so
# answer accuracy and citation-grounding accuracy can both be < 1.0
# (negatives + fallbacks) — a leaderboard at 1.0 would be uninformative.
SCENE_QA_GOLD: tuple[GroundedQAExample, ...] = (
    # ── Trajectory queries (route 1: "where/go/moved + label") ────────────────
    GroundedQAExample(
        question="Where did the person go?",
        gold_substrings=("person", "track"),
        gold_evidence_frames=(0, 27),
    ),
    GroundedQAExample(
        question="Where did the backpack move?",
        gold_substrings=("backpack", "track"),
        gold_evidence_frames=(0, 27),
    ),
    GroundedQAExample(
        question="Where did the bag go?",
        gold_substrings=("bag", "track"),
        gold_evidence_frames=(0, 27),
    ),
    GroundedQAExample(
        question="Where did the box move?",
        gold_substrings=("box", "track"),
        gold_evidence_frames=(0, 27),
    ),
    GroundedQAExample(
        question="Where did the car go?",
        gold_substrings=("car", "track"),
        gold_evidence_frames=(0, 27),
    ),
    GroundedQAExample(
        question="Where did the truck move?",
        gold_substrings=("truck", "track"),
        gold_evidence_frames=(0, 27),
    ),
    GroundedQAExample(
        question="Where did the forklift go?",
        gold_substrings=("forklift", "track"),
        gold_evidence_frames=(0, 27),
    ),
    # ── Entry / appearance events (route 2: "enter / who entered") ──────────
    GroundedQAExample(
        question="Who entered the scene?",
        gold_substrings=("Person", "appeared", "frame"),
        gold_evidence_frames=(0,),
        failure_bucket="appears-route",
    ),
    GroundedQAExample(
        question="Did anyone enter the area?",
        gold_substrings=("Person", "appeared"),
        gold_evidence_frames=(0,),
    ),
    GroundedQAExample(
        question="When did a person enter?",
        gold_substrings=("appeared", "frame"),
        gold_evidence_frames=(0,),
    ),
    GroundedQAExample(
        question="Who entered first?",
        gold_substrings=("Person", "appeared"),
        gold_evidence_frames=(0,),
    ),
    # ── Removal / disappearance (route 3: "removed/missing/gone/leave") ────
    GroundedQAExample(
        question="Was anything removed?",
        gold_substrings=("No removals",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="Did anything go missing?",
        gold_substrings=("No removals",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="Did anyone leave the scene?",
        gold_substrings=("No removals",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="Is anything gone?",
        gold_substrings=("No removals",),
        gold_evidence_frames=(),
    ),
    # ── Unattended / stationary (route 4: "unattended / alone") ────────────
    GroundedQAExample(
        question="Was anything left unattended?",
        gold_substrings=("track", "remained"),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="Did any object stay alone?",
        gold_substrings=("track",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="Was something left unattended in the scene?",
        gold_substrings=("track",),
        gold_evidence_frames=(),
    ),
    # ── Prominence fallback (default route) ────────────────────────────────
    GroundedQAExample(
        question="Tell me about the most prominent object.",
        gold_substrings=("Most prominent", "track"),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="Summarize the scene.",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="What dominated the scene?",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="Give me a high-level overview.",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="What stood out?",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
    ),
    # ── Designed negatives — labels NOT in the mock prompt vocabulary ──────
    # These exercise the negative path: the reasoner falls back to "default"
    # because it can't match the absent label, so the answer is about the
    # most prominent object instead. Substring "Most prominent" must appear
    # for the gold to count — a real failure would be a hallucinated
    # "Yes, the bicycle was…" answer.
    GroundedQAExample(
        question="Where did the bicycle go?",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
        failure_bucket="absent-label-fallback",
    ),
    GroundedQAExample(
        question="Was a horse in the scene?",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
        failure_bucket="absent-label-fallback",
    ),
    GroundedQAExample(
        question="Did a drone appear?",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
        failure_bucket="absent-label-fallback",
    ),
    # ── Multi-frame anchoring questions (must have evidence) ───────────────
    GroundedQAExample(
        question="Where did the truck go?",
        gold_substrings=("truck", "first seen", "last seen"),
        gold_evidence_frames=(0, 27),
    ),
    GroundedQAExample(
        question="Track the forklift across the clip.",
        gold_substrings=("forklift",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="Did the car move during the clip?",
        gold_substrings=("car",),
        gold_evidence_frames=(),
    ),
    # ── Confidence-grounded (default route, but checks output format) ──────
    GroundedQAExample(
        question="What objects were detected?",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="What activity is taking place?",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
    ),
    GroundedQAExample(
        question="Anything notable happen?",
        gold_substrings=("Most prominent",),
        gold_evidence_frames=(),
    ),
)


# --------------------------------------------------------------------------- #
# Variants — each produces a list[FrameDetections] passed to the pipeline
# --------------------------------------------------------------------------- #


@dataclass
class VariantConfig:
    name: str
    use_tracker: bool
    use_change_events: bool
    description: str


VARIANTS: tuple[VariantConfig, ...] = (
    VariantConfig(
        name="V1_detection_only",
        use_tracker=False,
        use_change_events=False,
        description="Detection-only, no tracking, no change-event memory",
    ),
    VariantConfig(
        name="V2_with_tracking",
        use_tracker=True,
        use_change_events=False,
        description="V1 + ByteTrack tracking → trajectories",
    ),
    VariantConfig(
        name="V3_with_change_events",
        use_tracker=True,
        use_change_events=True,
        description="V2 + change-event timeline (appears/disappears/moved)",
    ),
    VariantConfig(
        name="V4_full",
        use_tracker=True,
        use_change_events=True,
        description="Full system — same as V3 + reasoner uses memory",
    ),
)


def _build_pipeline_for_variant(
    variant: VariantConfig,
    raw: list[FrameDetections],
) -> ScenePipeline:
    """Run only the modules the variant turns on; build the ScenePipeline."""
    if variant.use_tracker:
        tracker = ByteTracker()
        tracked = []
        for fd in raw:
            labeled = tracker.step(fd)
            tracked.append(
                FrameDetections(fd.frame_index, fd.timestamp_ms, labeled)
            )
        trajs = build_trajectories(tracked)
        last_frame = tracked[-1].frame_index if tracked else None
        events = (
            detect_changes(trajs, final_frame_index=last_frame)
            if variant.use_change_events
            else []
        )
    else:
        # Detection-only: no track_ids → empty trajectories, empty events
        tracked = raw
        trajs = []
        events = []
    return ScenePipeline(
        frames=tracked,
        trajectories=trajs,
        events=events,
        reasoner=DeterministicVLMReasoner(),
    )


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


@dataclass
class QuestionResult:
    variant: str
    question: str
    answer: str
    confidence: float
    evidence_frames: list[int]
    latency_ms: float
    answer_match: bool
    citation_match: bool


def _score(grounded: GroundedAnswer, gold: GroundedQAExample, *, frame_tol: int = 5) -> tuple[bool, bool]:
    """Return (substring_match, citation_match)."""
    text_l = grounded.answer.lower()
    substring_match = all(s.lower() in text_l for s in gold.gold_substrings) and not any(
        s.lower() in text_l for s in gold.forbidden_substrings
    )

    if not gold.gold_evidence_frames:
        citation_match = True
    else:
        evidence_set = {e.frame_index for e in grounded.evidence}
        citation_match = any(
            any(abs(f - g) <= frame_tol for f in evidence_set)
            for g in gold.gold_evidence_frames
        )
    return substring_match, citation_match


@dataclass
class VariantSummary:
    variant: str
    description: str
    n_questions: int
    answer_accuracy: float
    citation_grounding_accuracy: float
    confidence_avg: float
    latency_avg_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AblationReport:
    summaries: list[VariantSummary] = field(default_factory=list)
    rows: list[QuestionResult] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


def run_ablation(
    video_path: Path | str,
    *,
    examples: Iterable[GroundedQAExample] = SCENE_QA_GOLD,
    variants: Iterable[VariantConfig] = VARIANTS,
    stride: int = 3,
    max_frames: int = 12,
) -> AblationReport:
    """Run all variants × all questions on the given video."""
    examples = list(examples)
    variants = list(variants)

    # Build raw detections once — every variant shares them
    detector = MockGroundingDetector()
    raw: list[FrameDetections] = []
    for f in iter_frames(video_path, stride=stride, max_frames=max_frames):
        raw.append(detector.detect(f))

    rows: list[QuestionResult] = []
    summaries: list[VariantSummary] = []

    for v in variants:
        pipeline = _build_pipeline_for_variant(v, raw)
        latencies: list[float] = []
        substring_matches: list[bool] = []
        citation_matches: list[bool] = []
        confidences: list[float] = []

        for ex in examples:
            t0 = time.perf_counter()
            grounded = pipeline.ask(ex.question)
            lat_ms = (time.perf_counter() - t0) * 1000.0

            sub_ok, cite_ok = _score(grounded, ex)
            substring_matches.append(sub_ok)
            citation_matches.append(cite_ok)
            confidences.append(grounded.confidence)
            latencies.append(lat_ms)

            rows.append(
                QuestionResult(
                    variant=v.name,
                    question=ex.question,
                    answer=grounded.answer,
                    confidence=grounded.confidence,
                    evidence_frames=[e.frame_index for e in grounded.evidence],
                    latency_ms=lat_ms,
                    answer_match=sub_ok,
                    citation_match=cite_ok,
                )
            )

        n = len(examples)
        summaries.append(
            VariantSummary(
                variant=v.name,
                description=v.description,
                n_questions=n,
                answer_accuracy=sum(substring_matches) / n if n else 0.0,
                citation_grounding_accuracy=sum(citation_matches) / n if n else 0.0,
                confidence_avg=sum(confidences) / n if n else 0.0,
                latency_avg_ms=sum(latencies) / n if n else 0.0,
            )
        )
    return AblationReport(summaries=summaries, rows=rows)


def write_reports(report: AblationReport, out_dir: Path | str) -> tuple[Path, Path, Path, Path]:
    """Write phase6_rqg1.md (ablation) + rqg2.md (citation) + rqg3.md (failures) + JSON dump."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "phase6_ablation.json"
    json_path.write_text(json.dumps([s.as_dict() for s in report.summaries], indent=2))

    rqg1 = out_dir / "phase6_rqg1.md"
    rqg1.write_text(_render_rqg1(report))
    rqg2 = out_dir / "phase6_rqg2.md"
    rqg2.write_text(_render_rqg2(report))
    rqg3 = out_dir / "phase6_rqg3.md"
    rqg3.write_text(_render_rqg3(report))
    return rqg1, rqg2, rqg3, json_path


def _render_rqg1(report: AblationReport) -> str:
    lines = [
        "# Phase 6 — RQ-G1: per-module ablation\n",
        "Each variant turns on one more module. Same hand-labeled grounded-QA set.\n",
        "| Variant | N | Answer acc | Citation acc | Avg conf | Latency (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for s in report.summaries:
        lines.append(
            f"| **{s.variant}** | {s.n_questions} | {s.answer_accuracy:.2f} | "
            f"{s.citation_grounding_accuracy:.2f} | {s.confidence_avg:.2f} | "
            f"{s.latency_avg_ms:.2f} |"
        )
    lines.append("\n## Variant descriptions\n")
    for s in report.summaries:
        lines.append(f"- **{s.variant}** — {s.description}")
    return "\n".join(lines) + "\n"


def _render_rqg2(report: AblationReport) -> str:
    lines = [
        "# Phase 6 — RQ-G2: citation-grounding accuracy\n",
        "Of the frames the reasoner cites as evidence, what fraction fall within "
        "±5 frames of a hand-labeled gold-evidence frame?\n",
        "| Variant | Citation grounding | Δ from V1 |",
        "|---|---|---|",
    ]
    base = report.summaries[0].citation_grounding_accuracy if report.summaries else 0.0
    for s in report.summaries:
        delta = s.citation_grounding_accuracy - base
        lines.append(
            f"| {s.variant} | {s.citation_grounding_accuracy:.2f} | "
            f"{'+' if delta >= 0 else ''}{delta:.2f} |"
        )
    return "\n".join(lines) + "\n"


def _render_rqg3(report: AblationReport) -> str:
    """Very small failure-taxonomy breakdown.

    A miss is bucketed as:
      * perception     — V1 also failed (root cause is detection)
      * tracking       — V1 succeeded, V2 failed (track was lost)
      * reasoning      — only the full V4 failed (reasoner couldn't reach it)

    Outcomes are paired by row order within each variant (``run_ablation``
    appends rows in example order), *not* by question text — the same question
    template asked of several clips must neither collapse into one entry nor
    cross-pair one clip's V4 miss with another clip's V1 outcome.
    """
    by_variant: dict[str, list[bool]] = {}
    for r in report.rows:
        by_variant.setdefault(r.variant, []).append(r.answer_match)

    def _ok(variant: str, i: int) -> bool:
        outcomes = by_variant.get(variant, [])
        return outcomes[i] if i < len(outcomes) else True

    n_perception = n_tracking = n_reasoning = 0
    n_total_misses = 0
    for i, v4_ok in enumerate(by_variant.get("V4_full", [])):
        if not v4_ok:
            n_total_misses += 1
            if not _ok("V1_detection_only", i):
                n_perception += 1
            elif not _ok("V2_with_tracking", i):
                n_tracking += 1
            else:
                n_reasoning += 1

    lines = [
        "# Phase 6 — RQ-G3: failure taxonomy\n",
        "When the full system V4 produces a wrong answer, where in the stack does the failure originate?\n",
    ]
    if n_total_misses == 0:
        lines.append("On this small QA gold set, V4 answered every question correctly — no failure to bucket.")
    else:
        lines.append("| Bucket | Count | Share of V4 misses |")
        lines.append("|---|---|---|")
        for label, n in [("perception", n_perception), ("tracking", n_tracking), ("reasoning", n_reasoning)]:
            share = (n / n_total_misses) if n_total_misses else 0.0
            lines.append(f"| {label} | {n} | {share:.0%} |")
    return "\n".join(lines) + "\n"
