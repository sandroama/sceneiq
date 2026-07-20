"""Validated manifest for real-video grounded-QA evaluation corpora."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class EvidenceWindow(BaseModel):
    """Inclusive frame range supporting one answer."""

    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)

    @model_validator(mode="after")
    def ordered(self) -> EvidenceWindow:
        """Reject reversed frame ranges."""
        if self.end_frame < self.start_frame:
            raise ValueError("end_frame must be greater than or equal to start_frame")
        return self


class ClipRecord(BaseModel):
    """One licensed or owned video with immutable media metadata."""

    clip_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    license: str = Field(min_length=1)
    source_url: str | None = None
    owned_recording: bool = False
    consent_recorded: bool = False
    fps: float = Field(gt=0)
    n_frames: int = Field(gt=0)

    @model_validator(mode="after")
    def provenance_is_explicit(self) -> ClipRecord:
        """Require a source URL or an explicitly owned recording."""
        if not self.source_url and not self.owned_recording:
            raise ValueError("clip requires source_url or owned_recording=true")
        if self.owned_recording and not self.consent_recorded:
            raise ValueError("owned recordings require consent_recorded=true")
        return self


class GroundedQuestionRecord(BaseModel):
    """One question with answer and frame-level evidence annotations."""

    question_id: str = Field(min_length=1)
    clip_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    category: Literal[
        "trajectory",
        "entry",
        "removal",
        "unattended",
        "prominence",
        "designed-negative",
        "other",
    ]
    gold_substrings: list[str] = Field(min_length=1)
    forbidden_substrings: list[str] = Field(default_factory=list)
    evidence_windows: list[EvidenceWindow] = Field(default_factory=list)
    annotators: list[str] = Field(min_length=1)
    adjudicated: bool = False


class CorpusManifest(BaseModel):
    """Versioned collection of video clips and grounded questions."""

    schema_version: Literal["1.0"]
    corpus_name: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    clips: list[ClipRecord] = Field(min_length=1)
    questions: list[GroundedQuestionRecord] = Field(min_length=1)

    @model_validator(mode="after")
    def references_are_consistent(self) -> CorpusManifest:
        """Validate IDs, clip references, and evidence bounds."""
        clip_by_id = {clip.clip_id: clip for clip in self.clips}
        if len(clip_by_id) != len(self.clips):
            raise ValueError("clip_id values must be unique")
        question_ids = {question.question_id for question in self.questions}
        if len(question_ids) != len(self.questions):
            raise ValueError("question_id values must be unique")
        for question in self.questions:
            clip = clip_by_id.get(question.clip_id)
            if clip is None:
                raise ValueError(f"question {question.question_id!r} references unknown clip")
            for window in question.evidence_windows:
                if window.end_frame >= clip.n_frames:
                    raise ValueError(
                        f"question {question.question_id!r} evidence exceeds clip frames"
                    )
        return self


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path | str, *, verify_media: bool = False) -> CorpusManifest:
    """Load a JSON manifest and optionally verify every media hash."""
    manifest_path = Path(path)
    manifest = CorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if verify_media:
        for clip in manifest.clips:
            media_path = (manifest_path.parent / clip.path).resolve()
            if not media_path.is_file():
                raise FileNotFoundError(f"missing media for {clip.clip_id}: {media_path}")
            actual = _sha256(media_path)
            if actual != clip.sha256:
                raise ValueError(f"sha256 mismatch for {clip.clip_id}: {actual} != {clip.sha256}")
    return manifest


def manifest_stats(manifest: CorpusManifest) -> dict[str, object]:
    """Return deterministic corpus-readiness statistics."""
    category_counts: dict[str, int] = {}
    clip_counts = {clip.clip_id: 0 for clip in manifest.clips}
    with_evidence = 0
    double_annotated = 0
    for question in manifest.questions:
        category_counts[question.category] = category_counts.get(question.category, 0) + 1
        clip_counts[question.clip_id] += 1
        with_evidence += int(bool(question.evidence_windows))
        double_annotated += int(len(set(question.annotators)) >= 2)
    n = len(manifest.questions)
    return {
        "schema_version": manifest.schema_version,
        "corpus_name": manifest.corpus_name,
        "n_clips": len(manifest.clips),
        "n_questions": n,
        "category_counts": dict(sorted(category_counts.items())),
        "questions_per_clip": clip_counts,
        "evidence_annotation_rate": round(with_evidence / n, 4),
        "double_annotation_rate": round(double_annotated / n, 4),
        "adjudicated_count": sum(question.adjudicated for question in manifest.questions),
    }


def stats_json(manifest: CorpusManifest) -> str:
    """Render corpus statistics as stable JSON."""
    return json.dumps(manifest_stats(manifest), indent=2, sort_keys=True) + "\n"
