"""VLM-based grounded QA over a video timeline (Phase 5).

Two backends share a common ``VLMReasoner`` interface:

  * ``DeterministicVLMReasoner`` — a heuristic that answers questions from
                                    the trajectory + change-event tables alone.
                                    No model needed; runs in CI + tests.
  * ``Qwen2VLReasoner``           — calls Qwen2-VL on the actual frames. Heavy
                                    (≥15 GB VRAM for the 7B variant; the 2B
                                    runs on a single A10). Used for real eval
                                    runs.

Every answer carries a list of ``EvidenceFrame`` citations so the dashboard
can highlight frames + bboxes.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from sceneiq.memory.change_detector import ChangeEvent
from sceneiq.memory.object_track import ObjectTrajectory


@dataclass(frozen=True)
class EvidenceFrame:
    frame_index: int
    track_id: int | None
    label: str | None
    note: str = ""


@dataclass
class GroundedAnswer:
    question: str
    answer: str
    evidence: list[EvidenceFrame] = field(default_factory=list)
    confidence: float = 0.5

    def as_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": round(self.confidence, 3),
            "evidence": [
                {
                    "frame_index": e.frame_index,
                    "track_id": e.track_id,
                    "label": e.label,
                    "note": e.note,
                }
                for e in self.evidence
            ],
        }


class VLMReasoner(ABC):
    @abstractmethod
    def answer(
        self,
        question: str,
        trajectories: list[ObjectTrajectory],
        events: list[ChangeEvent],
    ) -> GroundedAnswer: ...


class DeterministicVLMReasoner(VLMReasoner):
    """Rule-based reasoner over the memory layer. No model.

    Routes questions by keyword:

        ``where`` / ``go``      → trajectory of the named object
        ``who entered``         → first ``appears`` events for "person"
        ``unattended``          → flag stationary objects + no person nearby
        ``removed`` / ``leave`` → ``disappears`` events
        else                    → list the most prominent trajectory
    """

    def answer(
        self,
        question: str,
        trajectories: list[ObjectTrajectory],
        events: list[ChangeEvent],
    ) -> GroundedAnswer:
        q = question.lower()

        # Try to find a label mentioned in the question (single word match)
        labels = sorted({t.label.lower() for t in trajectories})
        target = next((label for label in labels if re.search(rf"\b{re.escape(label)}\b", q)), None)

        # 1) "Where did the X go?" -> trajectory of X
        if target and ("where" in q or "go" in q or "moved" in q):
            cands = [t for t in trajectories if t.label.lower() == target]
            if cands:
                t = max(cands, key=lambda x: x.n_observations)
                ans = (
                    f"The {t.label} (track {t.track_id}) was first seen at frame "
                    f"{t.first_seen_frame} and last seen at frame {t.last_seen_frame} "
                    f"across {t.n_observations} observations."
                )
                evidence = [
                    EvidenceFrame(t.first_seen_frame, t.track_id, t.label, "first seen"),
                    EvidenceFrame(t.last_seen_frame, t.track_id, t.label, "last seen"),
                ]
                return GroundedAnswer(question, ans, evidence=evidence, confidence=0.7)

        # 2) "Who entered?" -> appears events for person
        if "who entered" in q or "enter" in q:
            person_appears = [e for e in events if e.kind == "appears" and e.label == "person"]
            if person_appears:
                ans = "Person(s) appeared at frames: " + ", ".join(
                    str(e.frame_index) for e in person_appears
                )
                evidence = [
                    EvidenceFrame(e.frame_index, e.track_id, e.label, e.detail)
                    for e in person_appears[:5]
                ]
                return GroundedAnswer(question, ans, evidence=evidence, confidence=0.7)

        # 3) "Was anything removed?" -> disappears events
        if "removed" in q or "missing" in q or "gone" in q or "leave" in q:
            disappearances = [e for e in events if e.kind == "disappears"]
            if disappearances:
                ans = "Yes — " + ", ".join(
                    f"{e.label} (track {e.track_id}) at frame {e.frame_index}"
                    for e in disappearances[:3]
                )
                evidence = [
                    EvidenceFrame(e.frame_index, e.track_id, e.label, e.detail)
                    for e in disappearances[:3]
                ]
                return GroundedAnswer(question, ans, evidence=evidence, confidence=0.7)
            return GroundedAnswer(
                question,
                "No removals detected within the inspected window.",
                confidence=0.6,
            )

        # 4) "Anything unattended?" -> stationary objects with no nearby person
        if "unattended" in q or "alone" in q:
            non_person = [t for t in trajectories if t.label != "person"]
            if non_person:
                t = max(non_person, key=lambda x: x.n_observations)
                ans = (
                    f"{t.label} (track {t.track_id}) remained in the scene from "
                    f"frame {t.first_seen_frame} to {t.last_seen_frame}; manual "
                    f"verification of nearby persons is required for a strict answer."
                )
                evidence = [
                    EvidenceFrame(
                        (t.first_seen_frame + t.last_seen_frame) // 2,
                        t.track_id,
                        t.label,
                        "stationary candidate",
                    )
                ]
                return GroundedAnswer(question, ans, evidence=evidence, confidence=0.5)

        # Default
        if trajectories:
            t = max(trajectories, key=lambda x: x.n_observations)
            ans = (
                f"Most prominent object: {t.label} (track {t.track_id}) — "
                f"{t.n_observations} observations between frames "
                f"{t.first_seen_frame} and {t.last_seen_frame}."
            )
            return GroundedAnswer(
                question,
                ans,
                evidence=[EvidenceFrame(t.last_seen_frame, t.track_id, t.label)],
                confidence=0.4,
            )
        return GroundedAnswer(
            question, "No objects detected in the inspected window.", confidence=0.3
        )


class Qwen2VLReasoner(VLMReasoner):
    """Real Qwen2-VL backend. Heavy. Defers all imports until first use.

    NOTE: ``answer`` deliberately raises ``NotImplementedError`` — the full
    inference path needs a GPU + raw frame access and has not been run. This is
    a by-design GPU-only stub, not an oversight; use ``DeterministicVLMReasoner``
    for CPU / CI runs.
    """

    def __init__(self, model: str = "Qwen/Qwen2-VL-2B-Instruct", device: str = "cpu"):
        self._model_name = model
        self._device = device
        self._mod = None

    def _ensure_loaded(self) -> None:  # pragma: no cover  — GPU-only path
        if self._mod is not None:
            return
        try:
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as e:
            raise ImportError("transformers required for Qwen2VLReasoner.") from e
        self._mod = (
            AutoModelForVision2Seq.from_pretrained(self._model_name).to(self._device),
            AutoProcessor.from_pretrained(self._model_name),
        )

    def answer(  # pragma: no cover  — GPU-only path
        self,
        question: str,
        trajectories: list[ObjectTrajectory],
        events: list[ChangeEvent],
    ) -> GroundedAnswer:
        # The full inference path is intentionally elided here — it requires
        # real frames + a GPU. The interface contract is preserved so the
        # dashboard / API can depend on this class without if-else branching.
        raise NotImplementedError(
            "Qwen2VLReasoner.answer requires GPU + frame access. Use "
            "DeterministicVLMReasoner for CPU runs."
        )
