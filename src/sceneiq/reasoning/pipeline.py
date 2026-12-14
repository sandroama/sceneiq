"""End-to-end reasoning pipeline.

Glues ingestion → detection → tracking → memory → reasoner. The result is a
single ``ScenePipeline`` object that holds:

  * the list of FrameDetections (post-tracking, with track_ids assigned)
  * the per-track trajectories
  * the change-event timeline
  * the reasoner

so the dashboard / API / smoke can build a pipeline once and run many
questions against it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sceneiq.ingestion.video_loader import iter_frames
from sceneiq.memory.change_detector import ChangeEvent, detect_changes
from sceneiq.memory.object_track import ObjectTrajectory, build_trajectories
from sceneiq.perception.greedy_iou import GreedyIoUTracker
from sceneiq.perception.schemas import FrameDetections
from sceneiq.reasoning.vlm_qa import (
    DeterministicVLMReasoner,
    GroundedAnswer,
    VLMReasoner,
)


@dataclass
class ScenePipeline:
    """Materialized scene state ready for question answering."""

    frames: list[FrameDetections]
    trajectories: list[ObjectTrajectory]
    events: list[ChangeEvent]
    reasoner: VLMReasoner = field(default_factory=DeterministicVLMReasoner)

    def ask(self, question: str) -> GroundedAnswer:
        return self.reasoner.answer(question, self.trajectories, self.events)

    def summary(self) -> dict[str, Any]:
        return {
            "n_frames": len(self.frames),
            "n_tracks": len(self.trajectories),
            "n_events": len(self.events),
            "tracks": [t.as_dict() for t in self.trajectories[:8]],
            "events": [
                {
                    "kind": e.kind,
                    "track_id": e.track_id,
                    "label": e.label,
                    "frame_index": e.frame_index,
                    "detail": e.detail,
                }
                for e in self.events[:20]
            ],
        }


def build_pipeline(
    raw_detections: Iterable[FrameDetections],
    *,
    reasoner: VLMReasoner | None = None,
    tracker_kwargs: dict | None = None,
    final_frame_index: int | None = None,
) -> ScenePipeline:
    """Run tracking + memory over a stream of FrameDetections.

    Args:
        raw_detections: per-frame detection rows (from any detector)
        reasoner: defaults to ``DeterministicVLMReasoner``
        tracker_kwargs: forwarded to ``GreedyIoUTracker``
        final_frame_index: used by ``detect_changes`` to flag stale tracks

    Returns:
        A ready-to-query ``ScenePipeline``.
    """
    raw_list = list(raw_detections)
    tracker = GreedyIoUTracker(**(tracker_kwargs or {}))
    tracked: list[FrameDetections] = []
    for fd in raw_list:
        labeled = tracker.step(fd)
        tracked.append(
            FrameDetections(
                frame_index=fd.frame_index,
                timestamp_ms=fd.timestamp_ms,
                detections=labeled,
            )
        )
    trajs = build_trajectories(tracked)
    if final_frame_index is None and tracked:
        final_frame_index = tracked[-1].frame_index
    events = detect_changes(trajs, final_frame_index=final_frame_index)
    return ScenePipeline(
        frames=tracked,
        trajectories=trajs,
        events=events,
        reasoner=reasoner or DeterministicVLMReasoner(),
    )


def build_pipeline_from_video(
    video_path: Path | str,
    detector,
    *,
    stride: int = 10,
    max_frames: int | None = 60,
) -> ScenePipeline:
    """Convenience: read a video, run a detector, build the pipeline."""
    raw = []
    for frame in iter_frames(video_path, stride=stride, max_frames=max_frames):
        raw.append(detector.detect(frame))
    return build_pipeline(raw)
