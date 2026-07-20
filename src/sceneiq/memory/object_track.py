"""Per-object trajectory representation.

Builds on the tracker output: a sequence of ``Detection`` rows tagged with
``track_id``. Memory groups them per track and gives the reasoner a stable
handle to ask temporal questions over.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections


@dataclass
class ObjectTrajectory:
    track_id: int
    label: str
    observations: list[Detection] = field(default_factory=list)

    @property
    def first_seen_frame(self) -> int:
        return self.observations[0].frame_index if self.observations else -1

    @property
    def last_seen_frame(self) -> int:
        return self.observations[-1].frame_index if self.observations else -1

    @property
    def n_observations(self) -> int:
        return len(self.observations)

    @property
    def avg_bbox(self) -> BoundingBox | None:
        if not self.observations:
            return None
        n = len(self.observations)
        x1 = sum(o.bbox.x1 for o in self.observations) / n
        y1 = sum(o.bbox.y1 for o in self.observations) / n
        x2 = sum(o.bbox.x2 for o in self.observations) / n
        y2 = sum(o.bbox.y2 for o in self.observations) / n
        return BoundingBox(int(x1), int(y1), int(x2), int(y2))

    def at_frame(self, frame_index: int) -> Detection | None:
        for o in reversed(self.observations):
            if o.frame_index == frame_index:
                return o
        return None

    def as_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "n_observations": self.n_observations,
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
        }


def build_trajectories(frames: list[FrameDetections]) -> list[ObjectTrajectory]:
    """Group detections by track_id across all frames."""
    by_id: dict[int, ObjectTrajectory] = {}
    for fd in frames:
        for det in fd.detections:
            if det.track_id is None:
                continue
            traj = by_id.setdefault(
                det.track_id,
                ObjectTrajectory(track_id=det.track_id, label=det.label),
            )
            traj.observations.append(det)
    return sorted(by_id.values(), key=lambda t: t.track_id)
