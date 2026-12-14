"""Detect object-level changes across the scene timeline.

Three kinds of changes are surfaced:

  * ``appears``     — a track is observed for the first time on frame ``f``.
  * ``disappears``  — a track has not been observed for ``stale_threshold``
                      consecutive frames.
  * ``moved``       — the centroid of a track's bbox shifted by more than
                      ``move_threshold_px`` between two consecutive observations.

The output is a flat list of ``ChangeEvent`` rows that the reasoning layer
uses to answer questions like *"What changed?"* or *"Was any object removed?"*.
"""

from __future__ import annotations

from dataclasses import dataclass

from sceneiq.memory.object_track import ObjectTrajectory


@dataclass(frozen=True)
class ChangeEvent:
    kind: str  # "appears" | "disappears" | "moved"
    track_id: int
    label: str
    frame_index: int
    detail: str = ""


def detect_changes(
    trajectories: list[ObjectTrajectory],
    *,
    final_frame_index: int | None = None,
    stale_threshold: int = 30,
    move_threshold_px: int = 30,
) -> list[ChangeEvent]:
    """Compute the change-event timeline from a list of trajectories."""
    events: list[ChangeEvent] = []

    for traj in trajectories:
        if not traj.observations:
            continue
        # appearance
        first = traj.observations[0]
        events.append(
            ChangeEvent(
                kind="appears",
                track_id=traj.track_id,
                label=traj.label,
                frame_index=first.frame_index,
                detail=f"first seen at frame {first.frame_index}",
            )
        )

        # disappearance
        last = traj.observations[-1]
        if (
            final_frame_index is not None
            and (final_frame_index - last.frame_index) >= stale_threshold
        ):
            events.append(
                ChangeEvent(
                    kind="disappears",
                    track_id=traj.track_id,
                    label=traj.label,
                    frame_index=last.frame_index,
                    detail=f"not seen since frame {last.frame_index}",
                )
            )

        # moved
        for prev, cur in zip(traj.observations[:-1], traj.observations[1:], strict=False):
            cx_prev = (prev.bbox.x1 + prev.bbox.x2) // 2
            cy_prev = (prev.bbox.y1 + prev.bbox.y2) // 2
            cx_cur = (cur.bbox.x1 + cur.bbox.x2) // 2
            cy_cur = (cur.bbox.y1 + cur.bbox.y2) // 2
            dx = cx_cur - cx_prev
            dy = cy_cur - cy_prev
            if (dx * dx + dy * dy) ** 0.5 >= move_threshold_px:
                events.append(
                    ChangeEvent(
                        kind="moved",
                        track_id=traj.track_id,
                        label=traj.label,
                        frame_index=cur.frame_index,
                        detail=f"Δ=({dx},{dy})",
                    )
                )

    events.sort(key=lambda e: (e.frame_index, e.track_id, e.kind))
    return events
