"""Phase 6b — auto-generated synthetic grounded-QA at scale.

The Phase-6 headline (+0.688 answer accuracy from tracking) rests on ``n=32``
hand-labeled questions. This module scales that up with a generator whose
ground truth is **true by construction**: each scene is a scripted list of
objects (label, lane, motion, entry/exit frames) rendered *directly* into the
``FrameDetections`` the pipeline consumes — no video, no detector — and every
question's gold answer is derived from the same scene parameters that produced
the detections.

This is an **auto-generated synthetic** set: a complement to, not a
replacement for, the hand-labeled ``SCENE_QA_GOLD`` (n=32). It deliberately
broadens the question mix beyond what the deterministic reasoner can answer
(counts, spatial relations) so that capability gaps score 0 in *every*
variant instead of being excluded from the set.

Question categories per scene:

  * ``trajectory``      — "Where did the {label} go?"; gold = exact
                          first/last-seen frames from the object's script.
                          Requires tracking (V1 has no trajectories).
  * ``color_binding``   — same, but the scene contains two same-noun objects
                          in different colors ("red box" vs "blue box"), so
                          the answer must bind the color correctly.
  * ``absent_negative`` — asks about a color+noun combo NOT in the scene;
                          gold = fallback without hallucinating the label
                          (uses ``forbidden_substrings``).
  * ``counting``        — exact object / person counts. The deterministic
                          reasoner has no count route → all variants fail.
  * ``spatial``         — left/right relation from mean centroids. No spatial
                          route either → all variants fail.
  * ``entry_event``     — person entry frames; requires the change-event
                          timeline (V3+), not just tracking.
  * ``removal_event``   — objects scripted to leave ≥30 frames before the
                          end; positive answers require change events (V3+),
                          negatives ("No removals") pass everywhere.

Everything is seeded; ``generate()`` twice with the same seed produces the
identical dataset. Scene scripts are stored next to the per-question results
so any gold value can be audited back to its construction.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from sceneiq.evaluation.ablation_runner import (
    VARIANTS,
    GroundedQAExample,
    VariantConfig,
    _build_pipeline_for_variant,
    _score,
)
from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections

SEED = 20260715
N_SCENES = 14
N_FRAMES = 60  # frames per scene; exits ≤29 satisfy stale_threshold=30
WIDTH, HEIGHT = 640, 480
BOX = 50  # bbox side (px)
LANE_H = 60  # lane pitch > BOX → objects in different lanes never overlap
CONF = 0.9  # > GreedyIoUTracker.high_thresh → every object can start a track
MAX_SPEED = 7  # px/frame; slow enough for IoU association across frames

COLORS = ("red", "blue", "green", "yellow", "black", "white")
NOUNS = ("box", "crate", "cart", "barrel", "cone", "pallet", "bin", "drum")


@dataclass(frozen=True)
class SceneObject:
    label: str  # "red box" — color always embedded; or "person"
    lane: int  # y = 20 + lane * LANE_H
    x0: int
    vx: int  # px/frame; 0 = stationary
    enter_frame: int  # first frame present
    exit_frame: int  # last frame present (inclusive)


@dataclass(frozen=True)
class SyntheticQA:
    scene_id: int
    category: str
    example: GroundedQAExample


@dataclass
class SyntheticScene:
    scene_id: int
    objects: list[SceneObject]
    n_frames: int = N_FRAMES

    def render(self) -> list[FrameDetections]:
        """Turn the script into the FrameDetections the pipeline consumes."""
        frames: list[FrameDetections] = []
        for f in range(self.n_frames):
            dets: list[Detection] = []
            for o in self.objects:
                if not (o.enter_frame <= f <= o.exit_frame):
                    continue
                x = max(0, min(WIDTH - BOX - 1, o.x0 + o.vx * (f - o.enter_frame)))
                y = 20 + o.lane * LANE_H
                dets.append(
                    Detection(
                        frame_index=f,
                        timestamp_ms=f * 100.0,
                        label=o.label,
                        confidence=CONF,
                        bbox=BoundingBox(x, y, x + BOX, y + BOX),
                    )
                )
            frames.append(FrameDetections(f, f * 100.0, dets))
        return frames


def _make_scene(scene_id: int, rng: random.Random) -> SyntheticScene:
    """5 uniquely-labeled colored objects (one same-noun color pair) + 2 persons."""
    nouns = rng.sample(NOUNS, 4)
    pair_colors = rng.sample(COLORS, 2)
    labels = [f"{pair_colors[0]} {nouns[0]}", f"{pair_colors[1]} {nouns[0]}"]
    labels += [f"{rng.choice(COLORS)} {n}" for n in nouns[1:]]

    lanes = rng.sample(range(7), 7)
    order = list(range(5))
    rng.shuffle(order)
    n_exits = scene_id % 3  # scenes with 0 / 1 / 2 removals
    exit_frames = rng.sample(range(18, 30), n_exits)
    exit_map = dict(zip(order[:n_exits], exit_frames, strict=True))
    late = order[n_exits]  # one late-entry object, never an exiter
    movers = set(rng.sample(range(5), 3))

    objects: list[SceneObject] = []
    for i, label in enumerate(labels):
        vx = rng.choice((-1, 1)) * rng.randint(3, MAX_SPEED) if i in movers else 0
        if vx > 0:
            x0 = rng.randint(0, 120)
        elif vx < 0:
            x0 = rng.randint(WIDTH - BOX - 121, WIDTH - BOX - 1)
        else:
            x0 = rng.randint(0, WIDTH - BOX - 1)
        objects.append(
            SceneObject(
                label=label,
                lane=lanes[i],
                x0=x0,
                vx=vx,
                enter_frame=rng.randint(5, 15) if i == late else 0,
                exit_frame=exit_map.get(i, N_FRAMES - 1),
            )
        )
    # Two persons: one from frame 0, one entering later (distinct entry frames).
    objects.append(
        SceneObject("person", lanes[5], rng.randint(0, 120), rng.randint(2, 5), 0, N_FRAMES - 1)
    )
    objects.append(
        SceneObject(
            "person",
            lanes[6],
            rng.randint(0, WIDTH - BOX - 1),
            0,
            rng.randint(8, 25),
            N_FRAMES - 1,
        )
    )
    return SyntheticScene(scene_id=scene_id, objects=objects)


def _mean_cx(o: SceneObject) -> float:
    """Mean bbox-centroid x over the object's lifetime — exact from the script."""
    xs = [
        max(0, min(WIDTH - BOX - 1, o.x0 + o.vx * (f - o.enter_frame))) + BOX / 2
        for f in range(o.enter_frame, o.exit_frame + 1)
    ]
    return sum(xs) / len(xs)


def _questions_for(scene: SyntheticScene, rng: random.Random) -> list[SyntheticQA]:
    colored = [o for o in scene.objects if o.label != "person"]
    persons = [o for o in scene.objects if o.label == "person"]
    pair_noun = colored[0].label.split()[1]  # first two share this noun
    qs: list[SyntheticQA] = []

    def add(
        category: str,
        question: str,
        gold: tuple[str, ...],
        evidence: tuple[int, ...] = (),
        forbidden: tuple[str, ...] = (),
    ) -> None:
        qs.append(
            SyntheticQA(
                scene.scene_id,
                category,
                GroundedQAExample(
                    question=question,
                    gold_substrings=gold,
                    gold_evidence_frames=evidence,
                    forbidden_substrings=forbidden,
                ),
            )
        )

    # Trajectory / color-binding — exact first/last-seen frames by construction
    for k, o in enumerate(colored):
        template = "Where did the {} go?" if k % 2 == 0 else "Where has the {} moved?"
        add(
            "color_binding" if o.label.endswith(pair_noun) else "trajectory",
            template.format(o.label),
            (o.label, f"first seen at frame {o.enter_frame}", f"last seen at frame {o.exit_frame}"),
            evidence=(o.enter_frame, o.exit_frame),
        )
    # Person trajectory: the reasoner picks the most-observed "person" track,
    # which by construction is the frame-0 person (strictly more observations).
    p0 = min(persons, key=lambda p: p.enter_frame)
    add(
        "trajectory",
        "Where did the person go?",
        ("person", f"first seen at frame {p0.enter_frame}", f"last seen at frame {p0.exit_frame}"),
        evidence=(p0.enter_frame, p0.exit_frame),
    )

    # Absent-label negatives — correct behavior is *not* hallucinating the label
    present = {o.label for o in colored}
    absent = [f"{c} {n}" for c in COLORS for n in NOUNS if f"{c} {n}" not in present]
    for a in rng.sample(absent, 2):
        add("absent_negative", f"Where did the {a} go?", ("object",), forbidden=(a,))

    # Counting — exact by construction; the deterministic reasoner has no
    # count route, so every variant is expected to fail (capability gap).
    add(
        "counting",
        "How many distinct objects appeared in the scene in total?",
        (f"{len(scene.objects)} objects",),
    )
    add("counting", "How many people were in the scene in total?", (f"{len(persons)} people",))

    # Spatial relation — truth from mean centroids of the scripted motion
    for a, b in (rng.sample(colored, 2), rng.sample(colored, 2)):
        rel = "left" if _mean_cx(a) < _mean_cx(b) else "right"
        add(
            "spatial",
            f"Is the {a.label} to the left of the {b.label} on average?",
            (f"{a.label} is to the {rel} of the {b.label}",),
        )

    # Entry events — person entry frames, sorted (distinct by construction)
    entries = sorted(p.enter_frame for p in persons)
    joined = ", ".join(str(e) for e in entries)
    add(
        "entry_event",
        "Who entered the scene?",
        (f"Person(s) appeared at frames: {joined}",),
        evidence=tuple(entries),
    )
    add(
        "entry_event",
        "When did a person enter the area?",
        (f"appeared at frames: {entries[0]}",),
        evidence=(entries[0],),
    )

    # Removal events — scripted early exits (≥30 frames before the end)
    exiting = sorted(
        (o for o in colored if o.exit_frame < N_FRAMES - 1), key=lambda o: o.exit_frame
    )
    if exiting:
        add(
            "removal_event",
            "Was anything removed from the scene?",
            ("Yes",) + tuple(o.label for o in exiting),
            evidence=tuple(o.exit_frame for o in exiting),
        )
        # "missing" (not "removed"/"gone") — those contain the route-1
        # keywords "moved"/"go" and would be answered as a trajectory query.
        add(
            "removal_event",
            f"Is the {exiting[0].label} missing from the scene?",
            (exiting[0].label, f"at frame {exiting[0].exit_frame}"),
            evidence=(exiting[0].exit_frame,),
        )
    else:
        add("removal_event", "Was anything removed from the scene?", ("No removals",))
        add("removal_event", "Did anything go missing?", ("No removals",))

    return qs


def generate(
    seed: int = SEED, n_scenes: int = N_SCENES
) -> list[tuple[SyntheticScene, list[SyntheticQA]]]:
    """Deterministic dataset: same seed → identical scenes and questions."""
    rng = random.Random(seed)
    out = []
    for i in range(n_scenes):
        scene = _make_scene(i, rng)
        out.append((scene, _questions_for(scene, rng)))
    return out


def run_synthetic_ablation(
    dataset: list[tuple[SyntheticScene, list[SyntheticQA]]],
    variants: tuple[VariantConfig, ...] = VARIANTS,
) -> list[dict]:
    """Ask every question of every variant; one dict row per question."""
    rows: list[dict] = []
    for scene, qas in dataset:
        raw = scene.render()
        pipelines = {v.name: _build_pipeline_for_variant(v, raw) for v in variants}
        for qa in qas:
            row = {
                "scene_id": qa.scene_id,
                "category": qa.category,
                "question": qa.example.question,
                "gold_substrings": list(qa.example.gold_substrings),
                "forbidden_substrings": list(qa.example.forbidden_substrings),
                "gold_evidence_frames": list(qa.example.gold_evidence_frames),
                "variants": {},
            }
            for name, pipe in pipelines.items():
                grounded = pipe.ask(qa.example.question)
                ans_ok, cite_ok = _score(grounded, qa.example)
                row["variants"][name] = {
                    "answer": grounded.answer,
                    "confidence": grounded.confidence,
                    "evidence_frames": [e.frame_index for e in grounded.evidence],
                    "answer_match": ans_ok,
                    "citation_match": cite_ok,
                }
            rows.append(row)
    return rows


def scene_scripts(dataset: list[tuple[SyntheticScene, list[SyntheticQA]]]) -> list[dict]:
    """JSON-serializable scene scripts, so every gold value is auditable."""
    return [
        {"scene_id": s.scene_id, "n_frames": s.n_frames, "objects": [asdict(o) for o in s.objects]}
        for s, _ in dataset
    ]
