# Development — sceneiq

Targeted at: a contributor reading the repo cold, or future-me coming back after a month.

## Repository layout

```
sceneiq/
├── src/sceneiq/
│   ├── ingestion/           # video_loader (OpenCV-backed frame iterator)
│   ├── perception/          # detection_yolo · detection_grounding · tracking_bytetrack
│   │                        # segmentation_sam2 · depth_estimator · schemas (Pydantic)
│   ├── memory/              # object_track · change_detector
│   ├── reasoning/           # vlm_qa · pipeline (binds perception + memory + VLM)
│   ├── api/                 # FastAPI service (main.py)
│   └── evaluation/          # ablation_runner · detection_eval
├── dashboard/app.py         # Streamlit demo (4 tabs)
├── scripts/                 # smoke + ablation runners
├── tests/                   # pytest (51 fast tests)
├── configs/                 # Hydra YAMLs
└── docs/                    # this folder
```

The vertical pipeline:

```
video → frames → detection → tracking → depth → change_detector → vlm_qa
                                                                    ▲
                                                       grounded answer + evidence
```

Each stage emits Pydantic schemas defined in `perception/schemas.py` so the next stage can be unit-tested with synthetic input.

## Running tests

```bash
make test                       # full suite (64 tests, ~3s on CPU)
pytest tests/ -m "not slow"     # fast-only (no GPU/real-data tests)
pytest tests/test_reasoning.py -v
```

Markers:
- `slow` — registered in `pyproject.toml` for GPU / real-data / long-running tests. No test currently carries it (the suite is fast by design), so `-m "not slow"` selects all 51; the marker is declared so the fast/slow contract holds as soon as a slow test is added.

## Swapping the detector

The detector interface is duck-typed: any object exposing `detect(frame: Frame) -> FrameDetections` works (and optionally `detect_many(frames) -> list[FrameDetections]`). The CPU default used by the smoke / API is `MockGroundingDetector` (`detection_grounding.py`); `detection_yolo.py` is the YOLO backend for open-vocab / real detection.

```python
from sceneiq.perception.detection_grounding import MockGroundingDetector
from sceneiq.reasoning.pipeline import build_pipeline_from_video

pipeline = build_pipeline_from_video(
    "clip.mp4",
    detector=MockGroundingDetector(prompt="person. car. dog."),
)
```

To add a new detector:
1. Implement `detect(frame) -> FrameDetections` (each `Detection` carries `bbox`, `confidence`, `label`, `frame_index`).
2. Pass an instance to `build_pipeline_from_video(...)` or `build_pipeline(...)` in `reasoning/pipeline.py`. (The FastAPI route currently hard-codes `MockGroundingDetector` — wire a new backend there if you want it served.)
3. Add a unit test under `tests/test_<name>.py`.

## Swapping the VLM

`reasoning/vlm_qa.py` defines the `VLMReasoner` ABC: `answer(question, trajectories, events) -> GroundedAnswer`. The default is `DeterministicVLMReasoner` (rule-based, no model, used in tests + the smoke). `Qwen2VLReasoner` is the GPU backend on the same interface — its `answer` is a deliberate `NotImplementedError` stub until run with a GPU + frames (see `NEXT_STEPS.md`).

The contract: a `GroundedAnswer` carries `answer`, `confidence`, and a list of `EvidenceFrame` citations (`frame_index`, `track_id`, `label`, `note`) so every claim points back at a specific frame/track. To add a backend, subclass `VLMReasoner`, return a `GroundedAnswer`, and pass the instance as the `reasoner=` argument to `build_pipeline(...)`.

## Common debug paths

| Symptom | Likely cause | Fix |
|---|---|---|
| `make smoke` fails on OpenCV | macOS sandbox missing video codec | `pip install opencv-python-headless` or use the synthetic-video generator |
| Upload returns `n_frames=0` | All frames dropped by stride / max_frames | Lower `stride`, raise `max_frames` |
| QA confidence looks low | The deterministic reasoner couldn't route the question to a track/event | Check `pipeline.summary()` — if `tracks` is empty, perception is the bug |
| `unknown video_id` after restart | In-memory `_SCENES` store is process-local | Re-upload, or wire a Redis backend (see scope note below) |
| Streamlit tab "Ablation runner" is empty | `phase6_ablation.json` not generated | `python scripts/run_ablation.py` first |
| Offline / firewalled run | Real YOLO weights unreachable | The smoke / API default `MockGroundingDetector` needs no weights and no network |

## State-store scope note

`api/main.py` keeps `_SCENES` as a bare in-process `dict[str, ScenePipeline]` — **not durable**. For production:
1. Replace the bare dict with a thin store wrapper (`store.get(video_id)`, `store.set(...)`).
2. Back it with Redis or S3 / disk instead of process memory.
3. Pickling is fine because each `ScenePipeline` is small (trajectories + change events).

This is the single biggest gap for a production deployment and is intentionally scoped out of the master's-thesis budget.

## Adding a new evaluation

`evaluation/ablation_runner.py` registers variants V1–V4 as `VariantConfig` rows in the `VARIANTS` tuple (toggling `use_tracker` / `use_change_events`), built by `_build_pipeline_for_variant`. To add V5:
1. Append a `VariantConfig(name="V5_with_X", ...)` to `VARIANTS` and extend `_build_pipeline_for_variant` to honor the new flag.
2. `python scripts/run_ablation.py` regenerates `docs/results/phase6_*.md` (and the ablation JSON consumed by the headline tables).

## Coding standards

Same as `finops-agent/docs/DEVELOPMENT.md`:
- `ruff format` + `ruff check`
- `mypy --strict` on `src/`
- `loguru.logger` (no `print()`)
- Pydantic schemas for all cross-stage boundaries

## Where to look first when debugging a regression

1. `pipeline.summary()` for the failing video — does perception look right?
2. `evidence` array in the bad answer — is the reasoner citing real tracks/frames?
3. `docs/results/phase6_ablation.json` — has the V1→V2 +69pp delta moved?
4. `tests/test_reasoning.py` + `tests/test_ablation_runner.py` — the canonical pipeline/ablation tests.
