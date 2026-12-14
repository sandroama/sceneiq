<div align="center">

# sceneiq

**Video memory for grounded question answering: detections become tracks and change events, and answers cite the frames they came from.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Phases 1–6 complete](https://img.shields.io/badge/status-phases%201–6%20complete-success)](BUILD_PLAN.md)
[![CI](https://github.com/sandroama/sceneiq/actions/workflows/ci.yml/badge.svg)](https://github.com/sandroama/sceneiq/actions/workflows/ci.yml)
[![Eval Report](https://img.shields.io/badge/eval-RQ--G1–G3%20measured%20·%20G4%20partial-success)](docs/EVALUATION_REPORT.md)
[![Demo: local-first](https://img.shields.io/badge/demo-local%20(make%20ui)-FF9D00)](docs/USAGE.md#2-live-demo)

[**Run the demo locally**](docs/USAGE.md#2-live-demo) · [**Deploy guide**](DEPLOYMENT.md) · [**Eval report**](docs/EVALUATION_REPORT.md) · [**Build plan**](BUILD_PLAN.md) · [**Research questions**](docs/research_questions.md) · [**Architecture**](docs/architecture.md) · [**Usage**](docs/USAGE.md) · [**API**](docs/API.md)

</div>

---

SceneIQ turns per-frame object detections into tracks, per-object trajectories, and change events (an object appears, disappears, or moves), then answers natural-language questions about the video and cites the frames each answer came from. The repo's main result is an ablation of that memory pipeline. Every number below was measured on one synthetic 30-frame clip, with a deterministic mock detector and a rule-based reasoner. On 32 hand-written questions, adding a greedy IoU tracker raised answer accuracy from 0.125 to 0.81. The detection-only baseline cannot answer trajectory questions by construction, so this is a check that the measurement protocol and the memory stack are wired correctly, not a measure of performance on real video. The real detector (Ultralytics YOLO), SAM 2, Depth Anything v2, and Qwen2-VL sit behind the same interfaces but were not run for any reported result, and the Qwen2-VL reasoner is a stub.

## Headline results

**Protocol check on a synthetic clip.** Four-variant ablation (V1 detection only, V2 + tracking, V3 + change events, V4 full) on 32 hand-written questions about a 30-frame, 10 fps, 320×240 synthetic clip, using the mock detector and the deterministic reasoner on CPU. The accuracy numbers reproduce with `python scripts/run_ablation.py` (latency is wall-clock and varies).

| Result | V1 (detection only) | + greedy IoU tracking | Lift (95% CI) | Significance |
|---|:---:|:---:|:---:|:---:|
| **Answer accuracy** | 0.125 (4/32) | **0.812** (26/32) | **+0.688** `[+0.531, +0.844]` | McNemar p = 4.8e-7 |
| **Citation grounding** | 0.625 | **0.875** | **+0.250** `[+0.094, +0.406]` | McNemar p = 0.0078 |

CIs are paired bootstrap (10k resamples, fixed seed); significance is the exact two-sided McNemar test on the discordant pairs (22 questions flipped to correct, none flipped to wrong). Citation grounding is scored at frame level: a cited frame counts if it falls within five frames of a labeled gold frame. There is no bounding-box overlap check. Adding the change-event timeline (V3) gives 0.938 accuracy and 1.00 citation grounding; the full system (V4) ties V3. The full system misses 2 of 32 questions, both designed negatives outside the mock detector's vocabulary. Full tables: [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) · raw stats: [`docs/results/phase6_significance.json`](docs/results/phase6_significance.json).

> **What this does and does not show.** V1 has no trajectories, so it cannot answer trajectory questions at all; the lift shows the tracking stage is connected correctly. It says nothing about how this tracker compares with another tracker, and it is not an estimate of accuracy on real video. The next step is a real-video run; see ["Statistical rigor & limitations"](docs/EVALUATION_REPORT.md#statistical-rigor--limitations) and [NEXT_STEPS.md](NEXT_STEPS.md).

### Scale check — auto-generated synthetic set (n=224)

To bound how the tracking delta behaves at larger `n`, a **QA generator** scripts scenes (labels, colors, motion, entry/exit frames), renders them directly into detections, and derives every gold answer from the same scene script — deterministic seed, `python scripts/run_phase6b_synthetic.py`. It covers 14 scenes with 16 questions each. Because the gold answers come from the same scripts that produce the detections, there is no labeling noise and also no real-video difficulty. It complements the hand-written set; it does not replace it.

| Eval set | n | Answer Δ (V1 → +tracking) | 95% CI | McNemar p |
|---|:---:|:---:|:---:|:---:|
| Hand-written questions (Phase 6, headline) | 32 | **+0.688** | `[+0.531, +0.844]` | 4.8e-7 |
| Auto-generated synthetic (Phase 6b) | 224 | **+0.375** | `[+0.312, +0.438]` | 1.0e-25 |

On this set tracking lifts accuracy from 0.170 to 0.545, and V3 and V4 reach 0.75. The smaller lift is a question-mix effect: the generated set adds categories the deterministic reasoner cannot answer at all (counting, spatial relations — 0.00 in *every* variant) and event questions that need the change-event timeline (V3+), not just tracking. On the tracking-sensitive categories (trajectory / color-binding, n=84) accuracy goes **0.00 → 1.00** with tracking. Per-category tables + raw per-question outcomes: [`docs/results/phase6b_synthetic_scale.md`](docs/results/phase6b_synthetic_scale.md) / [`.json`](docs/results/phase6b_synthetic_scale.json).

---

## Quickstart (30 seconds)

```bash
git clone https://github.com/sandroama/sceneiq.git && cd sceneiq

# Set up environment
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"

# Verify everything (65 tests, ~3s on CPU)
make test

# End-to-end pipeline on a synthetic video (no GPU, no internet)
make smoke

# Reproduce the headline ablation numbers
python scripts/run_ablation.py

# Confidence intervals + McNemar significance on the V1→V2 deltas
python scripts/compute_cis.py

# Scaled ablation on the auto-generated synthetic QA set (n=224)
python scripts/run_phase6b_synthetic.py

# Live demo + API (optional)
make ui    # Streamlit dashboard → http://localhost:8501
make api   # FastAPI service     → http://localhost:8000/docs
```

`make smoke` and `python scripts/run_ablation.py` run fully offline against a synthesized video using the deterministic mock detector + reasoner, so the accuracy and citation numbers reproduce exactly on every run (latency is wall-clock and varies).

---

## Pipeline

```mermaid
flowchart LR
    Video([Video upload]) --> Ingest[Frame sampler<br/>stride · max-frames · resize]

    subgraph Perception
        direction TB
        Det[Detection<br/>mock detector · YOLO wired, not run]
        Seg[Segmentation<br/>SAM 2 wired, not run]
        Track[Tracking<br/>greedy IoU tracker]
        Depth[Depth<br/>Depth Anything v2 wired, not run]
        Det --> Track
        Seg --> Track
    end

    Ingest --> Det
    Ingest --> Seg
    Ingest --> Depth

    subgraph Memory["Scene memory"]
        direction TB
        Traj[Per-object trajectories<br/>first / last frame]
        Events[Change events<br/>appears · disappears · moved]
        Traj --> Events
    end

    Track --> Traj
    Depth --> Traj

    Question([User question]) --> Router[Question router<br/>keyword routes]
    Router --> VLM[Reasoner<br/>rule-based · Qwen2-VL stub]
    Memory --> VLM
    VLM --> Grounding[Evidence collector<br/>track_id · label · frame]
    Grounding --> Answer([Answer + cited frames])

    classDef ml fill:#e1f5ff,stroke:#0288d1,color:#000
    classDef io fill:#fff3e0,stroke:#f57c00,color:#000
    classDef mem fill:#f3e8ff,stroke:#9333ea,color:#000
    class Det,Seg,Track,Depth,VLM ml
    class Video,Question,Answer io
    class Traj,Events mem
```

The ablation toggles tracking, change-event memory, and memory-aware reasoning, so each stage's contribution is measured separately (RQ-G1, above). Segmentation and depth are not part of any measured variant.

---

## What you can ask it

> *Drag-and-drop a video. Type a question. Get an answer with the cited frames.*
>
> The examples below show the kinds of questions the reasoner routes (where did X go, who entered, what was removed). They are illustrations of the target behavior on real footage, not output from this build, which runs the mock detector.

```
"Where did the red backpack go?"
   → "It appears at 00:04 near the table. Person_1 picks it up at 00:17.
      It is placed behind the chair at 00:25.
      Evidence frames: 104, 510, 750."

"Did anyone leave a package unattended?"
   → "Yes. A bag is set down at 00:32 and remains stationary until 02:11
      while no person is within 1.5m of it. Evidence frames: 962, 1280, 3960."

"Was any object removed?"
   → "Yes. The water bottle on the table is present until 00:48 and
      no longer visible after 00:55. Evidence frames: 1450, 1670."
```

---

## Why this project is different

This project is about temporal video understanding: keeping memory of objects over time and answering questions from that memory, with each answer citing the frames it used. The modules sit behind swappable interfaces so each stage's contribution can be measured.

| Module | Status | What it adds |
|---|---|---|
| Detection | Mock detector used in all results; Ultralytics YOLO wired, not run | What objects are in frame |
| Segmentation (SAM 2) | Wired, not run | Promptable masks across video |
| Tracking (greedy IoU) | Working, used in all results | Identity over time (no Kalman filter, appearance model, or occlusion handling) |
| Depth estimation (Depth Anything v2) | Wired, not run | Depth for spatial reasoning |
| Reasoning | Rule-based reasoner working; Qwen2-VL is a stub | Natural-language answers with evidence |
| Citation grounding | Working | Every answer cites frames (scored at frame level, no boxes) |

The main result is the ablation table showing what each memory stage contributes on the synthetic question set (see [Headline results](#headline-results)).

Full RQ definitions: [docs/research_questions.md](docs/research_questions.md). Build order: [BUILD_PLAN.md](BUILD_PLAN.md).

---

## The 4 research questions

- **RQ-G1.** Per-stage ablation: how much do tracking, change events, and memory-aware reasoning add to grounded QA accuracy? → **measured on the synthetic clip:** tracking +69 pp (0.125 → 0.81, a protocol check, since V1 cannot answer trajectory questions), change events a further +13 pp, full system ties V3.
- **RQ-G2.** Citation grounding: of the frames the system cites as evidence, what fraction fall within five frames of a labeled gold frame? → **measured on the synthetic clip: 0.62 → 1.00** as memory is added. No bounding-box check.
- **RQ-G3.** Failure taxonomy: of the questions the system gets wrong, how many are perception vs. tracking vs. reasoning failures? → the full system misses 2 of 32, both designed negatives outside the mock detector's vocabulary, so both are perception-bound. The empty reasoning bucket partly reflects a deterministic reasoner.
- **RQ-G4.** Latency vs. accuracy: at what frame-sampling rate does grounded QA accuracy plateau? → reasoning loop is <0.02 ms/question; the bottleneck is upstream perception. Stride sweep on real video is the remaining work.

---

## What works today

| Module | Status | What it does |
|---|---|---|
| `ingestion/video_loader.py` | ✅ working | OpenCV-backed frame iterator (stride / max-frames / resize) |
| `perception/detection_yolo.py` | wired, not run | Real Ultralytics YOLO wrapper (lazy-loaded; needs internet on first run) |
| `perception/detection_grounding.py` | ✅ working | `MockGroundingDetector`: deterministic mock (fixed seven-label vocabulary, boxes not grounded in pixels) used by smoke, ablation, and dashboard |
| `perception/segmentation_sam2.py` | mock only; SAM 2 not run | `MockSegmenter` (offline) + `SAM2Segmenter` (GPU, never run) behind one interface |
| `perception/tracking_bytetrack.py` | ✅ working | Greedy IoU tracker (file name is historical; this is not ByteTrack): per-class matching, highest confidence first; high-score detections start tracks, low-score ones only extend them; tracks dropped after `max_age` misses. No Kalman filter, appearance model, or Hungarian assignment |
| `perception/depth_estimator.py` | heuristic only; Depth Anything v2 not run | `HeuristicDepthEstimator` offline + `DepthAnythingV2Estimator` GPU (never run) |
| `memory/object_track.py` | ✅ working | Per-track trajectories with first/last frame + n-observations |
| `memory/change_detector.py` | ✅ working | Appears / disappears / moved event timeline |
| `reasoning/vlm_qa.py` | ✅ working (rule-based) | `DeterministicVLMReasoner` (keyword-routed rules) + `Qwen2VLReasoner` stub that raises `NotImplementedError` |
| `reasoning/pipeline.py` | ✅ working | `ScenePipeline` ties detection → memory → reasoner |
| `evaluation/ablation_runner.py` | ✅ working | 4-variant × 32-question ablation → RQ-G1..G4 tables |
| `evaluation/significance.py` | ✅ working | Paired bootstrap CIs + exact McNemar + Wilson intervals on the deltas |
| `evaluation/detection_eval.py` | ✅ working | IoU-based per-class P / R / F1 + mIoU |
| `api/main.py` | ✅ working | `/v1/upload` (multipart) → `/v1/ask` (grounded QA) → `/v1/scene/{id}` |
| `dashboard/app.py` | ✅ working | Drag-and-drop video → trajectories + change events + grounded QA cards |
| `tests/` | ✅ **65 green** | 14 test modules; full sweep in ~2s |

Run `make smoke` to verify the full Phases 1–5 pipeline end-to-end, `python scripts/run_ablation.py` for the Phase 6 numbers, `make test` for the test sweep, and `make ui` for the live dashboard.

---

## Architecture details

The system is a perception → memory → reasoning pipeline. Frames are sampled from the input video and passed to detection (segmentation and depth have interfaces but are not used in the measured pipeline). Detections feed the greedy IoU tracker, which produces per-object trajectories; the change detector turns those trajectories into a timeline of appear / disappear / moved events. A question is routed (keyword heuristics: where / who / removed / unattended / default) to the reasoner (rule-based in every reported result), which reads scene memory and returns a natural-language answer plus an evidence list of `(frame, track_id, label)` tuples for citation grounding.

Each module has an **offline deterministic backend** (used in CI, smoke, and the reproducible ablation) and, for detection, segmentation, depth, and reasoning, a **GPU backend** (Ultralytics YOLO, SAM 2, Depth Anything v2, Qwen2-VL) behind the same interface. Only the offline backends have produced results; the GPU backends are unexercised, and the Qwen2-VL reasoner is a stub.

Deeper docs: [docs/architecture.md](docs/architecture.md) · [docs/USAGE.md](docs/USAGE.md) · [docs/API.md](docs/API.md) · [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

---

## Repository layout

```
sceneiq/
├── README.md, BUILD_PLAN.md, NEXT_STEPS.md, LICENSE, Makefile, pyproject.toml
├── configs/base.yaml          # Hydra config
├── data/                      # gitignored (videos + cached frames)
├── notebooks/                 # exploration
├── tests/                     # pytest (65 tests, 14 modules)
├── scripts/                   # run_perception_smoke.py · run_ablation.py
├── docs/                      # architecture + RQs + EVALUATION_REPORT + per-phase results
├── dashboard/app.py           # Streamlit demo
├── hf_space/                  # Hugging Face Spaces deploy target
├── .github/workflows/ci.yml
└── src/sceneiq/
    ├── ingestion/             # video → frames
    ├── perception/            # detection, segmentation, tracking, depth
    ├── memory/                # per-object trajectories, change detection
    ├── reasoning/             # VLM-based QA + citation grounding
    ├── evaluation/            # ablation runner, detection metrics
    └── api/                   # FastAPI service
```

---

## What this project is NOT

- Not generic object detection. "I trained YOLO on COCO" is too common — the value is in temporal grounding + question answering.
- Not a rigid pipeline. Every module has a per-RQ ablation toggle.

---

## Datasets (planned, not yet used)

- **YouTube-VOS / DAVIS** — video object segmentation
- **MOT17 / MOT20** — multi-object tracking benchmarks
- **Charades / ActivityNet** — action / event recognition
- **Ego4D** — first-person video with rich annotations
- **Custom recordings** — short videos in a room/hallway/parking lot for the demo

None of these datasets has been run. The reproducible ablation in this repo runs on a synthesized smoke video; see [NEXT_STEPS.md](NEXT_STEPS.md) for the plan to harden the headline on real labeled data.

---

## License & credits

MIT (this repo). Datasets retain their own licenses.

**Third-party licenses:** optional model dependencies (wired, not run in any reported result) keep their own terms — notably Ultralytics YOLO (AGPL-3.0), SAM 2 (Apache-2.0), Depth Anything v2 and Qwen2-VL (per their model cards). Nothing is vendored; all are pulled via pip / Hugging Face at install time.

References:
- [SAM 2 — Meta AI, 2024](https://ai.meta.com/research/sam2/) — promptable image + video segmentation
- [GroundingDINO](https://arxiv.org/abs/2303.05499) — open-vocabulary detection (reference only; the repo has a mock detector, not a GroundingDINO backend)
- [ByteTrack](https://arxiv.org/abs/2110.06864) — multi-object tracking (the idea of letting low-score detections extend but not start tracks comes from here; ByteTrack itself is not used)
- [Depth Anything v2](https://depth-anything-v2.github.io/) — monocular depth
- [Qwen2-VL](https://qwenlm.github.io/blog/qwen2-vl/) — VLM for grounded reasoning
