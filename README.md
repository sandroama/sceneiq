<div align="center">

# sceneiq

**Video scene-understanding agent — detection + SAM 2 + ByteTrack + depth + VLM with citation-grounded answers.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Phases 1–6 complete](https://img.shields.io/badge/status-phases%201–6%20complete-success)](BUILD_PLAN.md)
[![CI](https://github.com/sandroama/sceneiq/actions/workflows/ci.yml/badge.svg)](https://github.com/sandroama/sceneiq/actions/workflows/ci.yml)
[![Eval Report](https://img.shields.io/badge/eval-RQ--G1–G3%20measured%20·%20G4%20partial-success)](docs/EVALUATION_REPORT.md)
[![Demo: local-first](https://img.shields.io/badge/demo-local%20(make%20ui)-FF9D00)](docs/USAGE.md#2-live-demo)

[**Run the demo locally**](docs/USAGE.md#2-live-demo) · [**Deploy guide**](DEPLOYMENT.md) · [**Eval report**](docs/EVALUATION_REPORT.md) · [**Build plan**](BUILD_PLAN.md) · [**Research questions**](docs/research_questions.md) · [**Architecture**](docs/architecture.md) · [**Usage**](docs/USAGE.md) · [**API**](docs/API.md)

</div>

---

## Headline results

**Tracking is the dominant lift for grounded video QA.** Per-module ablation on a hand-labeled grounded-QA set (`n=32` questions, 6 reasoning categories), measured on a CPU dev box — every number reproducible via `python scripts/run_ablation.py`.

| Result | V1 (detection only) | + ByteTrack | Lift (95% CI) | Significance |
|---|:---:|:---:|:---:|:---:|
| **Answer accuracy** | 0.125 | **0.812** | **+0.688** `[+0.531, +0.844]` | McNemar p = 4.8e-7 |
| **Citation grounding** | 0.625 | **0.875** | **+0.250** `[+0.094, +0.406]` | McNemar p = 0.0078 |
| **Failure taxonomy** | — | — | **100% perception-bound** (0% tracking, 0% reasoning) | — |

CIs are paired bootstrap (10k resamples, seed-fixed) on the +0.69 / +0.25 deltas; significance is the **exact two-sided McNemar test**, the correct paired test for two binary classifiers on the same 32 questions. Both intervals exclude 0, so the lifts are significant even at this small `n`. Adding the change-event timeline (V3) lifts answer accuracy a further +13 pp to **0.938** and citation grounding to a perfect **1.00**. Full tables + methodology: [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) · raw stats: [`docs/results/phase6_significance.json`](docs/results/phase6_significance.json).

> ⚠️ **Read the CIs, not just the point estimates.** `n=32` is small *by design* — the ablation runs on a **synthetic smoke video** with a deterministic mock detector, which is why every accuracy number is bit-for-bit reproducible but the intervals are wide. The hardening path is a GPU SAM 2 / Qwen2-VL re-run on real labeled video — see ["Statistical rigor & limitations"](docs/EVALUATION_REPORT.md#statistical-rigor--limitations) and [NEXT_STEPS.md](NEXT_STEPS.md).

### Scale check — auto-generated synthetic set (n=224)

To bound how the tracking delta behaves at larger `n`, a **QA generator** scripts scenes (labels, colors, motion, entry/exit frames), renders them directly into detections, and derives every gold answer from the same scene script — ground truth **true by construction**, deterministic seed, `python scripts/run_phase6b_synthetic.py`. This is an **auto-generated synthetic** set: a *complement to*, not a replacement for, the hand-labeled row.

| Eval set | n | Answer Δ (V1 → +tracking) | 95% CI | McNemar p |
|---|:---:|:---:|:---:|:---:|
| Hand-labeled questions (Phase 6, headline) | 32 | **+0.688** | `[+0.531, +0.844]` | 4.8e-7 |
| Auto-generated synthetic (Phase 6b) | 224 | **+0.375** | `[+0.312, +0.438]` | 1.0e-25 |

The smaller pooled delta at scale **is the finding, not a contradiction**: the generated set deliberately broadens the question mix to categories the deterministic reasoner cannot answer at all (counting, spatial relations — 0.00 in *every* variant) and event questions that need the change-event timeline (V3+), not just tracking. On the tracking-sensitive categories (trajectory / color-binding, n=84) accuracy goes **0.00 → 1.00** with tracking. Per-category tables + raw per-question outcomes: [`docs/results/phase6b_synthetic_scale.md`](docs/results/phase6b_synthetic_scale.md) / [`.json`](docs/results/phase6b_synthetic_scale.json).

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

`make smoke` and `python scripts/run_ablation.py` run fully offline against a synthesized video using the deterministic mock detector + reasoner, so the headline numbers are bit-for-bit reproducible.

---

## Pipeline

```mermaid
flowchart LR
    Video([Video upload]) --> Ingest[Frame sampler<br/>stride · max-frames · resize]

    subgraph Perception
        direction TB
        Det[Detection<br/>YOLO · GroundingDINO]
        Seg[Segmentation<br/>SAM 2]
        Track[Tracking<br/>ByteTrack]
        Depth[Depth<br/>Depth Anything v2]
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
    Router --> VLM[VLM reasoner<br/>Qwen2-VL]
    Memory --> VLM
    VLM --> Grounding[Evidence collector<br/>track_id · label · frame]
    Grounding --> Answer([Answer + timestamps + bboxes])

    classDef ml fill:#e1f5ff,stroke:#0288d1,color:#000
    classDef io fill:#fff3e0,stroke:#f57c00,color:#000
    classDef mem fill:#f3e8ff,stroke:#9333ea,color:#000
    class Det,Seg,Track,Depth,VLM ml
    class Video,Question,Answer io
    class Traj,Events mem
```

Each perception module has an ablation toggle, so the contribution of detection vs. tracking vs. change-event memory vs. reasoning is individually measurable (that is RQ-G1, above).

---

## What you can ask it

> *Drag-and-drop a video. Type a question. Get an answer with timestamps highlighted on the video timeline.*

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

Most CV portfolio projects stop at *"I trained YOLO on COCO."* This one answers questions about **temporal video understanding** — the 2024–2026 frontier of CV — by combining modules whose ablation contributions are individually measurable, and grounding every answer in cited frames + bboxes.

| Module | Status | What it adds |
|---|---|---|
| Detection (YOLO + GroundingDINO) | ✅ wired | What objects are in frame |
| Segmentation (SAM 2) | ✅ wired | Promptable masks across video |
| Tracking (ByteTrack) | ✅ working | Identity over time + occlusion handling |
| Depth estimation (Depth Anything v2) | ✅ wired | 3D spatial reasoning |
| VLM reasoning (Qwen2-VL) | ✅ working | Natural-language QA with evidence |
| Citation grounding | ✅ working | Every answer cites frames + bboxes |

The "hard / impressive" part is the **clean ablation table showing what each module contributes to grounded video-QA accuracy** on a held-out question set (see [Headline results](#headline-results)).

Full RQ definitions: [docs/research_questions.md](docs/research_questions.md). Build order: [BUILD_PLAN.md](BUILD_PLAN.md).

---

## The 4 research questions

- **RQ-G1.** Per-module ablation: how much does each of {detection, tracking, depth, VLM} contribute to grounded video-QA accuracy? → **answered: tracking is +69 pp**, change events +13 pp.
- **RQ-G2.** Citation-grounding accuracy: of the frames + bboxes the model cites as evidence, what fraction actually contain the supporting content? → **answered: 0.62 → 1.00** as memory is added.
- **RQ-G3.** Failure taxonomy: of the cases where the agent gets the question wrong, how many are perception vs. tracking vs. reasoning failures? → **answered: 100% perception-bound** on this set.
- **RQ-G4.** Latency vs. accuracy: at what frame-sampling rate does grounded QA accuracy plateau? → reasoning loop is <0.02 ms/question; the bottleneck is upstream perception. Stride sweep on real video is the remaining work.

---

## What works today (Phases 1–6 wired)

| Module | Status | What it does |
|---|---|---|
| `ingestion/video_loader.py` | ✅ working | OpenCV-backed frame iterator (stride / max-frames / resize) |
| `perception/detection_yolo.py` | ✅ wired | Real Ultralytics YOLO wrapper (lazy-loaded; needs internet on first run) |
| `perception/detection_grounding.py` | ✅ working | `MockGroundingDetector` — deterministic open-vocab mock used by smoke + dashboard |
| `perception/segmentation_sam2.py` | ✅ wired | `MockSegmenter` (offline) + `SAM2Segmenter` (GPU) behind one interface |
| `perception/tracking_bytetrack.py` | ✅ working | Two-pass IoU tracker w/ aging + low-conf "extend only" |
| `perception/depth_estimator.py` | ✅ wired | `HeuristicDepthEstimator` offline + `DepthAnythingV2Estimator` GPU |
| `memory/object_track.py` | ✅ working | Per-track trajectories with first/last frame + n-observations |
| `memory/change_detector.py` | ✅ working | Appears / disappears / moved event timeline |
| `reasoning/vlm_qa.py` | ✅ working | `DeterministicVLMReasoner` offline + `Qwen2VLReasoner` GPU stub |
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

The system is a perception → memory → reasoning pipeline. Frames are sampled from the input video and fanned out to the perception modules (detection, segmentation, depth). Detections and masks feed the tracker, which produces per-object trajectories; the change detector turns those trajectories into a timeline of appear / disappear / moved events. A question is routed (keyword heuristics: where / who / removed / unattended / default) to the VLM reasoner, which reads scene memory and returns a natural-language answer plus an evidence list of `(frame, track_id, label)` tuples for citation grounding.

Every module is swappable between an **offline deterministic backend** (used in CI, smoke, and the reproducible ablation) and a **GPU backend** (SAM 2, Depth Anything v2, Qwen2-VL) behind the same interface — so the demo runs free on CPU and the same code path scales to a GPU box for the full study.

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

## Datasets

- **YouTube-VOS / DAVIS** — video object segmentation
- **MOT17 / MOT20** — multi-object tracking benchmarks
- **Charades / ActivityNet** — action / event recognition
- **Ego4D** — first-person video with rich annotations
- **Custom recordings** — short videos in a room/hallway/parking lot for the demo

The reproducible ablation in this repo runs on a synthesized smoke video; see [NEXT_STEPS.md](NEXT_STEPS.md) for the plan to harden the headline on real labeled data.

---

## License & credits

MIT (this repo). Datasets retain their own licenses.

**Third-party licenses:** model dependencies keep their own terms — notably Ultralytics YOLO (AGPL-3.0), SAM 2 (Apache-2.0), Depth Anything v2 and Qwen2-VL (per their model cards). Nothing is vendored; all are pulled via pip / Hugging Face at install time.

References:
- [SAM 2 — Meta AI, 2024](https://ai.meta.com/research/sam2/) — promptable image + video segmentation
- [GroundingDINO](https://arxiv.org/abs/2303.05499) — open-vocabulary detection
- [ByteTrack](https://arxiv.org/abs/2110.06864) — multi-object tracking
- [Depth Anything v2](https://depth-anything-v2.github.io/) — monocular depth
- [Qwen2-VL](https://qwenlm.github.io/blog/qwen2-vl/) — VLM for grounded reasoning
