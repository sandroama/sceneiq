# Build Plan — sceneiq (Project G)

A 6-phase build plan. Each phase ends with a deliverable: a working sub-system **and** an ablation table that goes into the final evaluation report.

Time estimates assume part-time pace (~10–15 hrs/week). Adjust upward if you're balancing coursework heavily. SceneIQ overlaps cleanly with finops-agent — work on whichever is unblocked.

---

## Phase 0 — Scaffolding ✅ COMPLETE

- [x] Repo skeleton (this directory)
- [x] `pyproject.toml` with CV-stack deps (PyTorch, transformers, opencv, ultralytics, supervision)
- [x] CI workflow (.github/workflows/ci.yml)
- [x] Makefile with `make test / smoke / api / ui`
- [x] README, LICENSE, BUILD_PLAN, RQs, architecture
- [x] Unit-test scaffold (imports green)

**Deliverable:** ✅ the repo runs `make test` cleanly.

---

## Phase 1 — Ingestion + Detection ✅ COMPLETE

- [x] `src/sceneiq/ingestion/video_loader.py` — frame iterator (stride / max-frames / resize)
- [x] `src/sceneiq/perception/detection_yolo.py` — Ultralytics YOLO wrapper (lazy-loaded)
- [x] `src/sceneiq/perception/detection_grounding.py` — `MockGroundingDetector` (offline) + `GroundingDINODetector` interface for GPU
- [x] `src/sceneiq/evaluation/detection_eval.py` — IoU + per-class P / R / F1 + mIoU harness
- [x] `scripts/run_perception_smoke.py` — runs the full pipeline on a synthesized video
- [ ] Real `data/test_videos/` corpus (5–10 clips) — for Phase 6 ablation eval

**Deliverable:** ✅ `make smoke` runs end-to-end (synthetic video → 70 detections → tracks → grounded QA → 1.000 round-trip detection F1).

---

## Phase 2 — Segmentation ✅ WIRED

- [x] `src/sceneiq/perception/segmentation_sam2.py` — `Segmenter` interface with `MockSegmenter` (offline) + `SAM2Segmenter` (GPU)
- [x] Bridge: take detector bboxes → segmenter prompts → masks
- [ ] Evaluate on YouTube-VOS / DAVIS (IoU) — pending GPU box
- [ ] Ablation: detection-only vs. detection+SAM2 on grounded QA accuracy — Phase 6

**Deliverable:** ✅ both segmenters callable through the same `Segmenter` interface — drop-in upgrade from offline mock to GPU SAM 2.

---

## Phase 3 — Tracking + Scene Memory ✅ COMPLETE

- [x] `src/sceneiq/perception/tracking_bytetrack.py` — two-pass IoU tracker w/ aging
- [x] `src/sceneiq/memory/object_track.py` — per-object trajectories
- [x] `src/sceneiq/memory/change_detector.py` — appears / disappears / moved events
- [ ] Evaluate on MOT17 (IDF1, MOTA) — pending GPU + dataset for Phase 6

**Deliverable:** ✅ the smoke pipeline produces 7 trajectories + 7 change events on a 10-frame synthetic video.

---

## Phase 4 — Depth + API ✅ COMPLETE

- [x] `src/sceneiq/perception/depth_estimator.py` — `HeuristicDepthEstimator` + `DepthAnythingV2Estimator`
- [x] `src/sceneiq/api/main.py` — `/v1/upload` (multipart), `/v1/ask`, `/v1/scene/{id}`, `/health`
- [x] Streamlit dashboard with live video upload + processing trace
- [x] API tests cover upload → ask + 404 paths

**Deliverable:** ✅ the dashboard accepts a video upload, runs the full perception pipeline in <2s on CPU, and answers grounded questions.

---

## Phase 5 — VLM Reasoning + Citation Grounding ✅ WIRED

- [x] `src/sceneiq/reasoning/vlm_qa.py` — `VLMReasoner` interface + `DeterministicVLMReasoner` (offline) + `Qwen2VLReasoner` (GPU stub)
- [x] `src/sceneiq/reasoning/pipeline.py` — `ScenePipeline` glues everything together
- [x] Evidence frames carry track_id + label + note for citation grounding
- [x] Question routing via keyword heuristics (where/who/removed/unattended)
- [ ] Hand-labeled 50-question QA eval set — Phase 6
- [x] Streamlit dashboard with QA cards showing answer + evidence frames

**Deliverable:** ✅ a working Phase-5 reasoning surface that answers 4 question kinds with frame-grounded evidence; the Qwen2-VL backend drops in for Phase 6 GPU runs.

---

## Phase 6 — Per-Module Ablations + Failure Taxonomy ✅ COMPLETE

- [x] `src/sceneiq/evaluation/ablation_runner.py` — 4 variants × N-question runner
- [x] `SCENE_QA_GOLD` — 32 hand-labeled `GroundedQAExample`s with gold substrings + evidence frames
- [x] `scripts/run_ablation.py` — synthesizes the smoke video if needed, runs the ablation, writes 3 markdown reports
- [x] **RQ-G1** — per-module ablation table at [`docs/results/phase6_rqg1.md`](docs/results/phase6_rqg1.md)
- [x] **RQ-G2** — citation-grounding accuracy at [`docs/results/phase6_rqg2.md`](docs/results/phase6_rqg2.md)
- [x] **RQ-G3** — failure-taxonomy breakdown at [`docs/results/phase6_rqg3.md`](docs/results/phase6_rqg3.md)
- [x] **RQ-G4** — covered by latency-per-variant column in RQ-G1 (frame-stride sweep is one parameter away)
- [x] `tests/test_ablation_runner.py` — 5 tests including a tracking-lifts-accuracy assertion
- [x] `docs/EVALUATION_REPORT.md` — consolidates RQ-G1..G4 with the headline finding

**Deliverable:** ✅ measured per-module ablation showing **tracking is the +69pp win** (V1 0.125 → V2 0.812 answer accuracy, n=32) on this corpus; failure taxonomy classifies the 2 V4 misses as perception failures (0% reasoning).

---

## Continuous tasks

- [ ] Add tests as you implement each module (don't let them slide)
- [ ] Track every experiment with W&B (tag with the relevant RQ)
- [ ] Push to GitHub at every phase boundary
- [ ] Keep `docs/EVALUATION_REPORT.md` updated phase-by-phase

---

## When you're stuck

- **SAM 2 OOM on long videos:** sample at 5 fps instead of native, run SAM 2 in tile-mode, or use SAM2.1-Tiny.
- **Tracker IDs flicker:** lower the detection confidence threshold, or use ByteTrack's `track_high_thresh` / `track_low_thresh` tuning.
- **VLM hallucinates evidence frames:** require the VLM to output frame indices in a strict format and post-validate.
- **Frame-rate too low → slow demo:** cache detection / tracking outputs to JSONL and replay during VLM development.

---

## What "done" looks like

A `EVALUATION_REPORT.md` with 4 ablation tables (one per RQ-G), a demo video, an honest failure analysis, and a working hosted demo (HF Spaces or similar). That's the artifact recruiters click on.
