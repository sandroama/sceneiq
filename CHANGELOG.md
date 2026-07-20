# Changelog

All notable changes to **sceneiq** will be documented here.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Changed — docs/measurement reconciliation + corpus template (2026-07-18)

- **`docs/research_questions.md` reconciled with the shipped study.** Each RQ
  now carries an "As measured" block stating what Phase 6/6b actually did and
  where it deviates from the original plan: 4 variants not 5 (segmentation/
  depth create no answer routes for the deterministic reasoner), n=32 on one
  synthetic video not 50 questions on 5, citation scoring is frame-level
  ±5 (no bbox IoU), RQ-G3 bucketing is automated cross-variant pairing, and
  RQ-G4's stride sweep is explicitly *not yet run* (gated on real video +
  GPU) — the deliverables table now shows `phase6_rqg4.md` as pending instead
  of implying it exists. README eval badge updated to "RQ-G1–G3 measured ·
  G4 partial" to match.
- **Fixed stale variant ladder in `ablation_runner` module docstring** — it
  described V3 as "+depth"; the implemented V3 is "+change events".
- **QA-corpus contract now documented + templated (schema-only, no video).**
  New `docs/qa_corpus_template.json` (2 clips × 3 questions, placeholder
  hashes, both provenance modes shown) as the copy-me starting point for
  NEXT_STEPS Lane A; new USAGE §7 documents `sceneiq-validate-corpus` and the
  manifest schema; new test pins the shipped template to schema 1.0
  (fast suite 64 → **65 tests**; badges/counts updated).
- **`hf_space/README.md` un-staled** — it still claimed "Phase 0 placeholder
  UI"; it now describes the actual Phases 1–6 CPU demo. Verified
  `hf_space/requirements.txt` (`-e ..[ui]`) covers all real imports of the
  Space entrypoint + dashboard (streamlit, pandas, sceneiq).

### Fixed — evaluation correctness hardening (2026-07-15)

- **RQ-G3 failure taxonomy no longer keys on question text.** The taxonomy in
  `ablation_runner._render_rqg3` used to bucket V4 misses via a
  question-text→variant map, so duplicate question texts (the same template
  asked of several clips — exactly what the planned real-video corpus does)
  silently collapsed into one entry *and* could cross-pair one clip's V4 miss
  with another clip's V1 outcome. Outcomes are now paired by row order within
  each variant. The committed `docs/results/phase6_rqg3.md` is unchanged
  (verified: re-render reproduces it bit-for-bit — the n=32 set has unique
  question texts); regression test
  `test_rqg3_taxonomy_does_not_collapse_duplicate_question_texts` fails on the
  old logic (counted 1 miss instead of 2, mislabeled the buckets).
- **`wilson_interval` now rejects `successes` outside `[0, n]`** instead of
  silently returning an interval centered above 1.0 (or below 0).
- **Reproducibility claim narrowed to what the code actually checks.**
  `docs/EVALUATION_REPORT.md`, `evaluation/significance.py` and the README said
  a re-run reproduces `phase6_ablation.json` "bit-for-bit". It does not: the
  `latency_avg_ms` field is wall-clock and drifts between runs (verified by
  re-render). Every *accuracy* field does reproduce exactly, and that is all
  `compute_cis.py::_assert_reproduces_committed` asserts (to 1e-9) — the docs
  now say so.
- Tests 59 → **64**: the rqg3 regression test plus boundary tests on the
  statistics path (Wilson input validation and zero-successes lower bound,
  McNemar direction symmetry guarding the `min(b, c)` shortcut, bootstrap
  rejection of empty/mismatched paired inputs).

### Added — Phase 6b: tracking ablation at scale (auto-generated synthetic QA)

- `evaluation/synthetic_qa.py` — deterministic QA generator over scripted
  scenes (labels+colors, motion, entry/exit frames) rendered directly to
  `FrameDetections`; gold answers derived from the same scene scripts, so
  ground truth is true by construction. 14 scenes × 16 questions = **n=224**
  across 7 categories (trajectory, color-binding, absent-negative, counting,
  spatial, entry-event, removal-event).
- `scripts/run_phase6b_synthetic.py` — runs all 4 variants on the generated
  set and reuses the hardening-pass stats (paired bootstrap CI + exact
  McNemar + Wilson) → `docs/results/phase6b_synthetic_scale.{json,md}`.
  V1→V2 answer delta at scale: **+0.375** `[+0.312, +0.438]`, p=1.0e-25
  (vs +0.688 on the hand-labeled n=32 — a question-mix effect, documented
  in the report; tracking-sensitive categories go 0.00 → 1.00).
- `GroundedQAExample.forbidden_substrings` (default `()`, committed n=32
  scoring unchanged) — lets designed negatives assert the answer does *not*
  hallucinate an absent label.
- `tests/test_synthetic_qa.py` — 3 tests: generator determinism + n≥200,
  drift guard against the committed `phase6b_synthetic_scale.json`, and the
  construction guarantee (trajectory questions fail V1 / pass V2).

### Added — statistical rigor

- `evaluation/significance.py` — paired bootstrap CIs, exact (binomial)
  McNemar test, and Wilson score intervals over the ablation's paired
  per-question outcomes.
- `scripts/compute_cis.py` — re-runs the deterministic ablation, asserts it
  reproduces `phase6_ablation.json` bit-for-bit, then emits
  `docs/results/phase6_significance.json` with 95% CIs + McNemar p-values on
  the V1→V2 deltas.
- `tests/test_significance.py` — 7 tests (Wilson/McNemar/bootstrap units +
  integration against the real ablation).

### Documentation

- `docs/EVALUATION_REPORT.md` — new "Statistical rigor & limitations" section
  (n=32, bootstrap CIs, McNemar, synthetic-video caveat, GPU re-run path).
- `README.md` — headline table now carries 95% CIs + McNemar p-values.
- `docs/USAGE.md` — practical cookbook (curl examples, dashboard tour).
- `docs/API.md` — human-readable endpoint reference (companion to `openapi.json`).
- `docs/DEVELOPMENT.md` — repo layout, swap guides, debug paths, state-store scope notes.

---

## [0.1.0] — 2026-04-30 — Phases 1–6 complete

### Added — perception

- `perception/detection_yolo.py` — YOLO detector wrapper (lazy-loaded weights).
- `perception/detection_grounding.py` — Grounding DINO open-vocab detector (drop-in).
- `perception/segmentation_sam2.py` — SAM 2 mask refinement.
- `perception/tracking_bytetrack.py` — ByteTrack frame-to-frame association.
- `perception/depth_estimator.py` — Depth Anything monocular depth.
- `perception/schemas.py` — Pydantic schemas for `Detection`, `Track`, `ChangeEvent`.

### Added — memory

- `memory/object_track.py` — track-id stitching + per-track depth statistics.
- `memory/change_detector.py` — semantic enter/exit/transform events.

### Added — reasoning

- `reasoning/pipeline.py` — binds perception + memory + VLM into the `Pipeline` class.
- `reasoning/vlm_qa.py` — VLM contract (`StubVLM` for tests, `QwenVL` for prod).

### Added — service

- `api/main.py` — FastAPI service (`/health`, `/v1/upload`, `/v1/ask`, `/v1/scene/{id}`).
- `dashboard/app.py` — Streamlit demo (4 tabs).

### Added — evaluation

- `evaluation/ablation_runner.py` — V1 (detection only) → V2 (+tracking) → V3 (+events) → V4 (+VLM).
- `evaluation/detection_eval.py` — IoU-based detection metrics.
- `scripts/run_ablation.py` — emits `docs/results/phase6_ablation.json` + per-RQ summaries.

### Measured

> Numbers below match the committed `docs/results/phase6_ablation.json`
> (n=32 question set, re-run 2026-05-05).

- **Phase 6**: tracking is the +69pp win — V1 0.125 → V2 0.8125 answer
  accuracy (paired bootstrap 95% CI [+0.531, +0.844]; exact McNemar
  p = 4.8e-7). Adding change events (V3) lifts a further +13pp to 0.9375.
- **Phase 6**: citation grounding +0.25 from V1 → V2 (0.625 → 0.875;
  bootstrap 95% CI [+0.094, +0.406]; exact McNemar p = 0.0078); change
  events close the gap to a perfect 1.00.
- **Phase 6**: failure taxonomy is 100% perception, 0% reasoning
  (the 2 V4 misses are absent-label designed negatives).

### Tests

- 51 fast tests across detection, tracking, depth, memory, pipeline,
  ablation, and significance (CIs / McNemar).

### Infrastructure

- `pyproject.toml` pinned, `.python-version` set, Hydra configs, Loguru logging.
- HF Spaces config + `DEPLOYMENT.md`.
- CI workflow at `.github/workflows/ci.yml`.

---

## [0.0.1] — 2026-04-12 — Phase 0 scaffold

- Repo skeleton mirroring `finops-agent`.
- Pydantic-style schemas for detections + bboxes.
- Frame-iterator (real OpenCV-backed loader).
- YOLO detector wrapper (lazy-loaded).
- FastAPI scaffold + Streamlit placeholder.
- Test suite + CI workflow.
- Synthetic-video smoke test (no network needed).
- HF Spaces config + `DEPLOYMENT.md`.
