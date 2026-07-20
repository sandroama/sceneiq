# Research Questions — sceneiq

This file is the *contract* for what the project must answer. Every ablation
table in `docs/results/` exists to address one of these. If a piece of work
doesn't help answer one of these RQs, it's scope creep.

> **Status note (reconciled 2026-07-18).** Each RQ below keeps its original
> hypothesis/method as written at project start, followed by an **As measured**
> block describing what the shipped Phase 6/6b study actually did — where the
> implementation deliberately deviates from the original plan, the deviation is
> stated rather than papered over. The measured study is the `n=32`
> hand-labeled set (plus an `n=224` auto-generated synthetic scale check) on a
> synthesized smoke video with deterministic mock perception — a controlled
> study of the memory/reasoning stack, not a real-video benchmark. See
> [EVALUATION_REPORT.md](EVALUATION_REPORT.md) for full tables and caveats.

---

## RQ-G1. Per-module ablation: which modules contribute to grounded video QA?

**Hypothesis:** Each of {detection, segmentation, tracking, depth, VLM} adds
measurable accuracy on a held-out grounded-QA test set. Some modules will
contribute much more than others; the goal is to quantify.

**Original method (planned):**
- Build a 50-question hand-labeled grounded-QA test set across 5 short videos.
- Evaluate 5 system variants (detection → +SAM 2 → +tracking → +depth → +scene graph).
- Report per-variant: answer accuracy, citation precision, latency per question.

**Pass criterion:** identify ≥1 module whose ablation drops accuracy by >5 absolute pts.

**As measured (Phase 6, 2026-05-05 · Phase 6b, 2026-07-15):** ✅ **answered — pass criterion met.**
- Set: `n=32` hand-labeled questions (`SCENE_QA_GOLD`, 6 categories) on **one
  synthesized smoke video**, not 50 questions on 5 videos. A second,
  auto-generated synthetic set (`n=224`, Phase 6b) checks the delta at scale.
- Variants as implemented (4, not 5 — segmentation and depth do not create new
  answer routes for the deterministic reasoner, so they are not separate rungs):
  - `V1_detection_only` · `V2_with_tracking` (ByteTrack) ·
    `V3_with_change_events` · `V4_full`
- Result: **tracking is the dominant lift** — answer accuracy 0.125 → 0.812
  (+0.688, 95% CI [+0.531, +0.844], exact McNemar p = 4.8e-7); change events
  add +0.125 to 0.938. At n=224 the pooled tracking delta is +0.375
  [+0.312, +0.438] because the broader question mix includes categories
  tracking alone can't win. Tables: [`results/phase6_rqg1.md`](results/phase6_rqg1.md),
  [`results/phase6b_synthetic_scale.md`](results/phase6b_synthetic_scale.md).

---

## RQ-G2. Citation-grounding accuracy

**Hypothesis:** A VLM that's prompted to output frame indices + bboxes can be
made to cite *correct* evidence — but at <100% rate. The goal is to measure
that rate honestly.

**Original method (planned):**
- For each generated answer, the VLM also outputs a list of (frame_index, bbox)
  citations, checked against gold frames ±2 with bbox IoU ≥ 0.3.
- Report: citation precision, citation recall, and F1.

**Pass criterion:** report a number, no matter what it is. Honest is the goal.

**As measured (Phase 6):** ✅ **answered, with a simpler check than planned.**
- The implemented scorer checks **frame-level** citations only: a cited frame
  must fall within **±5 frames** of a hand-labeled gold-evidence frame
  (`_score(..., frame_tol=5)` in `evaluation/ablation_runner.py`). There is
  **no bbox-IoU check** — the deterministic reasoner cites
  `(frame, track_id, label)` evidence, not bboxes — and the reported metric is
  a single per-question citation-grounding accuracy, not a P/R/F1 triple.
- Result: 0.625 (V1) → 0.875 (+tracking, Δ +0.250 [+0.094, +0.406],
  McNemar p = 0.0078) → **1.00** (V3/V4). Table:
  [`results/phase6_rqg2.md`](results/phase6_rqg2.md).
- The stricter bbox-IoU criterion becomes meaningful only with a real VLM
  emitting bbox citations — it moves to the GPU re-run (NEXT_STEPS Lane B).

---

## RQ-G3. Failure taxonomy

**Hypothesis:** Failures break down predictably into perception / tracking /
reasoning categories — and the proportions tell us where to invest next.

**Original method (planned):**
- Manually categorize every wrong answer in the held-out QA set into
  perception / tracking / reasoning failures.
- Report the % breakdown and document 2 illustrative examples per category.

**Pass criterion:** the breakdown is reported; the user-facing roadmap section
in the README highlights the dominant category.

**As measured (Phase 6):** ✅ **answered.**
- Categorization is **automated by cross-variant pairing** (per-question
  outcomes paired by row order per variant), not manual: V1-also-failed →
  perception; V1-passed-V2-failed → tracking; else reasoning.
- Result: V4 misses 2 of 32 questions, both designed negatives probing labels
  outside the mock detector vocabulary — **100% perception-bound, 0%
  tracking, 0% reasoning**. Table: [`results/phase6_rqg3.md`](results/phase6_rqg3.md).
- Expected to shift: the reasoning bucket is empty partly *because* the
  reasoner is deterministic; a real Qwen2-VL run should populate it.

---

## RQ-G4. Latency vs. accuracy under frame-sampling stride

**Hypothesis:** there's a sweet spot — a frame-stride above which accuracy
collapses, below which we're wasting compute.

**Original method (planned):**
- Vary frame-stride ∈ {1, 5, 10, 20, 60} on the QA test set.
- At each stride: end-to-end latency, peak VRAM, answer accuracy.
- Plot the accuracy × latency Pareto frontier.

**Pass criterion:** identify the recommended stride for the demo (highest
accuracy at <2s/question latency on a single A100 / H100).

**As measured:** ⚠️ **partially answered — stride sweep not yet run.**
- What is measured: per-variant reasoning-loop latency on CPU — all variants
  answer in **<0.02 ms/question** on the synthetic video, so the bottleneck is
  upstream perception, not the reasoning loop.
- The stride sweep is **gated on real video + GPU backends**: on the 30-frame
  synthetic clip with a mock detector that fires on every frame, stride cannot
  trade accuracy against compute in any meaningful way, and VRAM/GPU-latency
  numbers cannot be measured on CPU. `run_ablation()` already accepts a
  `stride` parameter, so the sweep re-runs unchanged once real clips exist
  (NEXT_STEPS Lane C). No `phase6_rqg4.md` exists yet, by design.

---

## How RQs map to deliverables

| RQ | Phase | Deliverable file | Status |
|---|---|---|---|
| RQ-G1 | Phase 6 | [`results/phase6_rqg1.md`](results/phase6_rqg1.md) | ✅ measured (n=32) |
| RQ-G1 scale check | Phase 6b | [`results/phase6b_synthetic_scale.md`](results/phase6b_synthetic_scale.md) | ✅ measured (n=224, synthetic) |
| RQ-G2 | Phase 6 | [`results/phase6_rqg2.md`](results/phase6_rqg2.md) | ✅ measured (frame-level, no bbox IoU) |
| RQ-G3 | Phase 6 | [`results/phase6_rqg3.md`](results/phase6_rqg3.md) | ✅ measured (automated pairing) |
| RQ-G4 | pending | `results/phase6_rqg4.md` *(not yet created)* | ⚠️ gated on real video + GPU |

The consolidated report — [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md) —
assembles the measured RQs into a single narrative with the headline ablation
table, bootstrap CIs, and the exact McNemar significance tests.
