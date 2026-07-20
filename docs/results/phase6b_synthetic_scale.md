# Phase 6b — tracking ablation at scale (auto-generated synthetic QA)

**Provenance:** AUTO-GENERATED SYNTHETIC grounded-QA set — scripted scenes rendered directly to FrameDetections; gold answers derived from the same scene scripts (true by construction). Complement to, not replacement for, the hand-labeled n=32 set (phase6_significance.json).

Generator: 14 scripted scenes × 16 questions = **n = 224**, seed `20260715`, fully deterministic. Reproduce with `python scripts/run_phase6b_synthetic.py`.

## Variant summaries

| Variant | Answer acc | Citation acc |
|---|---|---|
| V1_detection_only | 0.170 | 0.420 |
| V2_with_tracking | 0.545 | 0.795 |
| V3_with_change_events | 0.750 | 1.000 |
| V4_full | 0.750 | 1.000 |

## V1 → V2 (tracking) paired statistics

Paired bootstrap (10,000 resamples, seed 20260602) + exact two-sided McNemar — same machinery as the n=32 hardening pass.

| Metric | V1 | V2 | Δ | 95% CI | McNemar p | discordant (b, c) |
|---|---|---|---|---|---|---|
| Answer accuracy | 0.170 | 0.545 | **+0.375** | [+0.312, +0.438] | 1.03e-25 | (0, 84) |
| Citation grounding | 0.420 | 0.795 | **+0.375** | [+0.312, +0.438] | 1.03e-25 | (0, 84) |

## Per-category answer accuracy

| Category | n | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|
| absent_negative | 28 | 1.00 | 1.00 | 1.00 | 1.00 |
| color_binding | 28 | 0.00 | 1.00 | 1.00 | 1.00 |
| counting | 28 | 0.00 | 0.00 | 0.00 | 0.00 |
| entry_event | 28 | 0.00 | 0.00 | 1.00 | 1.00 |
| removal_event | 28 | 0.36 | 0.36 | 1.00 | 1.00 |
| spatial | 28 | 0.00 | 0.00 | 0.00 | 0.00 |
| trajectory | 56 | 0.00 | 1.00 | 1.00 | 1.00 |

## Reading this next to the n=32 hand-labeled result

- The hand-labeled set (n=32) measured the tracking delta at **+0.688**; this synthetic scaled set (n=224) measures **+0.375**. The gap is a question-mix effect, not a contradiction: this set deliberately includes categories the deterministic reasoner cannot answer at all (counting, spatial — 0.00 in *every* variant) and event categories that need the change-event timeline (V3+), not just tracking. On the tracking-sensitive categories (trajectory / color-binding) the lift is far larger than the pooled delta — see the per-category table.
- Ground truth here is exact by construction (gold strings and evidence frames come from the scene scripts stored in the JSON), so there is no labeling noise — but also no real-video difficulty: detections are scripted, not detected. The n=32 set stays the primary headline; this set bounds how the delta behaves as the question mix broadens.
- Raw per-question outcomes (all 4 variants × every question, with answers) and the full scene scripts are in `phase6b_synthetic_scale.json`.
