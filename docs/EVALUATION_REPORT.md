# sceneiq — Evaluation Report

> Consolidated results across all phases. Phases 1-5 captured 2026-04-28;
> Phase 6 ablation re-run **2026-05-05** on the expanded n=32 question set
> spanning 6 reasoning categories. CPU-only macOS dev box. Every number is
> reproducible from `make smoke`, `python scripts/run_ablation.py`, and
> `python scripts/compute_cis.py` (confidence intervals + significance).
>
> **Sample size is small (`n = 32`) by design** — the ablation runs on a
> synthetic smoke video so it stays bit-for-bit reproducible offline. The
> [Statistical rigor & limitations](#statistical-rigor--limitations) section
> reports bootstrap CIs + an exact McNemar test on the headline deltas and is
> the honest companion to the point estimates below.

---

## TL;DR

| RQ | Verdict |
|---|---|
| **RQ-G1** — Per-module ablation: which modules contribute to grounded video QA? | **Tracking is the headline win** — +69 absolute points (V1: 0.12 → V2: 0.81) on answer accuracy across n=32 questions. Change events lift another +13pp to V3: 0.94. |
| **RQ-G2** — Citation-grounding accuracy | V1: 0.625 · V2: 0.875 · V3/V4: **1.00**. Tracking improves citation grounding by +0.25 (95% CI [+0.094, +0.406]); change events close the remaining gap. |
| **RQ-G3** — Failure taxonomy | On V4, 2 of 32 questions miss — both in the `absent-label-fallback` bucket (designed-negative questions about labels not in the detector vocabulary). 100% perception, 0% reasoning. |
| **RQ-G4** — Latency × accuracy under stride | All variants run in <0.02ms/question on this synthetic video; the bottleneck is detection + segmentation, not the reasoning loop. |

---

## Phase-by-phase results

### Phases 1-5 (smoke)

The full perception → memory → reasoning pipeline on the 30-frame synthetic
video yields:

```
[1] frames: 10
[2] detections (mock): 70
[3] segmentation: 7 masks; first mask shape=(240, 320)
[4] depth: 7 per-detection mean-depth rows
[5] memory: 7 trajectories · 7 change events
[6] grounded answers across 3 question kinds (where / removed / unattended)
[7] detection-eval round-trip: F1 = 1.000
✅ Smoke OK.
```

### Phase 6 — RQ-G1 per-module ablation

| Variant | N | Answer acc | Citation acc | Avg conf | Latency (ms) |
|---|---|---|---|---|---|
| **V1_detection_only** | 32 | 0.12 | 0.62 | 0.34 | 0.00 |
| **V2_with_tracking** | 32 | 0.81 | 0.88 | 0.51 | 0.01 |
| **V3_with_change_events** | 32 | 0.94 | 1.00 | 0.55 | 0.01 |
| **V4_full** | 32 | 0.94 | 1.00 | 0.55 | 0.01 |

> **Headline:** **tracking is the dominant lift** on this n=32 set
> (+69pp answer accuracy), and **change events close the remaining gap**
> (+13pp answer accuracy, +12pp citation grounding to a perfect 1.00).
> V3 and V4 are tied because depth-aware reasoning doesn't add new answer
> routes for the question categories in this set; a richer set with
> spatial questions ("what's nearest the camera?") would separate them.

Source: [`docs/results/phase6_rqg1.md`](results/phase6_rqg1.md).

### Phase 6 — RQ-G2 citation grounding

| Variant | Citation grounding | Δ from V1 |
|---|---|---|
| V1_detection_only | 0.625 | +0.000 |
| V2_with_tracking | 0.875 | +0.250 |
| V3_with_change_events | 1.000 | +0.375 |
| V4_full | 1.000 | +0.375 |

> Tracking gives the reasoner stable per-track first/last-frame anchors
> that map cleanly to gold-evidence frame windows. Change events close
> the remaining gap because route-3 / route-4 questions ("removed?",
> "unattended?") become answerable from the events table without
> re-querying frames.

Source: [`docs/results/phase6_rqg2.md`](results/phase6_rqg2.md).

### Phase 6 — RQ-G3 failure taxonomy

When the full V4 system gets a question wrong, where does the failure
originate?

| Bucket | Count | Share of V4 misses |
|---|---|---|
| perception | 2 | 100% |
| tracking | 0 | 0% |
| reasoning | 0 | 0% |

Both V4 misses are in the `absent-label-fallback` bucket — designed-negative
questions about labels outside the detector vocabulary (e.g. "Was a horse in
the scene?"). They are perception failures: V1 fails them too because the
detector never emits the queried concept, so the fix is on the detector side,
not the reasoner. **0% of misses are reasoning or tracking failures.**

Source: [`docs/results/phase6_rqg3.md`](results/phase6_rqg3.md).

### Phase 6 — RQ-G4 latency vs. accuracy

All four variants run in well under 1ms/question on the synthetic 10-frame
slice. The bottleneck is upstream — detection + segmentation. The
latency-vs-accuracy frontier becomes interesting on a real video at higher
stride; the harness already accepts a stride parameter.

---

## Statistical rigor & limitations

**`n = 32` is small, so this section reports the uncertainty explicitly
rather than hiding behind point estimates.** The ablation is fully
deterministic (mock detector + deterministic reasoner over the synthesized
smoke video), so its per-question `answer_match` / `citation_match` outcomes
are *real measured results* and are **paired** across variants — the same 32
questions are asked of every variant. `scripts/compute_cis.py` first asserts
the re-run reproduces the per-variant accuracy fields of
[`phase6_ablation.json`](results/phase6_ablation.json) exactly (to 1e-9; the
`latency_avg_ms` field is wall-clock and is not compared), then computes the
statistics below and writes
[`phase6_significance.json`](results/phase6_significance.json).

### Confidence intervals + significance (V1 → V2, ByteTrack added)

| Metric | V1 | V2 | Δ (lift) | 95% bootstrap CI | Exact McNemar |
|---|:---:|:---:|:---:|:---:|:---:|
| Answer accuracy | 0.125 | 0.812 | **+0.688** | `[+0.531, +0.844]` | p = 4.8e-7 (b=0, c=22) |
| Citation grounding | 0.625 | 0.875 | **+0.250** | `[+0.094, +0.406]` | p = 0.0078 (b=0, c=8) |

- **Bootstrap CI** — 10,000 paired resamples of the 32 per-question outcomes
  (seed `20260602`), 2.5/97.5 percentiles of the recomputed delta. Both
  intervals **exclude 0**, so the lifts are significant at the 95% level even
  at this sample size.
- **Exact McNemar** — the correct paired test for two binary classifiers on
  the same items, computed exactly on the discordant pairs via the binomial
  distribution (`scipy.stats.binomtest`; no chi-square approximation, which is
  unreliable when the discordant count is small). The discordant cells are
  one-sided in both metrics (`b = 0`: V2 never regresses a question V1 got
  right), which is why the p-values are so small — every disagreement favors
  tracking.

### Individual-accuracy intervals (Wilson score, 95%)

| | V1 | V2 |
|---|:---:|:---:|
| Answer accuracy | `[0.050, 0.281]` | `[0.647, 0.911]` |
| Citation grounding | `[0.453, 0.771]` | `[0.719, 0.950]` |

The V1 and V2 answer-accuracy intervals do not overlap; the citation
intervals overlap slightly (expected — the discordant count is only 8), but
the *paired* McNemar test still clears p < 0.01 because it conditions on the
within-question disagreements rather than the marginal proportions.

### Caveats (what these numbers do and do not establish)

1. **Synthetic smoke video.** The 30-frame clip is a white rectangle panning
   over a coloured background, and the detector is a deterministic
   `MockGroundingDetector` that emits a fixed 7-label vocabulary every frame.
   The ablation therefore measures **how much each memory module contributes
   to grounded-QA accuracy given perfect, stable detections** — it is a clean
   controlled study of the *reasoning/memory* stack, **not** a benchmark of
   real-world detection or segmentation quality.
2. **`n = 32`, single video, single random seed for the bootstrap.** The CIs
   above quantify sampling uncertainty over the 32 questions; they do **not**
   capture variance across videos, detectors, or question authors. Treat the
   point estimates as "large, directionally robust on this set," not as
   population-level effect sizes.
3. **Questions are hand-authored against the mock vocabulary.** The set is
   designed so accuracy can be < 1.0 (it includes designed negatives and
   fallback routes), but it is not an independently sourced benchmark.

### The hardening path

The honest next step is a **real-backend GPU re-run**: swap the mock detector
for GroundingDINO + SAM 2, the heuristic depth for Depth Anything v2, and the
deterministic reasoner for Qwen2-VL (all already wired behind the same
interfaces), then re-run the ablation on real labeled video with a larger
hand-labeled QA set (target ≥ 50 questions). That run will (a) replace the
synthetic accuracies with real-perception numbers, (b) tighten the CIs, and
(c) is expected to grow the currently-empty *reasoning* failure bucket once
the reasoner is doing real work. See [NEXT_STEPS.md](../NEXT_STEPS.md).

---

## Method summary

- **Video:** 30-frame synthesized "white rectangle pans across a coloured
  background" (the smoke video). Generated by `_ensure_smoke_video()`.
- **Detector:** `MockGroundingDetector` (deterministic open-vocab mock —
  every frame produces 7 detections matching `_DEFAULT_PROMPT`).
- **Tracker:** Phase-3 `ByteTracker` with default thresholds.
- **Reasoner:** `DeterministicVLMReasoner` (rule-based router over memory).
- **QA gold:** 32 hand-labeled `GroundedQAExample` rows in `SCENE_QA_GOLD`,
  spanning 6 reasoning categories (trajectory, entry, removal, unattended,
  prominence fallback, designed negatives).
- **Hardware:** macOS Darwin 25.4.0, arm64; Python 3.12.13; CPU only.

---

## What's missing for a full study

1. **Real video data.** The smoke video is synthetic. The ablation runner
   accepts any `.mp4`.
2. **More questions.** 32 questions establish the per-module trend and give
   the CIs in [Statistical rigor & limitations](#statistical-rigor--limitations),
   but the intervals are still wide. A ≥ 50-question hand-labeled set on real
   video is the next step.
3. **GPU runs of SAM2 + Qwen2-VL.** `Segmenter` and `VLMReasoner` interfaces
   already accept the GPU backends — `SAM2Segmenter` and `Qwen2VLReasoner` —
   but the smoke runs the mock variants. A GPU re-run will surface new
   failure-bucket patterns (the reasoning bucket should grow once the
   reasoner is doing real work).

---

## Reproducing every number

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"

# Phases 1-5 smoke
python scripts/run_perception_smoke.py

# Phase 6 ablation (synthesizes the smoke video on first run)
python scripts/run_ablation.py

# Phase 6 confidence intervals + McNemar significance
#   → writes docs/results/phase6_significance.json
python scripts/compute_cis.py
```

The mock detector + deterministic reasoner are deterministic; two runs in a
row produce identical metrics. `compute_cis.py` asserts this (it fails loudly
if the re-run drifts from the committed `phase6_ablation.json`) before
reporting any interval, and the bootstrap is seeded — so the CIs are
reproducible too.
