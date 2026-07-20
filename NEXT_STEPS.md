# Next steps — hardening the sceneiq headline

The pipeline (Phases 1–6) is code-complete and the headline ablation already runs
end-to-end and reproducibly. The next milestone is making the headline numbers
**defensible** — wider, on real video, with the GPU backends actually doing work.

---

## Current blocker

**DATA, not GPU.** The headline (+69 pp answer accuracy from tracking) is real and
reproducible, but it rests on a **small hand-labeled QA set: `n=32` questions** scored
against a **synthesized smoke video** using the deterministic mock detector + reasoner
(`SCENE_QA_GOLD` in `src/sceneiq/evaluation/ablation_runner.py`).

That is enough to show the *trend* (tracking dominates, failures are perception-bound),
but it is not enough for tight confidence intervals, and it does not yet exercise the
real GPU backends (SAM 2, Depth Anything v2, Qwen2-VL). To harden the claim we need:

1. **A larger labeled grounded-QA eval set** on real video (the actual blocker — a
   data-labeling effort).
2. **A GPU re-run** of the same ablation with the real backends swapped in (cheap, a
   few hours on a rented GPU once the data exists).

Until then, every README number is correctly caveated as resting on `n=32`.

> **Partially addressed (Phase 6b, 2026-07-15):** the *set-size* half of the blocker
> now has a synthetic answer — `evaluation/synthetic_qa.py` auto-generates **n=224**
> questions whose gold is true by construction (scripted scenes → detections + answers
> from the same script), and `scripts/run_phase6b_synthetic.py` re-runs the ablation at
> that scale (V1→V2 answer delta **+0.375** `[+0.312, +0.438]`, p=1.0e-25 — smaller
> than +0.688 because the broader question mix includes categories tracking alone
> can't win; see `docs/results/phase6b_synthetic_scale.md`). This does **not** address
> the *real-video* half: the set is auto-generated synthetic, detections are scripted
> rather than detected, so Lane A below (real clips + hand labels) remains the blocker
> for a defensible headline.

---

## Unblock plan

### Lane A — DATA (primary blocker, no GPU needed)

Goal: grow `SCENE_QA_GOLD` from 32 → **150–200 questions** spanning the same 6 reasoning
categories, on **5–10 real video clips** (not the synthetic smoke video).

The report path is now duplicate-safe for multi-clip corpora (2026-07-15): the
RQ-G3 failure taxonomy pairs outcomes by row order per variant, so the same
question template asked of several clips no longer collapses or cross-pairs
(see CHANGELOG "evaluation correctness hardening").

The data boundary is now executable: `sceneiq.data.corpus_manifest` validates
schema version, media SHA-256, license/source or owned-recording consent,
frame bounds, unique clip/question IDs, category coverage, evidence rates, and
double-annotation rates. Run `sceneiq-validate-corpus MANIFEST.json
--verify-media` before any ablation. No real-video manifest or labels are
claimed yet.

1. **Acquire video clips.** Pull 5–10 short (10–60 s) clips into `data/test_videos/`.
   Cheapest sources, in order:
   - **Own recordings** — phone video of a room / hallway / parking lot (no license
     friction, matches the demo story). Aim for clips with clear appear / disappear /
     move / unattended events.
   - **DAVIS 2017** (val split) — clean object-centric clips, permissive for research:
     ```bash
     mkdir -p data/test_videos
     curl -L -o data/davis.zip https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
     unzip -q data/davis.zip -d data/   # JPEG sequences → assemble to .mp4 with ffmpeg
     ```
   - **MOT17** sequences for crowded multi-object tracking stress.

2. **Label the QA gold.** For each clip, hand-write grounded questions with:
   - `gold_substrings` — phrases the correct answer must contain.
   - `gold_evidence_frames` — the frame index/window the answer should cite (±5 frame
     tolerance is already built into the scorer).
   - `failure_bucket` — optional, for designed negatives / fallbacks.

   Follow the existing `GroundedQAExample` schema and category layout in
   `src/sceneiq/evaluation/ablation_runner.py` (trajectory · entry · removal ·
   unattended · prominence · designed-negative). Add the new examples to a real-video
   gold tuple (e.g. `SCENE_QA_GOLD_REAL`) so the synthetic set stays as a fast CI fixture.

3. **Re-run the ablation against the real clips.** `run_ablation()` already accepts any
   `.mp4` path and any examples iterable:
   ```bash
   source .venv/bin/activate
   # point the runner at a real clip + the expanded gold set
   python scripts/run_ablation.py        # after editing SMOKE_VIDEO / examples, or
   python -c "from pathlib import Path; from sceneiq.evaluation.ablation_runner import run_ablation, write_reports, SCENE_QA_GOLD_REAL; r=run_ablation('data/test_videos/clip01.mp4', examples=SCENE_QA_GOLD_REAL); write_reports(r, 'docs/results')"
   ```

4. **Report confidence intervals.** The CI tooling already exists —
   `scripts/compute_cis.py` (built on `src/sceneiq/evaluation/significance.py`)
   computes paired bootstrap 95% CIs + an exact McNemar test on the V1→V2
   deltas, and already runs on the current `n=32` set (answer delta +0.688,
   95% CI [+0.531, +0.844], McNemar p = 4.8e-7; see EVALUATION_REPORT
   "Statistical rigor & limitations"). With `n≈150+` on real video the same
   script re-runs unchanged and the intervals tighten — no new code needed,
   just the larger gold set from steps 1–3.

### Lane B — GPU re-run (cheap, do after Lane A)

The GPU backends already drop in behind the same interfaces (`SAM2Segmenter`,
`DepthAnythingV2Estimator`, `Qwen2VLReasoner`) — only the ablation currently wires the
mocks. Once real clips + gold exist, rent a GPU and re-run with the real backends.

1. **Rent a GPU.** RunPod or Vast.ai, **RTX 4090 (~$0.40–0.70/hr)** is plenty for SAM 2 +
   Depth Anything v2 + a 7B Qwen2-VL on short clips. An A100 only matters if you batch
   many long clips.

2. **Set up.**
   ```bash
   git clone <repo-url> && cd sceneiq
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev,ui]"
   make install-sam2     # then: pip install git+https://github.com/facebookresearch/sam2.git
   make install-depth
   make install-vlm
   export HF_TOKEN=hf_...   # for gated VLM weights
   ```

3. **Smoke-check the GPU path, then re-run the ablation** with the real backends swapped
   into the variant builder (replace `MockGroundingDetector` / `DeterministicVLMReasoner`
   with the GPU classes in `_build_pipeline_for_variant`):
   ```bash
   make smoke                        # confirm GPU backends load
   python scripts/run_ablation.py    # regenerates docs/results/phase6_*
   ```

   **Rough cost / time:** ~$2–5 and **2–4 wall-clock hours** for setup + a 5–10 clip,
   150-question sweep on a 4090. Pause the pod immediately after.

### Lane C — if both above are done (breadth)

Pull the remaining open BUILD_PLAN items forward:
- **RQ-G4 stride sweep** — `run_ablation()` already takes a `stride` parameter; sweep it
  (e.g. stride ∈ {1,3,5,10}) on a real clip to plot the latency-vs-accuracy frontier.
- **MOT17 IDF1 / MOTA** for the tracker and **DAVIS IoU** for SAM 2 — standalone module
  benchmarks beyond the QA ablation.

---

## Expected outputs

| File | What it contains | README numbers it fills/hardens |
|---|---|---|
| `docs/results/phase6_ablation.json` | Per-variant metrics on real clips, `n≈150` | The 4-row source of truth |
| `docs/results/phase6_rqg1.md` | Per-module ablation table (real video) | Headline answer-accuracy lift (+69 pp → with CI) |
| `docs/results/phase6_rqg2.md` | Citation-grounding table (real video) | Citation grounding +0.25 → with CI |
| `docs/results/phase6_rqg3.md` | Failure taxonomy on real misses | "100% perception-bound" → expected to shift once real VLM does work |
| `docs/results/phase6_rqg4.md` *(new)* | Latency-vs-accuracy stride sweep | RQ-G4 plateau point |
| `docs/EVALUATION_REPORT.md` | Consolidated, re-run on real data | TL;DR + all four RQ sections |

---

## Definition of done

- [ ] 5–10 real video clips in `data/test_videos/` with assembled `.mp4`s.
- [ ] `SCENE_QA_GOLD_REAL` with ~150–200 labeled `GroundedQAExample`s across all 6 categories.
- [ ] Ablation re-run on real clips; `docs/results/phase6_*.{json,md}` regenerated.
- [x] Bootstrap 95% CIs + exact McNemar significance tooling
      (`scripts/compute_cis.py`, `evaluation/significance.py`) — built and
      reporting on the current `n=32` set; re-runs unchanged on the larger set.
- [ ] GPU re-run with real SAM 2 / Depth Anything v2 / Qwen2-VL backends; failure taxonomy
      recomputed (expect a non-zero reasoning bucket once the VLM does real work).
- [ ] RQ-G4 stride sweep produces a latency-vs-accuracy curve.
- [ ] `docs/EVALUATION_REPORT.md` and the README headline updated to the real-data numbers,
      with the `n=32` caveat removed.
- [ ] Hosted HF Spaces demo runs the real GPU pipeline end-to-end (see `DEPLOYMENT.md`).
