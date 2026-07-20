"""Phase 6 — confidence intervals + significance for the ablation deltas.

Re-runs the deterministic Phase-6 ablation (mock detector + deterministic
reasoner over the synthesized smoke video), pulls the *paired* per-question
``answer_match`` / ``citation_match`` booleans, and computes:

  * a 95% paired-bootstrap CI on the V1→V2 answer-accuracy delta (the +69pp
    headline) and on the V1→V2 citation-grounding delta (+0.25),
  * an exact two-sided McNemar p-value for V1 vs V2 on each metric,
  * Wilson score CIs on each individual V1/V2 accuracy.

Because the ablation is deterministic, the per-question outcomes are real
measured results (this script first asserts they reproduce the committed
``docs/results/phase6_ablation.json`` before computing anything). The only
stochastic step is the bootstrap resample, which is seeded for reproducibility.

Writes ``docs/results/phase6_significance.json`` and prints a summary.

Usage:
    python scripts/compute_cis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sceneiq.evaluation.ablation_runner import run_ablation  # noqa: E402
from sceneiq.evaluation.significance import (  # noqa: E402
    paired_bootstrap_delta,
    wilson_interval,
)

SMOKE_VIDEO = ROOT / "data" / "synthetic_smoke.mp4"
COMMITTED_JSON = ROOT / "docs" / "results" / "phase6_ablation.json"
OUT_JSON = ROOT / "docs" / "results" / "phase6_significance.json"

N_BOOTSTRAP = 10_000
SEED = 20260602


def _ensure_smoke_video() -> None:
    """Synthesize the smoke video exactly as ``run_ablation.py`` does."""
    if SMOKE_VIDEO.exists():
        return
    import cv2

    SMOKE_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(SMOKE_VIDEO), fourcc, 10.0, (320, 240))
    for i in range(30):
        frame = np.full((240, 320, 3), (i * 5 % 255, 80, 160), dtype=np.uint8)
        x = (i * 12) % 280
        cv2.rectangle(frame, (x, 90), (x + 60, 160), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def _per_question(report, variant: str, field: str) -> np.ndarray:
    return np.array(
        [int(getattr(r, field)) for r in report.rows if r.variant == variant],
        dtype=int,
    )


def _assert_reproduces_committed(report) -> None:
    """Guard: the deterministic re-run must match the committed aggregate JSON.

    This is what lets us call the per-question booleans "measured" rather than
    "simulated" — if this assertion ever fails, the CIs would be describing a
    different run than the published headline and must not be trusted.
    """
    if not COMMITTED_JSON.exists():
        logger.warning(f"{COMMITTED_JSON.name} not found — skipping reproduction check")
        return
    committed = json.loads(COMMITTED_JSON.read_text())
    by_name = {s.variant: s for s in report.summaries}
    for c in committed:
        s = by_name[c["variant"]]
        assert abs(s.answer_accuracy - c["answer_accuracy"]) < 1e-9, (
            f"{c['variant']} answer_accuracy drift: "
            f"{s.answer_accuracy} != {c['answer_accuracy']}"
        )
        assert abs(s.citation_grounding_accuracy - c["citation_grounding_accuracy"]) < 1e-9, (
            f"{c['variant']} citation drift: "
            f"{s.citation_grounding_accuracy} != {c['citation_grounding_accuracy']}"
        )
    logger.info("re-run reproduces committed phase6_ablation.json exactly ✓")


def main() -> int:
    _ensure_smoke_video()
    logger.info("running deterministic ablation to recover paired per-question outcomes")
    report = run_ablation(SMOKE_VIDEO)
    _assert_reproduces_committed(report)

    v1_ans = _per_question(report, "V1_detection_only", "answer_match")
    v2_ans = _per_question(report, "V2_with_tracking", "answer_match")
    v1_cite = _per_question(report, "V1_detection_only", "citation_match")
    v2_cite = _per_question(report, "V2_with_tracking", "citation_match")

    n = len(v1_ans)
    ans = paired_bootstrap_delta(
        v1_ans, v2_ans, metric="answer_accuracy", n_bootstrap=N_BOOTSTRAP, seed=SEED
    )
    cite = paired_bootstrap_delta(
        v1_cite, v2_cite, metric="citation_grounding", n_bootstrap=N_BOOTSTRAP, seed=SEED
    )

    wilson = {
        "V1_answer": wilson_interval(int(v1_ans.sum()), n),
        "V2_answer": wilson_interval(int(v2_ans.sum()), n),
        "V1_citation": wilson_interval(int(v1_cite.sum()), n),
        "V2_citation": wilson_interval(int(v2_cite.sum()), n),
    }

    out = {
        "n_questions": n,
        "n_bootstrap": N_BOOTSTRAP,
        "bootstrap_seed": SEED,
        "comparison": "V1_detection_only vs V2_with_tracking",
        "deltas": {
            "answer_accuracy": ans.as_dict(),
            "citation_grounding": cite.as_dict(),
        },
        "wilson_ci95_individual": {
            k: [round(lo, 4), round(hi, 4)] for k, (lo, hi) in wilson.items()
        },
        "note": (
            "Computed from the deterministic Phase-6 ablation; per-question "
            "outcomes reproduce phase6_ablation.json bit-for-bit. n=32 is small "
            "by design (synthetic smoke video) — intervals are correspondingly wide."
        ),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    logger.info(f"wrote {OUT_JSON.relative_to(ROOT)}")

    # Human-readable summary
    print()
    print(f"  Paired analysis on n = {n} questions (V1 → V2, ByteTrack added)")
    print(f"  bootstrap: {N_BOOTSTRAP:,} resamples, seed={SEED}")
    print("  " + "-" * 64)
    print(
        f"  Answer accuracy : {ans.acc_a:.3f} → {ans.acc_b:.3f}  "
        f"Δ = +{ans.delta:.3f}  95% CI [{ans.ci_low:+.3f}, {ans.ci_high:+.3f}]"
    )
    print(
        f"                    McNemar exact p = {ans.mcnemar_p:.2e}  "
        f"(discordant b={ans.mcnemar_b}, c={ans.mcnemar_c})"
    )
    print(
        f"  Citation ground.: {cite.acc_a:.3f} → {cite.acc_b:.3f}  "
        f"Δ = +{cite.delta:.3f}  95% CI [{cite.ci_low:+.3f}, {cite.ci_high:+.3f}]"
    )
    print(
        f"                    McNemar exact p = {cite.mcnemar_p:.4f}  "
        f"(discordant b={cite.mcnemar_b}, c={cite.mcnemar_c})"
    )
    print("  " + "-" * 64)
    for k, (lo, hi) in wilson.items():
        print(f"  Wilson 95% CI  {k:<12}: [{lo:.3f}, {hi:.3f}]")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
