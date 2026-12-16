"""Phase 6b — tracking ablation at scale on the auto-generated synthetic QA set.

Generates the deterministic scripted-scene dataset (``sceneiq.evaluation.
synthetic_qa``, ground truth true by construction), runs all four ablation
variants on every question, and computes the same uncertainty statistics as
the n=32 hardening pass (paired bootstrap CI + exact McNemar + Wilson CIs,
via ``sceneiq.evaluation.significance``) on the V1→V2 tracking deltas.

Writes ``docs/results/phase6b_synthetic_scale.json`` (per-question raw
outcomes + scene scripts + stats) and ``phase6b_synthetic_scale.md``.

Usage:
    python scripts/run_phase6b_synthetic.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sceneiq.evaluation.ablation_runner import VARIANTS  # noqa: E402
from sceneiq.evaluation.significance import (  # noqa: E402
    paired_bootstrap_delta,
    wilson_interval,
)
from sceneiq.evaluation.synthetic_qa import (  # noqa: E402
    N_SCENES,
    SEED,
    generate,
    run_synthetic_ablation,
    scene_scripts,
)

OUT_JSON = ROOT / "docs" / "results" / "phase6b_synthetic_scale.json"
OUT_MD = ROOT / "docs" / "results" / "phase6b_synthetic_scale.md"
N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20260602  # same as the n=32 hardening pass


def _matches(rows: list[dict], variant: str, key: str) -> np.ndarray:
    return np.array([int(r["variants"][variant][key]) for r in rows], dtype=int)


def main() -> int:
    dataset = generate()
    rows = run_synthetic_ablation(dataset)
    n = len(rows)
    logger.info(f"generated {N_SCENES} scenes → {n} questions, ran {len(VARIANTS)} variants")

    variant_names = [v.name for v in VARIANTS]
    summaries = {
        name: {
            "answer_accuracy": float(_matches(rows, name, "answer_match").mean()),
            "citation_grounding_accuracy": float(_matches(rows, name, "citation_match").mean()),
        }
        for name in variant_names
    }

    # Per-category answer accuracy per variant
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    per_category = {
        cat: {
            "n": len(cat_rows),
            **{
                name: float(np.mean([r["variants"][name]["answer_match"] for r in cat_rows]))
                for name in variant_names
            },
        }
        for cat, cat_rows in sorted(by_cat.items())
    }

    # V1 vs V2 paired stats — identical machinery to the n=32 hardening pass
    v1_ans, v2_ans = (
        _matches(rows, "V1_detection_only", "answer_match"),
        _matches(rows, "V2_with_tracking", "answer_match"),
    )
    v1_cite, v2_cite = (
        _matches(rows, "V1_detection_only", "citation_match"),
        _matches(rows, "V2_with_tracking", "citation_match"),
    )
    ans = paired_bootstrap_delta(
        v1_ans, v2_ans, metric="answer_accuracy", n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )
    cite = paired_bootstrap_delta(
        v1_cite, v2_cite, metric="citation_grounding", n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )
    wilson = {
        "V1_answer": wilson_interval(int(v1_ans.sum()), n),
        "V2_answer": wilson_interval(int(v2_ans.sum()), n),
        "V1_citation": wilson_interval(int(v1_cite.sum()), n),
        "V2_citation": wilson_interval(int(v2_cite.sum()), n),
    }

    out = {
        "set": "phase6b_synthetic_scale",
        "provenance": (
            "AUTO-GENERATED SYNTHETIC grounded-QA set — scripted scenes rendered "
            "directly to FrameDetections; gold answers derived from the same scene "
            "scripts (true by construction). Complement to, not replacement for, "
            "the hand-labeled n=32 set (phase6_significance.json)."
        ),
        "generator": {"seed": SEED, "n_scenes": N_SCENES, "questions_per_scene": n // N_SCENES},
        "n_questions": n,
        "n_bootstrap": N_BOOTSTRAP,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "comparison": "V1_detection_only vs V2_with_tracking",
        "variant_summaries": summaries,
        "per_category_answer_accuracy": per_category,
        "deltas": {"answer_accuracy": ans.as_dict(), "citation_grounding": cite.as_dict()},
        "wilson_ci95_individual": {
            k: [round(lo, 4), round(hi, 4)] for k, (lo, hi) in wilson.items()
        },
        "scenes": scene_scripts(dataset),
        "rows": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    logger.info(f"wrote {OUT_JSON.relative_to(ROOT)}")

    OUT_MD.write_text(_render_md(out, ans, cite))
    logger.info(f"wrote {OUT_MD.relative_to(ROOT)}")

    print(f"\n  n = {n} auto-generated questions ({N_SCENES} scenes, seed={SEED})")
    for name, s in summaries.items():
        print(
            f"  {name:<24} answer={s['answer_accuracy']:.3f}  citation={s['citation_grounding_accuracy']:.3f}"
        )
    print(
        f"\n  V1→V2 answer   Δ = {ans.delta:+.3f}  95% CI [{ans.ci_low:+.3f}, {ans.ci_high:+.3f}]"
        f"  McNemar p = {ans.mcnemar_p:.2e} (b={ans.mcnemar_b}, c={ans.mcnemar_c})"
    )
    print(
        f"  V1→V2 citation Δ = {cite.delta:+.3f}  95% CI [{cite.ci_low:+.3f}, {cite.ci_high:+.3f}]"
        f"  McNemar p = {cite.mcnemar_p:.2e} (b={cite.mcnemar_b}, c={cite.mcnemar_c})\n"
    )
    return 0


def _render_md(out: dict, ans, cite) -> str:
    n = out["n_questions"]
    s = out["variant_summaries"]
    lines = [
        "# Phase 6b — tracking ablation at scale (auto-generated synthetic QA)\n",
        f"**Provenance:** {out['provenance']}\n",
        f"Generator: {out['generator']['n_scenes']} scripted scenes × "
        f"{out['generator']['questions_per_scene']} questions = **n = {n}**, "
        f"seed `{out['generator']['seed']}`, fully deterministic. Reproduce with "
        "`python scripts/run_phase6b_synthetic.py`.\n",
        "## Variant summaries\n",
        "| Variant | Answer acc | Citation acc |",
        "|---|---|---|",
    ]
    for name, v in s.items():
        lines.append(
            f"| {name} | {v['answer_accuracy']:.3f} | {v['citation_grounding_accuracy']:.3f} |"
        )

    lines += [
        "\n## V1 → V2 (tracking) paired statistics\n",
        f"Paired bootstrap ({out['n_bootstrap']:,} resamples, seed {out['bootstrap_seed']}) "
        "+ exact two-sided McNemar — same machinery as the n=32 hardening pass.\n",
        "| Metric | V1 | V2 | Δ | 95% CI | McNemar p | discordant (b, c) |",
        "|---|---|---|---|---|---|---|",
        f"| Answer accuracy | {ans.acc_a:.3f} | {ans.acc_b:.3f} | **{ans.delta:+.3f}** | "
        f"[{ans.ci_low:+.3f}, {ans.ci_high:+.3f}] | {ans.mcnemar_p:.2e} | ({ans.mcnemar_b}, {ans.mcnemar_c}) |",
        f"| Citation grounding | {cite.acc_a:.3f} | {cite.acc_b:.3f} | **{cite.delta:+.3f}** | "
        f"[{cite.ci_low:+.3f}, {cite.ci_high:+.3f}] | {cite.mcnemar_p:.2e} | ({cite.mcnemar_b}, {cite.mcnemar_c}) |",
        "\n## Per-category answer accuracy\n",
        "| Category | n | V1 | V2 | V3 | V4 |",
        "|---|---|---|---|---|---|",
    ]
    for cat, row in out["per_category_answer_accuracy"].items():
        lines.append(
            f"| {cat} | {row['n']} | {row['V1_detection_only']:.2f} | {row['V2_with_tracking']:.2f} "
            f"| {row['V3_with_change_events']:.2f} | {row['V4_full']:.2f} |"
        )

    lines += [
        "\n## Reading this next to the n=32 hand-labeled result\n",
        f"- The hand-labeled set (n=32) measured the tracking delta at **+0.688**; this "
        f"synthetic scaled set (n={n}) measures **{ans.delta:+.3f}**. The gap is a "
        "question-mix effect, not a contradiction: this set deliberately includes "
        "categories the deterministic reasoner cannot answer at all (counting, spatial "
        "— 0.00 in *every* variant) and event categories that need the change-event "
        "timeline (V3+), not just tracking. On the tracking-sensitive categories "
        "(trajectory / color-binding) the lift is far larger than the pooled delta — "
        "see the per-category table.",
        "- Ground truth here is exact by construction (gold strings and evidence frames "
        "come from the scene scripts stored in the JSON), so there is no labeling "
        "noise — but also no real-video difficulty: detections are scripted, not "
        "detected. The n=32 set stays the primary headline; this set bounds how the "
        "delta behaves as the question mix broadens.",
        "- Raw per-question outcomes (all 4 variants × every question, with answers) "
        "and the full scene scripts are in `phase6b_synthetic_scale.json`.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
