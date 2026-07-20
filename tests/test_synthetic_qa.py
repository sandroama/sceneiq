"""Drift guard + sanity for the Phase-6b auto-generated synthetic QA set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sceneiq.evaluation.synthetic_qa import generate, run_synthetic_ablation

ROOT = Path(__file__).resolve().parent.parent
COMMITTED = ROOT / "docs" / "results" / "phase6b_synthetic_scale.json"


@pytest.fixture(scope="module")
def rows():
    return run_synthetic_ablation(generate())


def test_generator_is_deterministic_and_large_enough():
    a, b = generate(), generate()
    assert sum(len(qs) for _, qs in a) >= 200
    assert [(s.objects, [q.example for q in qs]) for s, qs in a] == [
        (s.objects, [q.example for q in qs]) for s, qs in b
    ]


def test_reproduces_committed_phase6b_json(rows):
    """Drift guard: a re-run must match the committed aggregate accuracies."""
    committed = json.loads(COMMITTED.read_text())
    assert committed["n_questions"] == len(rows)
    for name, s in committed["variant_summaries"].items():
        ans = np.mean([r["variants"][name]["answer_match"] for r in rows])
        cite = np.mean([r["variants"][name]["citation_match"] for r in rows])
        assert abs(ans - s["answer_accuracy"]) < 1e-9, f"{name} answer drift"
        assert abs(cite - s["citation_grounding_accuracy"]) < 1e-9, f"{name} citation drift"


def test_tracking_categories_separate_v1_from_v2(rows):
    """The construction guarantee: trajectory questions need tracking."""
    traj = [r for r in rows if r["category"] in ("trajectory", "color_binding")]
    assert traj
    assert all(not r["variants"]["V1_detection_only"]["answer_match"] for r in traj)
    assert all(r["variants"]["V2_with_tracking"]["answer_match"] for r in traj)
