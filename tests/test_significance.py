"""Phase 6 — significance / confidence-interval tests.

Two layers:
  * Pure-function unit tests on the stat helpers (Wilson CI, exact McNemar,
    paired bootstrap) using tiny hand-constructed fixtures.
  * An integration test that the CIs computed from the *real* deterministic
    ablation match the committed headline (V1→V2 answer delta ≈ +0.69, and the
    delta CI excludes 0).
"""

from pathlib import Path

import numpy as np
import pytest

from sceneiq.evaluation.ablation_runner import run_ablation
from sceneiq.evaluation.significance import (
    exact_mcnemar,
    paired_bootstrap_delta,
    wilson_interval,
)


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    cv2 = pytest.importorskip("cv2")

    path = tmp_path_factory.mktemp("video") / "sig.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 240))
    for i in range(30):
        frame = np.full((240, 320, 3), (i * 5 % 255, 80, 160), dtype=np.uint8)
        x = (i * 12) % 280
        cv2.rectangle(frame, (x, 90), (x + 60, 160), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


# --------------------------------------------------------------------------- #
# Pure-function unit tests
# --------------------------------------------------------------------------- #


def test_wilson_interval_contains_point_estimate():
    lo, hi = wilson_interval(26, 32)
    assert lo < 26 / 32 < hi
    assert 0.0 <= lo <= hi <= 1.0


def test_wilson_interval_edge_all_successes_stays_below_one():
    lo, hi = wilson_interval(32, 32)
    assert hi <= 1.0
    assert lo < 1.0  # Wilson does not collapse to a degenerate point


def test_wilson_interval_rejects_out_of_range_inputs():
    with pytest.raises(ValueError):
        wilson_interval(1, 0)      # n must be positive
    with pytest.raises(ValueError):
        wilson_interval(-1, 8)     # negative successes
    with pytest.raises(ValueError):
        wilson_interval(9, 8)      # successes > n


def test_wilson_interval_zero_successes_lower_bound_is_zero():
    lo, hi = wilson_interval(0, 32)
    assert lo == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < hi < 1.0


def test_exact_mcnemar_no_discordant_is_p_one():
    # Identical outcomes → nothing to test → p = 1.
    a = [1, 1, 0, 0]
    b = [1, 1, 0, 0]
    bc, cc, p = exact_mcnemar(a, b)
    assert (bc, cc) == (0, 0)
    assert p == 1.0


def test_exact_mcnemar_one_sided_dominance_is_significant():
    # b system strictly dominates: 8 flips all 0->1, none the other way.
    a = [0] * 8 + [1] * 4
    b = [1] * 8 + [1] * 4
    bc, cc, p = exact_mcnemar(a, b)
    assert bc == 0 and cc == 8
    # exact two-sided binomial on 0/8 successes, p0=0.5 → 2 * 0.5**8
    assert p == pytest.approx(2 * 0.5**8)


def test_exact_mcnemar_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        exact_mcnemar([1, 0], [1, 0, 1])


def test_exact_mcnemar_is_symmetric_in_direction():
    # Swapping the two systems must not change the two-sided p-value
    # (guards the min(b, c) shortcut in the implementation).
    a = [0] * 5 + [1] * 3 + [1] * 4
    b = [1] * 5 + [0] * 3 + [1] * 4
    b_ab, c_ab, p_ab = exact_mcnemar(a, b)
    b_ba, c_ba, p_ba = exact_mcnemar(b, a)
    assert (b_ab, c_ab) == (c_ba, b_ba) == (3, 5)
    assert p_ab == pytest.approx(p_ba)


def test_paired_bootstrap_rejects_empty_and_mismatched_inputs():
    with pytest.raises(ValueError):
        paired_bootstrap_delta([], [], metric="x")
    with pytest.raises(ValueError):
        paired_bootstrap_delta([1, 0], [1], metric="x")


def test_paired_bootstrap_is_reproducible_with_seed():
    a = [0] * 28 + [1] * 4
    b = [1] * 26 + [0] * 6
    r1 = paired_bootstrap_delta(a, b, metric="x", n_bootstrap=2000, seed=7)
    r2 = paired_bootstrap_delta(a, b, metric="x", n_bootstrap=2000, seed=7)
    assert (r1.ci_low, r1.ci_high) == (r2.ci_low, r2.ci_high)
    assert r1.delta == pytest.approx(np.mean(b) - np.mean(a))


# --------------------------------------------------------------------------- #
# Integration test against the real deterministic ablation
# --------------------------------------------------------------------------- #


def test_ablation_answer_delta_ci_matches_headline(synthetic_video: Path):
    report = run_ablation(synthetic_video)

    def per_q(variant: str, field: str):
        return [int(getattr(r, field)) for r in report.rows if r.variant == variant]

    v1 = per_q("V1_detection_only", "answer_match")
    v2 = per_q("V2_with_tracking", "answer_match")
    assert len(v1) == len(v2) == 32

    res = paired_bootstrap_delta(v1, v2, metric="answer_accuracy", n_bootstrap=5000)
    # Headline: V1 0.125 → V2 0.8125, delta ≈ +0.6875.
    assert res.acc_a == pytest.approx(0.125)
    assert res.acc_b == pytest.approx(0.8125)
    assert res.delta == pytest.approx(0.6875)
    # The 95% CI must exclude zero (the lift is significant even at n=32).
    assert res.ci_low > 0.0
    # And McNemar must agree.
    assert res.mcnemar_p < 0.001
