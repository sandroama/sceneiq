"""Statistical significance + uncertainty for the Phase-6 ablation.

The Phase-6 ablation (``ablation_runner.run_ablation``) is fully
deterministic: it runs the ``MockGroundingDetector`` + ``DeterministicVLMReasoner``
over the synthesized smoke video, so re-running it reproduces every accuracy
field of the committed ``docs/results/phase6_ablation.json`` exactly (the
``latency_avg_ms`` field is wall-clock and varies). That means the per-question
``answer_match`` / ``citation_match`` booleans it returns are *real measured
outcomes*, not samples we invented — and they are **paired** across variants
(the same 32 questions are asked of every variant).

This module turns those paired per-question outcomes into the uncertainty
statistics a reviewer expects on an ``n = 32`` result:

* **Paired bootstrap CI** on the V1→V2 accuracy *delta* — resample the 32
  paired question outcomes with replacement and recompute the delta.
* **Exact McNemar test** for V1-vs-V2 significance — the correct paired test
  for two binary classifiers on the same items. Implemented exactly via the
  binomial distribution on the discordant pairs (``scipy.stats.binomtest``);
  no ``statsmodels`` dependency.
* **Wilson score CI** on each individual accuracy — a well-behaved
  small-sample interval for a single proportion (better than the normal
  approximation at ``n = 32``).

Nothing here fabricates data: every statistic is a function of the real
paired booleans produced by ``run_ablation``. With ``n = 32`` the intervals
are deliberately wide — that width *is* the honest finding.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest

# 95% two-sided normal quantile (z_{0.975}); used for the Wilson interval.
_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class PairedDeltaResult:
    """Uncertainty summary for a single paired V1→V2 metric delta."""

    metric: str
    n: int
    acc_a: float            # baseline (e.g. V1) accuracy
    acc_b: float            # treatment (e.g. V2) accuracy
    delta: float            # acc_b - acc_a (the lift)
    ci_low: float           # 2.5th percentile of the bootstrapped delta
    ci_high: float          # 97.5th percentile of the bootstrapped delta
    mcnemar_b: int          # discordant: A correct, B wrong
    mcnemar_c: int          # discordant: A wrong,  B correct
    mcnemar_p: float        # exact two-sided McNemar p-value
    n_bootstrap: int

    def as_dict(self) -> dict:
        return {
            "metric": self.metric,
            "n": self.n,
            "acc_a": self.acc_a,
            "acc_b": self.acc_b,
            "delta": self.delta,
            "delta_ci95": [self.ci_low, self.ci_high],
            "mcnemar": {
                "b_a_correct_b_wrong": self.mcnemar_b,
                "c_a_wrong_b_correct": self.mcnemar_c,
                "p_value_exact_two_sided": self.mcnemar_p,
            },
            "n_bootstrap": self.n_bootstrap,
        }


def wilson_interval(successes: int, n: int, z: float = _Z_95) -> tuple[float, float]:
    """Wilson score confidence interval for a single binomial proportion.

    Preferred over the normal (Wald) approximation at small ``n`` because it
    stays inside ``[0, 1]`` and has better coverage. Returns ``(low, high)``.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be within [0, n]")
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return float(center - half), float(center + half)


def exact_mcnemar(a: Sequence[int], b: Sequence[int]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired binary outcomes.

    ``a`` and ``b`` are equal-length 0/1 sequences of per-item correctness for
    two systems on the *same* items. Returns ``(b_count, c_count, p_value)``
    where ``b_count`` = (a correct, b wrong) and ``c_count`` = (a wrong, b
    correct). The p-value is the exact binomial test that the discordant pairs
    are split 50/50 — the correct small-sample McNemar (no continuity-corrected
    chi-square approximation, which is unreliable when ``b + c`` is small).

    If there are no discordant pairs the systems are identical on these items
    and ``p = 1.0``.
    """
    a_arr = np.asarray(a, dtype=int)
    b_arr = np.asarray(b, dtype=int)
    if a_arr.shape != b_arr.shape:
        raise ValueError("paired outcome arrays must have equal length")
    b_count = int(np.sum((a_arr == 1) & (b_arr == 0)))
    c_count = int(np.sum((a_arr == 0) & (b_arr == 1)))
    n_disc = b_count + c_count
    if n_disc == 0:
        return b_count, c_count, 1.0
    p = binomtest(min(b_count, c_count), n_disc, 0.5, alternative="two-sided").pvalue
    return b_count, c_count, float(p)


def paired_bootstrap_delta(
    a: Sequence[int],
    b: Sequence[int],
    *,
    metric: str,
    n_bootstrap: int = 10_000,
    seed: int = 20260602,
) -> PairedDeltaResult:
    """Bootstrap a 95% CI on the paired accuracy delta ``mean(b) - mean(a)``.

    Resamples the *paired* per-question outcomes with replacement (so the
    pairing — same question for both systems — is preserved), recomputes the
    delta each time, and takes the 2.5/97.5 percentiles. Also attaches the
    exact McNemar p-value for the same pair.

    The default ``seed`` is fixed so the reported CI is reproducible; the
    bootstrap is the only stochastic step in the whole pipeline.
    """
    a_arr = np.asarray(a, dtype=int)
    b_arr = np.asarray(b, dtype=int)
    if a_arr.shape != b_arr.shape:
        raise ValueError("paired outcome arrays must have equal length")
    n = a_arr.shape[0]
    if n == 0:
        raise ValueError("need at least one paired observation")

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        deltas[i] = b_arr[idx].mean() - a_arr[idx].mean()
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])

    b_count, c_count, p = exact_mcnemar(a_arr, b_arr)
    return PairedDeltaResult(
        metric=metric,
        n=n,
        acc_a=float(a_arr.mean()),
        acc_b=float(b_arr.mean()),
        delta=float(b_arr.mean() - a_arr.mean()),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        mcnemar_b=b_count,
        mcnemar_c=c_count,
        mcnemar_p=p,
        n_bootstrap=n_bootstrap,
    )
