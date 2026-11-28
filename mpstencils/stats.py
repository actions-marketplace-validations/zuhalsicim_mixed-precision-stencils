"""Statistics over the random initial conditions: medians with bootstrap intervals, and paired tests.

Every variant runs on the same initial conditions, so two variants are compared case by case:
the sign test counts in how many cases one error is smaller, the Wilcoxon signed-rank test also uses
the size of the differences. Both are two-sided.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

BOOTSTRAP_SEED = 12345
LEVEL = 0.95
RESAMPLES = 10_000


def median_ci(values, level: float = LEVEL, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    """Median and its percentile bootstrap interval over the cases."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(resamples, x.size))
    meds = np.median(x[idx], axis=1)
    lo, hi = np.quantile(meds, [(1 - level) / 2, (1 + level) / 2])
    return {"median": float(np.median(x)), "low": float(lo), "high": float(hi), "cases": int(x.size)}


def sign_test(smaller: int, larger: int) -> float:
    """Exact two-sided sign test: chance of a split at least this uneven if both were equally likely."""
    tosses = smaller + larger
    if tosses == 0:
        return 1.0
    k = min(smaller, larger)
    one_side = sum(math.comb(tosses, i) for i in range(k + 1)) / 2**tosses
    return min(1.0, 2 * one_side)


def paired(a, b) -> dict:
    """Compare errors a and b of two variants on the same cases (a is the candidate, b the baseline)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    smaller, larger = int((a < b).sum()), int((a > b).sum())
    ties = int(a.size - smaller - larger)
    if smaller + larger == 0:
        wilcoxon_p = 1.0
    else:
        wilcoxon_p = float(sps.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = a / b
    ratio = ratio[np.isfinite(ratio)]
    return {
        "smaller": smaller,
        "larger": larger,
        "ties": ties,
        "sign_test_p": sign_test(smaller, larger),
        "wilcoxon_p": wilcoxon_p,
        "ratio": median_ci(ratio) if ratio.size else None,
    }
