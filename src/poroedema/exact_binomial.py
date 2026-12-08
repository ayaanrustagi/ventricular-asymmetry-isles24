"""Exact binomial inference for the direction endpoint.

The primary statistic is a sign test, so every question about it is a question
about a binomial proportion. The subgroups that matter are small -- ten subjects
in the headline case -- and several land on the boundary at 10/10, which is
exactly where a normal approximation stops telling the truth: it produces
intervals of zero width at the boundary and can place bounds outside [0, 1].

So the intervals here are exact, and computed without SciPy, which the
dependency-light test suite does not have.
"""

from __future__ import annotations

from math import comb


def binomial_tail_probability(successes: int, trials: int) -> float:
    """One-sided probability of at least this many successes under a fair coin.

    The null for a direction test is exactly one half -- a model that guesses
    the side of compression by coin flip -- so no estimated null is involved.
    """
    if trials < 0 or not 0 <= successes <= trials:
        raise ValueError("require 0 <= successes <= trials")
    return sum(comb(trials, index) for index in range(successes, trials + 1)) / 2**trials


def clopper_pearson_interval(
    successes: int, trials: int, *, alpha: float = 0.05
) -> tuple[float, float]:
    """Exact binomial confidence interval, by bisection on the tail sums.

    Defined by inverting the binomial test: the lower bound is the largest
    proportion for which observing this many or more successes still has
    probability alpha/2, and the upper bound is its mirror. At the boundary the
    corresponding one-sided tail is degenerate and the bound is exact -- 0 for
    no successes, 1 for all of them -- which is why 10/10 correctly yields an
    interval reaching 1.0 rather than collapsing to a point.
    """
    if trials < 0 or not 0 <= successes <= trials:
        raise ValueError("require 0 <= successes <= trials")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    if trials == 0:
        return (float("nan"), float("nan"))

    def at_least(probability: float) -> float:
        return sum(
            comb(trials, index) * probability**index * (1.0 - probability) ** (trials - index)
            for index in range(successes, trials + 1)
        )

    def at_most(probability: float) -> float:
        return sum(
            comb(trials, index) * probability**index * (1.0 - probability) ** (trials - index)
            for index in range(0, successes + 1)
        )

    def bisect(rising: bool) -> float:
        low, high = 0.0, 1.0
        for _ in range(200):
            middle = (low + high) / 2.0
            value = at_least(middle) if rising else at_most(middle)
            if (value < alpha / 2.0) == rising:
                low = middle
            else:
                high = middle
        return (low + high) / 2.0

    lower = 0.0 if successes == 0 else bisect(rising=True)
    upper = 1.0 if successes == trials else bisect(rising=False)
    return (lower, upper)
