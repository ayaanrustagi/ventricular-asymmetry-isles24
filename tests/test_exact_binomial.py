"""Checks for the exact binomial inference behind the direction endpoint.

The headline subgroup is ten out of ten, which is the single case where an
approximate interval misleads most: it sits on the boundary, where a normal
approximation gives zero width and implies certainty the data does not contain.
The lower bound of 69.2% quoted throughout this project comes from here, so it
is checked against its published value rather than against the code that
produces it.
"""

from __future__ import annotations

from math import isclose, isnan

from poroedema.exact_binomial import binomial_tail_probability, clopper_pearson_interval


def test_tail_probability_of_every_trial_succeeding() -> None:
    assert isclose(binomial_tail_probability(10, 10), 1 / 1024)


def test_tail_probability_of_a_coin_flip() -> None:
    # At least one success in one trial is exactly one half.
    assert isclose(binomial_tail_probability(1, 1), 0.5)


def test_tail_probability_of_no_requirement_is_certain() -> None:
    assert isclose(binomial_tail_probability(0, 7), 1.0)


def test_tail_probability_rejects_impossible_counts() -> None:
    for successes, trials in ((5, 3), (-1, 3)):
        try:
            binomial_tail_probability(successes, trials)
        except ValueError:
            continue
        raise AssertionError(f"{successes}/{trials} must be rejected")


def test_ten_of_ten_reproduces_the_published_lower_bound() -> None:
    """The interval quoted on the board and in the README.

    Clopper-Pearson for 10/10 at 95% is [0.6915, 1.0]. If this ever changes,
    every document quoting 69.2% is wrong and must change with it.
    """
    lower, upper = clopper_pearson_interval(10, 10)
    assert isclose(lower, 0.69150, abs_tol=1e-4), lower
    assert upper == 1.0


def test_the_boundary_interval_does_not_collapse_to_a_point() -> None:
    """The whole reason for using an exact interval rather than an approximate one."""
    lower, upper = clopper_pearson_interval(10, 10)
    assert upper - lower > 0.3


def test_no_successes_mirrors_all_successes() -> None:
    low_lower, low_upper = clopper_pearson_interval(0, 10)
    high_lower, high_upper = clopper_pearson_interval(10, 10)
    assert low_lower == 0.0
    assert isclose(low_upper, 1.0 - high_lower, abs_tol=1e-6)


def test_the_interval_brackets_the_observed_proportion() -> None:
    for successes, trials in ((3, 10), (22, 30), (17, 19), (1, 4)):
        lower, upper = clopper_pearson_interval(successes, trials)
        assert lower <= successes / trials <= upper, (successes, trials, lower, upper)


def test_the_interval_narrows_as_evidence_accumulates() -> None:
    """Same proportion, more subjects, tighter bounds -- otherwise n means nothing."""
    narrow = clopper_pearson_interval(60, 100)
    wide = clopper_pearson_interval(6, 10)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_a_half_and_half_interval_straddles_the_null() -> None:
    lower, upper = clopper_pearson_interval(15, 30)
    assert lower < 0.5 < upper


def test_no_trials_gives_no_interval_rather_than_a_default() -> None:
    lower, upper = clopper_pearson_interval(0, 0)
    assert isnan(lower) and isnan(upper)


def test_interval_rejects_an_alpha_outside_the_unit_interval() -> None:
    for alpha in (0.0, 1.0, -0.1, 2.0):
        try:
            clopper_pearson_interval(5, 10, alpha=alpha)
        except ValueError:
            continue
        raise AssertionError(f"alpha {alpha} must be rejected")
