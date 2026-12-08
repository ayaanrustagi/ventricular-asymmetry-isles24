"""Checks for the paired-measurement inference behind the asymmetry result.

The headline of the asymmetry work — 87% of a single-scan ventricular asymmetry
is persistent anatomy, and pairing cuts variance 3.5-fold — rests entirely on
these functions. Two failure modes would be invisible without checks here:

  * a wrong tail probability would move every p-value in the same direction, so
    nothing would look anomalous; and
  * a variance-ratio estimator that is biased under resampling would look
    perfectly reasonable while reporting a ratio that does not exist.

The t-tail is therefore checked against published table values rather than
against the code that produces it, and the estimators are checked by
constructing data whose answer is known in advance and requiring recovery.
"""

from __future__ import annotations

from math import isclose, isnan

import numpy as np

from poroedema.paired_statistics import (
    correlation_p_value,
    incomplete_beta,
    linear_residuals,
    pitman_morgan,
    student_t_tail,
)


def test_t_tail_matches_published_critical_values() -> None:
    # Standard two-sided t table: (statistic, degrees, p).
    for statistic, degrees, expected in (
        (2.228, 10, 0.05),
        (3.169, 10, 0.01),
        (2.042, 30, 0.05),
        (1.960, 100_000, 0.05),
        (4.587, 8, 0.0018),
    ):
        assert abs(student_t_tail(statistic, degrees) - expected) < 1.5e-3


def test_t_tail_of_zero_is_certain() -> None:
    assert isclose(student_t_tail(0.0, 10), 1.0)


def test_t_tail_is_symmetric_in_sign() -> None:
    assert isclose(student_t_tail(1.7, 12), student_t_tail(-1.7, 12))


def test_t_tail_falls_as_the_statistic_grows() -> None:
    tails = [student_t_tail(statistic, 15) for statistic in (0.5, 1.0, 2.0, 4.0)]
    assert all(later < earlier for earlier, later in zip(tails, tails[1:]))


def test_t_tail_without_degrees_of_freedom_is_undefined() -> None:
    assert isnan(student_t_tail(1.0, 0))


def test_incomplete_beta_endpoints() -> None:
    assert incomplete_beta(0.0, 2.0, 3.0) == 0.0
    assert incomplete_beta(1.0, 2.0, 3.0) == 1.0


def test_incomplete_beta_is_symmetric_under_reflection() -> None:
    # I_x(a,b) = 1 - I_{1-x}(b,a), the identity the implementation relies on to
    # converge; checking it on both sides of the mean exercises both branches.
    for x in (0.15, 0.5, 0.85):
        assert isclose(
            incomplete_beta(x, 2.5, 4.0), 1.0 - incomplete_beta(1.0 - x, 4.0, 2.5), abs_tol=1e-12
        )


def test_incomplete_beta_with_unit_parameters_is_the_identity() -> None:
    # I_x(1,1) is the uniform distribution function.
    for x in (0.1, 0.37, 0.9):
        assert isclose(incomplete_beta(x, 1.0, 1.0), x, abs_tol=1e-12)


def test_incomplete_beta_rejects_nonpositive_parameters() -> None:
    for a, b in ((0.0, 1.0), (1.0, -2.0)):
        try:
            incomplete_beta(0.5, a, b)
        except ValueError:
            continue
        raise AssertionError(f"expected a ValueError for a={a}, b={b}")


def test_pitman_morgan_finds_nothing_when_variances_match() -> None:
    # Two correlated measurements with deliberately equal variance: the test
    # must not report a difference that is not there.
    generator = np.random.default_rng(11)
    shared = generator.normal(size=400)
    first = shared + generator.normal(scale=1.0, size=400)
    second = shared + generator.normal(scale=1.0, size=400)
    assert pitman_morgan(first, second)["p_value"] > 0.05


def test_pitman_morgan_detects_a_real_variance_difference() -> None:
    # The case that matters: a shared per-subject offset in one measurement and
    # not the other, which is exactly the asymmetry situation.
    generator = np.random.default_rng(12)
    offset = generator.normal(scale=4.0, size=200)
    noisy = offset + generator.normal(scale=1.0, size=200)
    quiet = generator.normal(scale=1.0, size=200)
    assert pitman_morgan(noisy, quiet)["p_value"] < 1e-6


def test_pitman_morgan_is_undefined_for_a_constant_measurement() -> None:
    constant = np.zeros(20)
    assert isnan(pitman_morgan(constant, np.arange(20.0))["p_value"])


def test_pitman_morgan_rejects_mismatched_lengths() -> None:
    try:
        pitman_morgan(np.arange(5.0), np.arange(6.0))
    except ValueError:
        return
    raise AssertionError("expected a ValueError for mismatched lengths")


def test_residuals_are_orthogonal_to_the_predictor() -> None:
    generator = np.random.default_rng(13)
    predictor = generator.normal(size=50)
    response = 3.0 * predictor + 7.0 + generator.normal(size=50)
    residual = linear_residuals(response, predictor)
    assert abs(float(np.dot(residual, predictor))) < 1e-9
    # The intercept must absorb the mean rather than leaving it in the residual.
    assert abs(float(np.mean(residual))) < 1e-9


def test_residuals_remove_an_exact_linear_relationship() -> None:
    predictor = np.arange(20.0)
    assert np.allclose(linear_residuals(2.0 * predictor - 5.0, predictor), 0.0, atol=1e-9)


def test_residual_variance_ratio_recovers_a_known_value() -> None:
    """End-to-end: build data with a known variance ratio and require it back.

    A per-subject offset appears in the single-timepoint measurement and cancels
    in the paired one, which is the structure the real analysis claims. With the
    offset three times the residual scale, the single-timepoint residual carries
    the offset plus noise for a variance of 3^2 + 1 = 10, while the paired
    residual carries noise alone for a variance of 1. The ratio is therefore 10.
    """
    generator = np.random.default_rng(14)
    count = 4000
    signal = generator.normal(size=count)
    offset = generator.normal(scale=3.0, size=count)

    single = 2.0 * signal + offset + generator.normal(size=count)
    paired = 2.0 * signal + generator.normal(size=count)

    single_residual = linear_residuals(single, signal)
    paired_residual = linear_residuals(paired, signal)
    ratio = float(np.var(single_residual, ddof=2) / np.var(paired_residual, ddof=2))

    assert abs(ratio - 10.0) < 0.8
    assert pitman_morgan(single_residual, paired_residual)["p_value"] < 1e-12


def test_correlation_p_value_matches_a_known_case() -> None:
    # r = 0.5 on 20 subjects gives t = 2.449 on 18 degrees of freedom.
    assert abs(correlation_p_value(0.5, 20) - 0.0247) < 1e-3


def test_perfect_correlation_has_no_defined_p_value() -> None:
    assert isnan(correlation_p_value(1.0, 20))
