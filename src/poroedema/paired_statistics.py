"""Inference for two measurements of the same subject.

The asymmetry work compares two endpoints computed from the same patients, which
rules out the ordinary tools: an F test for equal variances and a two-sample t
test both assume independent samples, and these samples are the same people
measured twice. Using them would overstate the evidence.

Extracted from the analysis scripts for the same reason `exact_binomial` was:
statistics that decide a headline should be checkable against known values, and
a function defined inside a script is not.

Nothing here depends on scipy, which is not a dependency of this project.
"""

from __future__ import annotations

import math

import numpy as np

# Guards for the Lentz continued-fraction recurrence, which divides by
# intermediate values that can legitimately approach zero.
_TINY = 1e-30
_MAX_ITERATIONS = 300
_CONVERGED = 1e-12


def incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta I_x(a, b), by continued fraction.

    Underpins every p-value here. The continued fraction converges quickly only
    below the distribution's mean, so the upper side is reflected onto the lower
    using I_x(a,b) = 1 - I_{1-x}(b,a).
    """
    if not (math.isfinite(x) and math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"beta parameters must be positive, got a={a}, b={b}")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - incomplete_beta(1.0 - x, b, a)

    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )

    def guard(value: float) -> float:
        return _TINY if abs(value) < _TINY else value

    c = 1.0
    d = 1.0 / guard(1.0 - (a + b) * x / (a + 1.0))
    fraction = d
    for index in range(1, _MAX_ITERATIONS):
        even = 2 * index
        # The recurrence alternates between two numerator forms.
        for numerator in (
            index * (b - index) * x / ((a + even - 1.0) * (a + even)),
            -(a + index) * (a + b + index) * x / ((a + even) * (a + even + 1.0)),
        ):
            d = 1.0 / guard(1.0 + numerator * d)
            c = guard(1.0 + numerator / c)
            step = d * c
            fraction *= step
        if abs(step - 1.0) < _CONVERGED:
            break
    return math.exp(log_front) * fraction / a


def student_t_tail(statistic: float, degrees: int) -> float:
    """Two-sided P(|T| > |statistic|) for Student's t on `degrees` freedom."""
    if degrees <= 0:
        return float("nan")
    if not math.isfinite(statistic):
        return float("nan")
    return incomplete_beta(degrees / (degrees + statistic * statistic), degrees / 2.0, 0.5)


def correlation_p_value(correlation: float, count: int) -> float:
    """Two-sided p for a Pearson correlation against zero."""
    degrees = count - 2
    denominator = 1.0 - correlation * correlation
    if degrees <= 0 or denominator <= 0.0:
        return float("nan")
    return student_t_tail(correlation * math.sqrt(degrees / denominator), degrees)


def pitman_morgan(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """Exact test for equal variances in two *correlated* measurements.

    For a bivariate normal pair the sum and the difference are uncorrelated
    exactly when the two variances are equal, so testing that correlation
    against zero tests the variance equality. Assumes bivariate normality; the
    bootstrap alongside it does not, and the two are reported together.
    """
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 1:
        raise ValueError("pitman_morgan needs two one-dimensional arrays of equal length")

    count = len(first)
    total, difference = first + second, first - second
    if np.std(total) == 0.0 or np.std(difference) == 0.0:
        return {"correlation": float("nan"), "t": float("nan"), "p_value": float("nan")}

    correlation = float(np.corrcoef(total, difference)[0, 1])
    degrees = count - 2
    denominator = 1.0 - correlation * correlation
    if degrees <= 0 or denominator <= 0.0:
        return {"correlation": correlation, "t": float("nan"), "p_value": float("nan")}

    statistic = correlation * math.sqrt(degrees / denominator)
    return {
        "correlation": correlation,
        "t": statistic,
        "p_value": student_t_tail(statistic, degrees),
        "degrees_of_freedom": float(degrees),
    }


def linear_residuals(response: np.ndarray, predictor: np.ndarray) -> np.ndarray:
    """What `predictor` does not explain about `response`, fitting an intercept.

    The intercept is not optional here. Natural ventricular asymmetry has a
    nonzero population mean, and a fit through the origin would push that mean
    into the residual, inflating the very variance being compared.
    """
    response = np.asarray(response, dtype=float)
    predictor = np.asarray(predictor, dtype=float)
    if response.shape != predictor.shape or response.ndim != 1:
        raise ValueError("linear_residuals needs two one-dimensional arrays of equal length")

    design = np.column_stack([np.ones(len(predictor)), predictor])
    coefficients, *_ = np.linalg.lstsq(design, response, rcond=None)
    return response - design @ coefficients
