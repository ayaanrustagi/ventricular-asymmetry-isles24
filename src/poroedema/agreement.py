"""Agreement between two measurements of the same quantity.

Used to compare the threshold pipeline, SynthSeg and a manual reference. Kept
out of the analysis scripts so the formulas can be checked against published
values in the tests.
"""

from __future__ import annotations

import numpy as np


def icc_2_1(ratings: np.ndarray) -> float:
    """Two-way random-effects, absolute-agreement, single-measure ICC.

    `ratings` is subjects x raters (or methods). Shrout and Fleiss (1979),
    case 2: raters are a random sample and systematic offsets between them
    count as disagreement.
    """
    x = np.asarray(ratings, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("ratings must be a subjects x raters array with at least 2 of each")
    if not np.all(np.isfinite(x)):
        raise ValueError("ratings must be finite")
    n, k = x.shape
    grand = x.mean()
    ss_rows = k * np.sum((x.mean(axis=1) - grand) ** 2)
    ss_cols = n * np.sum((x.mean(axis=0) - grand) ** 2)
    ss_error = np.sum((x - grand) ** 2) - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    return float((ms_rows - ms_error) / denominator)


def bland_altman(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """Mean difference (first - second) and 95% limits of agreement."""
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("need two equal-length 1-D arrays of at least 2 values")
    difference = a - b
    bias = float(difference.mean())
    spread = float(1.96 * difference.std(ddof=1))
    return {"bias": bias, "lower": bias - spread, "upper": bias + spread}


def dice(first: np.ndarray, second: np.ndarray) -> float:
    """Dice overlap of two binary masks; nan when both are empty."""
    a, b = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("masks must have the same shape")
    total = int(a.sum()) + int(b.sum())
    if total == 0:
        return float("nan")
    return float(2.0 * np.logical_and(a, b).sum() / total)


def asymmetry_percent(left_ml: float, right_ml: float) -> float:
    """100 x (L - R) / (L + R), the manuscript endpoint in anatomical terms."""
    total = left_ml + right_ml
    if total <= 0.0:
        return float("nan")
    return 100.0 * (left_ml - right_ml) / total
