"""Put an interval on the project's headline measurement claim.

The paired endpoint was reported as cutting measurement noise from 8.09% to
4.89% -- a 40% reduction -- and that number was published bare. It is estimated
from **11 subjects**. A standard deviation from 11 observations is a soft
number, and a *ratio* of two of them is softer.

**The answer is that it does not hold.** The variance ratio is 2.74 with 95% CI
[1.03, 15.94], and Pitman-Morgan returns p = 0.14. The preregistered analysis
does not establish the noise reduction, and the README and the paired-endpoint
document have been corrected accordingly. A better-powered analysis of the same
underlying claim lives in `analyse_isles24_asymmetry_persistence.py`, and was
written because this one came back inconclusive.

The same rule the preregistration applies to accuracies (v2 section 8.3, "a
point estimate alone is a misreport") was never applied here. This applies it.

Two tests, because they fail differently:

**Pitman-Morgan** is the exact test for this design. The two measurements come
from the same subjects, so an ordinary F test for equal variances is invalid --
it assumes independent samples. Pitman-Morgan exploits the fact that for a
bivariate normal pair, the sum and the difference are uncorrelated exactly when
the two variances are equal, which turns the variance question into a
correlation test with a known null distribution. It assumes bivariate normality.

**The paired bootstrap** assumes nothing about the distribution, and gives the
interval on the quantity that actually matters downstream: the *variance* ratio,
because required sample size scales with variance, not with standard deviation.

The second is what converts a methods result into a claim anyone cares about. If
a trial needs `n` patients to detect an effect using the single-timepoint
measurement, it needs `n / R` using the paired one, where `R` is the variance
ratio. That number is the reason the measurement is worth having.

The prespecified null population is subjects with infarcts at or below 3 mL,
fixed in `measure_isles24_paired_mass_effect.py` before the cohort was run. Other
thresholds are reported underneath as a robustness check and are **not** the
result: choosing the threshold that maximises the ratio afterwards is exactly the
selective reporting this project exists to avoid.

No model is fitted and no new measurement is made; this re-scores an existing
endpoint under resampling.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import json
import math
from pathlib import Path

import numpy as np

from poroedema.paired_statistics import (
    linear_residuals as _residuals,
    pitman_morgan,
    student_t_tail as _student_t_tail,
)

STATUS = "uncertainty on an already-reported measurement property; no model, no new measurement"

# Prespecified in the measurement script before the cohort was run. Infarcts at
# or below this volume cannot displace enough tissue to move a ventricle, so the
# spread of their measured asymmetry is noise rather than signal.
NULL_POPULATION_MAX_ML = 3.0

# Reported beneath the prespecified result to show the finding is not an artefact
# of where the line was drawn. Not the result.
ROBUSTNESS_THRESHOLDS_ML = (3.0, 5.0, 10.0)

RESAMPLES = 10_000

# Fixed before any interval was seen.
SEED = 20260802

# Below this many subjects a standard deviation is not worth quoting.
MINIMUM_NULL_SUBJECTS = 8


def bootstrap_ratio(
    single: np.ndarray, paired: np.ndarray, resamples: int, seed: int
) -> dict[str, object]:
    """Interval on the variance ratio, resampling subjects not measurements.

    Each draw takes whole subjects, carrying both of their measurements, because
    the two endpoints are not independent observations -- they are two readings
    of one person.
    """
    count = len(single)

    def variance_ratio(index: np.ndarray) -> float:
        paired_variance = float(np.var(paired[index], ddof=1))
        if paired_variance <= 0.0:
            return float("nan")
        return float(np.var(single[index], ddof=1)) / paired_variance

    point = variance_ratio(np.arange(count))

    generator = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=float)
    for step in range(resamples):
        draws[step] = variance_ratio(generator.integers(0, count, count))
    draws = draws[np.isfinite(draws)]

    lower, upper = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
    return {
        "variance_ratio": point,
        "variance_ratio_ci_95": [lower, upper],
        "standard_deviation_ratio": math.sqrt(point) if point > 0 else float("nan"),
        "standard_deviation_ratio_ci_95": [
            math.sqrt(lower) if lower > 0 else float("nan"),
            math.sqrt(upper) if upper > 0 else float("nan"),
        ],
        "resamples": int(draws.size),
        "fraction_of_resamples_favouring_paired": float(np.mean(draws > 1.0)),
        # The whole point: an interval entirely above 1.0 means the paired
        # endpoint is less noisy, and a trial can be correspondingly smaller.
        "interval_excludes_no_improvement": bool(lower > 1.0),
    }


def load(measurements: Path, threshold_ml: float) -> tuple[np.ndarray, np.ndarray]:
    with measurements.open() as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("usable") == "True"]

    single, paired = [], []
    for row in rows:
        try:
            volume = float(row["lesion_volume_ml"])
            follow_up = float(row["followup_asymmetry_percent"])
            change = float(row["change_asymmetry_percent"])
        except (KeyError, TypeError, ValueError):
            continue
        if volume > threshold_ml or not np.isfinite([follow_up, change]).all():
            continue
        single.append(follow_up)
        paired.append(change)

    return np.asarray(single, dtype=float), np.asarray(paired, dtype=float)


def load_all(measurements: Path) -> dict[str, np.ndarray]:
    """Every usable subject, with the predictor needed to model the signal out."""
    with measurements.open() as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("usable") == "True"]

    single, paired, signed_volume = [], [], []
    for row in rows:
        try:
            volume = float(row["lesion_volume_ml"])
            follow_up = float(row["followup_asymmetry_percent"])
            change = float(row["change_asymmetry_percent"])
            laterality = float(row["lesion_laterality_mm"])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite([volume, follow_up, change, laterality]).all():
            continue
        single.append(follow_up)
        paired.append(change)
        # Displaced volume times the side it sits on. Negative laterality is the
        # left hemisphere, which compresses the left ventricle and so raises the
        # right-minus-left asymmetry. Same convention as the margin bootstrap.
        signed_volume.append(-np.sign(laterality) * volume)

    return {
        "single": np.asarray(single, dtype=float),
        "paired": np.asarray(paired, dtype=float),
        "signed_volume": np.asarray(signed_volume, dtype=float),
    }


def residual_variance_ratio(
    data: dict[str, np.ndarray], resamples: int, seed: int
) -> dict[str, object]:
    """Noise reduction estimated from the whole cohort instead of a null subset.

    The prespecified estimator throws away 55 of 66 subjects to find a
    population carrying no signal. That is clean but leaves 11 observations, and
    a variance from 11 observations cannot resolve anything.

    Modelling the signal instead of avoiding it keeps every subject: regress each
    endpoint on the signed lesion volume and compare what is left over. The
    residual is the part the mass-effect signal does not account for, which is
    what "measurement noise" means here.

    This is **not** the prespecified analysis and is reported as post-hoc. It was
    added after the prespecified one came back underpowered, which is a decision
    made with knowledge of the first result and is disclosed as such.
    """
    count = len(data["single"])

    def ratio(index: np.ndarray) -> float:
        volume = data["signed_volume"][index]
        paired_residual = _residuals(data["paired"][index], volume)
        single_residual = _residuals(data["single"][index], volume)
        # Two parameters were fitted, so two degrees of freedom are spent.
        paired_variance = float(np.sum(paired_residual**2) / (len(index) - 2))
        if paired_variance <= 0.0:
            return float("nan")
        return float(np.sum(single_residual**2) / (len(index) - 2)) / paired_variance

    point = ratio(np.arange(count))

    volume = data["signed_volume"]
    single_residual = _residuals(data["single"], volume)
    paired_residual = _residuals(data["paired"], volume)

    generator = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=float)
    for step in range(resamples):
        draws[step] = ratio(generator.integers(0, count, count))
    draws = draws[np.isfinite(draws)]
    lower, upper = (float(v) for v in np.percentile(draws, [2.5, 97.5]))

    return {
        "estimator": "residual variance after regressing out signed lesion volume",
        "prespecified": False,
        "n": count,
        "single_timepoint_residual_sd_percent": float(np.std(single_residual, ddof=2)),
        "paired_change_residual_sd_percent": float(np.std(paired_residual, ddof=2)),
        "pitman_morgan": pitman_morgan(single_residual, paired_residual),
        "variance_ratio": point,
        "variance_ratio_ci_95": [lower, upper],
        "standard_deviation_ratio": math.sqrt(point) if point > 0 else float("nan"),
        "resamples": int(draws.size),
        "fraction_of_resamples_favouring_paired": float(np.mean(draws > 1.0)),
        "interval_excludes_no_improvement": bool(lower > 1.0),
    }


def analyse(measurements: Path, threshold_ml: float, resamples: int, seed: int) -> dict[str, object]:
    single, paired = load(measurements, threshold_ml)
    count = len(single)
    if count < MINIMUM_NULL_SUBJECTS:
        return {
            "null_population_max_ml": threshold_ml,
            "n": count,
            "skipped": f"only {count} null-population subjects; too few to quote a variance",
        }

    result: dict[str, object] = {
        "null_population_max_ml": threshold_ml,
        "n": count,
        "single_timepoint_sd_percent": float(np.std(single, ddof=1)),
        "paired_change_sd_percent": float(np.std(paired, ddof=1)),
        "pitman_morgan": pitman_morgan(single, paired),
    }
    result.update(bootstrap_ratio(single, paired, resamples, seed))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measurements",
        type=Path,
        default=Path("outputs/isles24-paired-mass-effect/paired_mass_effect.csv"),
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/isles24-noise-reduction"))
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    primary = analyse(args.measurements, NULL_POPULATION_MAX_ML, args.resamples, args.seed)
    robustness = [
        analyse(args.measurements, threshold, args.resamples, args.seed)
        for threshold in ROBUSTNESS_THRESHOLDS_ML
        if threshold != NULL_POPULATION_MAX_ML
    ]

    whole_cohort = residual_variance_ratio(load_all(args.measurements), args.resamples, args.seed)

    ratio = primary.get("variance_ratio")
    resolved = primary.get("interval_excludes_no_improvement")

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": STATUS,
        "question": (
            "does using each patient's own admission scan as their control actually reduce "
            "measurement variance, and by enough to matter to a trial"
        ),
        "primary_prespecified": primary,
        "robustness_other_thresholds": robustness,
        "whole_cohort_post_hoc": whole_cohort,
        "sample_size_reading": (
            f"a study using the paired endpoint needs about {ratio:.1f}x fewer subjects than one "
            f"using the single-timepoint endpoint to detect the same effect, because required "
            f"sample size scales with variance"
            if isinstance(ratio, float) and math.isfinite(ratio)
            else "not estimable"
        ),
        "reading": (
            "the noise reduction is resolved: the interval excludes no-improvement"
            if resolved
            else "the noise reduction is NOT resolved at this sample size: the interval includes "
            "no-improvement, so the reduction cannot be quoted as established"
        ),
        "caveat": (
            "the null population is small by construction -- it is the subset of an already "
            "small cohort whose infarcts are too tiny to move a ventricle. The interval is wide "
            "and must be quoted with the point estimate"
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
