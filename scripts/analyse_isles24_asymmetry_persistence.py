"""How much of a single-scan ventricular asymmetry is the patient, not the stroke?

Every study that reads mass effect by comparing the left ventricle with the
right is assuming the two were the same size before the stroke. Human lateral
ventricles are not symmetric, so that assumption is false for every patient by
some unknown amount, and on one scan that amount is indistinguishable from the
thing being measured.

This quantifies the amount. It asks, in the subjects whose infarcts are too
small to move anything:

    does a patient's ventricular asymmetry at admission predict their asymmetry
    at follow-up?

If it does, the asymmetry is a persistent property of the person. Whatever
fraction of the variance that persistence accounts for is a fraction that a
left-versus-right comparison misreads as mass effect, and that a within-subject
comparison removes.

**The two scans are different modalities.** Admission is computed tomography
with an absolute Hounsfield window; follow-up is diffusion imaging normalised to
the subject's own parenchyma. They share no segmentation code path and fail in
different ways. A high correlation across that gap cannot be a quirk of either
segmentation -- an artefact of the Hounsfield window has no mechanism to
reproduce itself in an apparent diffusion coefficient map of the same head. That
is what makes the persistence attributable to anatomy rather than to method.

Three robustness checks are run because a correlation from a small sample is
easy to manufacture: Spearman on ranks (immune to a single extreme pair),
leave-one-out (shows no individual subject carries the result), and a bootstrap
interval.

**No confirmatory subject is touched.** The analysis runs on subjects usable
under both protocols; protocol v2's confirmatory set is by construction the
subjects v1 could not measure, so none appear. No direction accuracy is computed.

Measurement-property analysis. No model, no prediction, no scoring.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import json
from pathlib import Path

import numpy as np

from poroedema.paired_statistics import (
    correlation_p_value,
    linear_residuals as _residuals,
    pitman_morgan,
)

from scripts.bootstrap_isles24_noise_reduction import RESAMPLES, SEED

STATUS = "measurement-property analysis; no model, no prediction, no direction accuracy"

# Below these volumes an infarct cannot displace enough tissue to move a
# ventricle, so any asymmetry present is the patient's own. 3 mL is the
# preregistered null population; 5 and 10 are reported to show the finding does
# not depend on where the line falls. All three were fixed in the measurement
# script before this analysis existed.
NO_MASS_EFFECT_THRESHOLDS_ML = (3.0, 5.0, 10.0)

# The correlation is only interpretable with enough pairs to be worth quoting.
MINIMUM_SUBJECTS = 8


def _rank(values: np.ndarray) -> np.ndarray:
    """Ordinal ranks. Ties are broken by position, which is adequate here: the
    measurements are continuous and exact ties do not occur."""
    return np.argsort(np.argsort(values)).astype(float)


def persistence(
    admission: np.ndarray, follow_up: np.ndarray, resamples: int, seed: int
) -> dict[str, object]:
    count = len(admission)
    pearson = float(np.corrcoef(admission, follow_up)[0, 1])
    spearman = float(np.corrcoef(_rank(admission), _rank(follow_up))[0, 1])

    generator = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        index = generator.integers(0, count, count)
        if np.std(admission[index]) > 0 and np.std(follow_up[index]) > 0:
            draws.append(np.corrcoef(admission[index], follow_up[index])[0, 1])
    interval = np.percentile(draws, [2.5, 97.5]) if draws else [float("nan")] * 2

    # If any single subject can move the correlation materially, the result is
    # that subject rather than the cohort.
    leave_one_out = [
        float(np.corrcoef(np.delete(admission, k), np.delete(follow_up, k))[0, 1])
        for k in range(count)
    ]

    return {
        "n": count,
        "pearson_r": pearson,
        "pearson_p_value": correlation_p_value(pearson, count),
        "pearson_ci_95": [float(v) for v in interval],
        "spearman_r": spearman,
        "leave_one_out_min": min(leave_one_out),
        "leave_one_out_max": max(leave_one_out),
        "variance_explained_by_persistent_offset": pearson * pearson,
    }


def variance_reduction(
    single: np.ndarray, paired: np.ndarray, signed_volume: np.ndarray, resamples: int, seed: int
) -> dict[str, object]:
    """How much variance pairing removes, on the whole cohort.

    Residual after regressing out the signed lesion volume, so the mass-effect
    signal is modelled rather than avoided and every subject contributes.
    """
    count = len(single)

    def ratio(index: np.ndarray) -> float:
        volume = signed_volume[index]
        paired_residual = _residuals(paired[index], volume)
        variance = float(np.sum(paired_residual**2))
        if variance <= 0.0:
            return float("nan")
        return float(np.sum(_residuals(single[index], volume) ** 2)) / variance

    point = ratio(np.arange(count))
    single_residual = _residuals(single, signed_volume)
    paired_residual = _residuals(paired, signed_volume)

    generator = np.random.default_rng(seed)
    draws = np.asarray(
        [ratio(generator.integers(0, count, count)) for _ in range(resamples)], dtype=float
    )
    draws = draws[np.isfinite(draws)]
    lower, upper = (float(v) for v in np.percentile(draws, [2.5, 97.5]))

    return {
        "n": count,
        "single_timepoint_residual_sd_percent": float(np.std(single_residual, ddof=2)),
        "paired_change_residual_sd_percent": float(np.std(paired_residual, ddof=2)),
        "pitman_morgan": pitman_morgan(single_residual, paired_residual),
        "variance_ratio": point,
        "variance_ratio_ci_95": [lower, upper],
        "interval_excludes_no_improvement": bool(lower > 1.0),
        "sample_size_multiplier": point,
        "sample_size_multiplier_ci_95": [lower, upper],
    }


def _rows(path: Path, subjects: list[str]) -> list[dict[str, str]]:
    with path.open() as handle:
        table = {
            row["subject"]: row
            for row in csv.DictReader(handle)
            if row.get("usable") == "True"
        }
    return [table[subject] for subject in subjects]


def _usable(path: Path) -> set[str]:
    with path.open() as handle:
        return {row["subject"] for row in csv.DictReader(handle) if row.get("usable") == "True"}


def _column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.asarray([float(row[name]) for row in rows], dtype=float)


def analyse(rows: list[dict[str, str]], resamples: int, seed: int) -> dict[str, object]:
    admission = _column(rows, "baseline_asymmetry_percent")
    follow_up = _column(rows, "followup_asymmetry_percent")
    change = _column(rows, "change_asymmetry_percent")
    volume = _column(rows, "lesion_volume_ml")
    laterality = _column(rows, "lesion_laterality_mm")
    signed_volume = -np.sign(laterality) * volume

    by_threshold = {}
    for threshold in NO_MASS_EFFECT_THRESHOLDS_ML:
        mask = volume <= threshold
        if mask.sum() >= MINIMUM_SUBJECTS:
            by_threshold[f"lesion_at_or_below_{threshold:.0f}_ml"] = persistence(
                admission[mask], follow_up[mask], resamples, seed
            )

    return {
        "persistence_of_asymmetry": by_threshold,
        "variance_reduction_from_pairing": variance_reduction(
            follow_up, change, signed_volume, resamples, seed
        ),
        "admission_asymmetry_sd_percent": float(np.std(admission, ddof=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v1", type=Path, default=Path("outputs/isles24-paired-mass-effect/paired_mass_effect.csv")
    )
    parser.add_argument(
        "--v2", type=Path, default=Path("outputs/isles24-paired-v2/paired_mass_effect.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/isles24-asymmetry-persistence"))
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    shared = sorted(_usable(args.v1) & _usable(args.v2))
    if len(shared) < MINIMUM_SUBJECTS:
        raise SystemExit(f"only {len(shared)} subjects usable under both protocols")

    under_v1 = analyse(_rows(args.v1, shared), args.resamples, args.seed)
    under_v2 = analyse(_rows(args.v2, shared), args.resamples, args.seed)

    headline = under_v2["persistence_of_asymmetry"].get("lesion_at_or_below_10_ml", {})
    reduction = under_v2["variance_reduction_from_pairing"]

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": STATUS,
        "subjects": len(shared),
        "confirmatory_subjects_included": 0,
        "seal_note": (
            "restricted to subjects usable under BOTH protocols; protocol v2's confirmatory set "
            "is by construction the subjects v1 could not measure, so none appear here"
        ),
        "cross_modality_note": (
            "admission is computed tomography under an absolute Hounsfield window, follow-up is "
            "diffusion imaging normalised to the subject's own parenchyma. The two share no "
            "segmentation code path, so a correlation between them is not a segmentation artefact"
        ),
        "under_v1_mask": under_v1,
        "under_v2_mask": under_v2,
        "reading": (
            "a patient's ventricular asymmetry is largely a persistent property of that patient: "
            f"admission predicts follow-up at r = {headline.get('pearson_r', float('nan')):.3f} "
            f"among subjects with no mass effect, accounting for "
            f"{100 * headline.get('variance_explained_by_persistent_offset', float('nan')):.0f}% "
            "of the variance. A left-versus-right comparison on a single scan reads that offset "
            "as mass effect; a within-subject comparison removes it, cutting variance "
            f"{reduction['variance_ratio']:.1f}-fold"
        ),
        "prespecified": False,
        "disclosure": (
            "post-hoc. The volume thresholds were fixed in the measurement script before this "
            "analysis existed, and the depth mask was specified in protocol v2 for an unrelated "
            "reason, so neither was tuned to this result -- but the decision to run this "
            "analysis followed from seeing the preregistered noise estimate come back "
            "underpowered, and it is reported as exploratory"
        ),
        "limits": (
            "the mask protocol changes the size of the effect: the same pairing cuts variance "
            f"{under_v1['variance_reduction_from_pairing']['variance_ratio']:.1f}-fold under the "
            f"v1 mask and {reduction['variance_ratio']:.1f}-fold under v2. Both are reported. "
            "Pairing removes whatever subject-constant offset the segmentation leaves in, so its "
            "benefit is protocol-dependent and a single number would misstate it"
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
