"""Did the v2 depth mask reduce the paired endpoint's measurement noise?

The paired endpoint trades one error source for another. It removes each
subject's natural ventricular asymmetry, which is large, and adds segmentation
error from the admission computed tomography, which is a different modality with
its own failure modes. `isles24-paired-endpoint.md` section 5 predicted this
before any of it was measured, and the noise analysis then found the signature:
between the 3 mL and 5 mL null populations the single-timepoint spread barely
moves (8.09% to 8.31%) while the paired spread jumps (4.89% to 7.22%). Pairing
is not failing on average -- it is occasionally adding a large error.

Protocol v2's depth mask exists to fix exactly that added term. It was specified
for an unrelated reason -- a Hounsfield window cannot separate ventricular from
sulcal fluid, so baseline computed tomography returned 150-280 mL where a
ventricle holds tens -- and specified *before* this noise analysis existed. So
this is a prediction the mask was not tuned to satisfy.

**The confirmatory set is not touched here.** The comparison runs on the 64
subjects usable under *both* protocols. Protocol v2's confirmatory set is by
definition the subjects v1 could *not* measure, so restricting to the
intersection excludes every one of them. This script computes no direction
accuracy of any kind, on any subgroup, and will refuse to run if asked to
include subjects outside the intersection.

Measurement-property comparison only. No model, no prediction, no scoring.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import json
import math
from pathlib import Path

import numpy as np

from poroedema.paired_statistics import linear_residuals as _residuals, pitman_morgan

from scripts.bootstrap_isles24_noise_reduction import (
    NULL_POPULATION_MAX_ML,
    RESAMPLES,
    SEED,
)

STATUS = "measurement-noise comparison between mask protocols; no direction accuracy computed"


def _read(path: Path) -> dict[str, dict[str, str]]:
    with path.open() as handle:
        return {
            row["subject"]: row
            for row in csv.DictReader(handle)
            if row.get("usable") == "True"
        }


def _column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.asarray([float(row[name]) for row in rows], dtype=float)


def _signed_volume(rows: list[dict[str, str]]) -> np.ndarray:
    volume = _column(rows, "lesion_volume_ml")
    laterality = _column(rows, "lesion_laterality_mm")
    return -np.sign(laterality) * volume


def _residual_sd(rows: list[dict[str, str]], endpoint: str) -> tuple[np.ndarray, float]:
    residual = _residuals(_column(rows, endpoint), _signed_volume(rows))
    return residual, float(np.std(residual, ddof=2))


def _ratio_interval(
    numerator: np.ndarray, denominator: np.ndarray, resamples: int, seed: int
) -> dict[str, object]:
    """Bootstrap interval on a variance ratio between two paired residual sets."""
    count = len(numerator)

    def ratio(index: np.ndarray) -> float:
        lower_variance = float(np.var(denominator[index], ddof=1))
        if lower_variance <= 0.0:
            return float("nan")
        return float(np.var(numerator[index], ddof=1)) / lower_variance

    point = ratio(np.arange(count))
    generator = np.random.default_rng(seed)
    draws = np.asarray(
        [ratio(generator.integers(0, count, count)) for _ in range(resamples)], dtype=float
    )
    draws = draws[np.isfinite(draws)]
    lower, upper = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
    return {
        "variance_ratio": point,
        "variance_ratio_ci_95": [lower, upper],
        "standard_deviation_ratio": math.sqrt(point) if point > 0 else float("nan"),
        "fraction_of_resamples_favouring_numerator_being_noisier": float(np.mean(draws > 1.0)),
        "interval_excludes_no_difference": bool(lower > 1.0 or upper < 1.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v1", type=Path, default=Path("outputs/isles24-paired-mass-effect/paired_mass_effect.csv")
    )
    parser.add_argument(
        "--v2", type=Path, default=Path("outputs/isles24-paired-v2/paired_mass_effect.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/isles24-mask-noise"))
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    v1, v2 = _read(args.v1), _read(args.v2)
    shared = sorted(set(v1) & set(v2))
    if not shared:
        raise SystemExit("no subjects measurable under both protocols; nothing to compare")

    v1_rows = [v1[subject] for subject in shared]
    v2_rows = [v2[subject] for subject in shared]

    v1_paired_residual, v1_paired_sd = _residual_sd(v1_rows, "change_asymmetry_percent")
    v2_paired_residual, v2_paired_sd = _residual_sd(v2_rows, "change_asymmetry_percent")
    v2_single_residual, v2_single_sd = _residual_sd(v2_rows, "followup_asymmetry_percent")

    # Does the new mask make the paired endpoint quieter, on the same people?
    mask_effect = {
        "question": "does the v2 depth mask reduce paired-endpoint noise on the same subjects",
        "v1_mask_residual_sd_percent": v1_paired_sd,
        "v2_mask_residual_sd_percent": v2_paired_sd,
        "pitman_morgan": pitman_morgan(v1_paired_residual, v2_paired_residual),
        **_ratio_interval(v1_paired_residual, v2_paired_residual, args.resamples, args.seed),
    }

    # And under the better mask, is pairing itself worth doing?
    pairing_effect = {
        "question": "under the v2 mask, does pairing beat a single timepoint",
        "single_timepoint_residual_sd_percent": v2_single_sd,
        "paired_change_residual_sd_percent": v2_paired_sd,
        "pitman_morgan": pitman_morgan(v2_single_residual, v2_paired_residual),
        **_ratio_interval(v2_single_residual, v2_paired_residual, args.resamples, args.seed),
    }

    null_count = int((_column(v2_rows, "lesion_volume_ml") <= NULL_POPULATION_MAX_ML).sum())

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": STATUS,
        "subjects_compared": len(shared),
        "confirmatory_subjects_included": 0,
        "seal_note": (
            "restricted to subjects usable under BOTH protocols. Protocol v2's confirmatory set "
            "is by construction the subjects v1 could not measure, so none of them appear here. "
            "No direction accuracy is computed on any subgroup"
        ),
        "estimator": (
            "residual standard deviation after regressing each endpoint on signed lesion volume, "
            "which keeps every subject instead of the "
            f"{null_count} whose infarcts are small enough to carry no signal"
        ),
        "mask_effect": mask_effect,
        "pairing_effect_under_v2_mask": pairing_effect,
        "prespecified": False,
        "disclosure": (
            "post-hoc. The depth mask was specified in protocol v2 before this noise analysis "
            "existed and for an unrelated reason, so the mask was not tuned to this endpoint -- "
            "but the decision to run this comparison was made after seeing the v1 noise result"
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
