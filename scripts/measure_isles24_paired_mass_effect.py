"""Measure the CHANGE in ventricular asymmetry, using each patient as their own control.

The single-timepoint endpoint scores 70% overall and only 92% on large lesions,
and the reason is now clear: measurement noise on the asymmetry is about 8% --
large enough that the derived analysis population collapses to eight subjects.

Most of that spread is not measurement error at all. **Human ventricles are
naturally asymmetric.** Comparing left with right assumes a symmetric baseline
that does not exist, so every subject carries an unknown constant offset, and
that offset is indistinguishable from mass effect in a single scan.

The cohort already contains the fix. The admission scan is acquired within hours
of onset, before appreciable oedema, so it measures each patient's *own* natural
asymmetry. Subtracting it removes the offset exactly:

    change = asymmetry(follow-up) - asymmetry(admission)

Each patient becomes their own control, and what remains is the asymmetry that
developed between the two scans -- which is the quantity a mass-effect model
actually predicts.

The two scans are different modalities, so fluid is segmented differently in
each: an absolute Hounsfield window on computed tomography, which is calibrated,
and a ratio to the subject's own parenchyma on diffusion imaging, which is not.
Both produce a *ratio* within their own scan, so the modality difference largely
cancels in the subtraction. It does not cancel perfectly, and that residual is
stated as a limitation rather than assumed away.

Measurement only. No model is run and no prediction is made here.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from poroedema.exact_binomial import binomial_tail_probability
from poroedema.mass_effect import (
    VENTRICULAR_DEPTH_MM,
    cerebrospinal_fluid_mask,
    computed_tomography_fluid_mask,
    deep_brain_mask,
    estimate_midsagittal_plane,
    lesion_laterality_mm,
    measure_ventricular_asymmetry,
)

STATUS = "paired within-subject mass-effect measurement; no model, no prediction"
BOUNDARY = (
    "change in ventricular fluid asymmetry between admission and follow-up imaging; a "
    "mass-effect proxy on this cohort, not a clinical midline-shift measurement or a diagnosis"
)


def measure_subject(
    root: Path,
    subject: str,
    ventricular_depth_mm: float = VENTRICULAR_DEPTH_MM,
    exclude_lesion: bool = False,
) -> dict[str, object]:
    record: dict[str, object] = {"subject": subject}
    derivatives = root / "derivatives" / subject
    adc_file = derivatives / "ses-02" / f"{subject}_ses-02_space-ncct_adc.nii.gz"
    lesion_file = derivatives / "ses-02" / f"{subject}_ses-02_space-ncct_lesion-msk.nii.gz"
    ncct_file = root / "raw_data" / subject / "ses-01" / f"{subject}_ses-01_ncct.nii.gz"
    if not all(path.is_file() for path in (adc_file, lesion_file, ncct_file)):
        record.update(measured=False, reason="missing imaging")
        return record

    lesion_image = nib.load(lesion_file)
    spacing = np.abs(np.diag(lesion_image.affine)[:3]).astype(float)
    voxel_ml = float(abs(np.linalg.det(lesion_image.affine[:3, :3])) / 1000.0)
    lesion = np.asarray(lesion_image.dataobj) > 0
    if not lesion.any():
        record.update(measured=False, reason="empty lesion mask")
        return record

    computed_tomography = np.asarray(nib.load(ncct_file).dataobj)
    try:
        plane = estimate_midsagittal_plane(computed_tomography[::2, ::2, :])
    except ValueError as error:
        record.update(measured=False, reason=f"midsagittal estimate failed: {error}")
        return record
    midline_index = plane.index * 2

    record["lesion_laterality_mm"] = lesion_laterality_mm(lesion, midline_index, float(spacing[0]))
    lesion_region = lesion if exclude_lesion else None
    del lesion

    adc = np.asarray(nib.load(adc_file).dataobj)
    # Both timepoints are restricted to the same anatomical region. The
    # diffusion volume is already resampled onto this grid, so its support is a
    # brain mask valid for both -- without it the Hounsfield window also selects
    # orbit, scalp and skull-base fluid and returns several hundred millilitres
    # where a ventricle holds tens.
    brain = adc > 0

    # Ventricles only. A fluid window cannot tell ventricular fluid from sulcal
    # or subarachnoid fluid, and on computed tomography the difference is the
    # whole measurement: the unrestricted window returned 150-280 mL where a
    # ventricle holds tens, and the plausibility guard discarded a quarter of
    # the cohort for it. Depth from the brain surface separates them on anatomy
    # rather than on a tuned intensity threshold, and is applied to BOTH
    # timepoints so the paired difference stays a like-for-like comparison.
    if ventricular_depth_mm > 0.0:
        brain = brain & deep_brain_mask(brain, spacing, ventricular_depth_mm)

    # Sensitivity analysis for a circularity that would manufacture the
    # predicted direction with no mass effect at all.
    #
    # Acute infarct is HYPODENSE on computed tomography -- grey-white
    # differentiation is lost and the tissue falls from about 35-40 toward
    # 20-25 Hounsfield units. The fluid window here is 0-18, so part of the
    # infarct can be counted as *fluid*, on the lesion side, at baseline, in
    # proportion to lesion size. At follow-up the same tissue has RESTRICTED
    # diffusion and is excluded by the ratio window. The infarct is therefore
    # fluid at one timepoint and not the other, and the subtraction reports
    # "the lesion side lost fluid" -- exactly the predicted direction, with no
    # ventricle having moved. Worse, the artefact scales with lesion volume, so
    # it would be strongest in precisely the large-lesion subgroup that carries
    # the headline.
    #
    # Removing the infarct from the measurement region at BOTH timepoints
    # eliminates it. If the result survives, the objection is answered; if it
    # collapses, the result was the artefact.
    if lesion_region is not None:
        brain = brain & ~lesion_region

    # Admission: the patient's own natural asymmetry, before oedema.
    baseline = measure_ventricular_asymmetry(
        computed_tomography_fluid_mask(computed_tomography) & brain,
        midline_index,
        voxel_ml,
        float(spacing[0]),
    )
    del computed_tomography

    try:
        follow_up_mask = cerebrospinal_fluid_mask(adc) & brain
    except ValueError as error:
        record.update(measured=False, reason=f"fluid segmentation failed: {error}")
        return record
    finally:
        del adc, brain
    follow_up = measure_ventricular_asymmetry(follow_up_mask, midline_index, voxel_ml, float(spacing[0]))
    del follow_up_mask

    flags = [f"baseline: {flag}" for flag in baseline.quality_flags]
    flags += [f"follow-up: {flag}" for flag in follow_up.quality_flags]
    if not plane.reliable:
        flags.append("midsagittal optimum at the search boundary")

    record.update(
        measured=True,
        baseline_asymmetry_percent=baseline.asymmetry_percent,
        followup_asymmetry_percent=follow_up.asymmetry_percent,
        change_asymmetry_percent=float(follow_up.asymmetry_percent - baseline.asymmetry_percent),
        baseline_fluid_ml=float(baseline.left_ml + baseline.right_ml),
        followup_fluid_ml=float(follow_up.left_ml + follow_up.right_ml),
        quality_flags=";".join(flags),
        usable=not flags,
    )
    return record


def _accuracy(laterality: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """Fraction with the mechanically expected sign, and its significance."""
    valid = np.isfinite(laterality) & np.isfinite(values) & (laterality != 0) & (values != 0)
    if not valid.any():
        return {"n": 0}
    correct = (laterality[valid] < 0) == (values[valid] > 0)
    trials, successes = int(valid.sum()), int(correct.sum())
    return {
        "n": trials,
        "correct": successes,
        "accuracy": float(successes / trials),
        "p_value": binomial_tail_probability(successes, trials),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/isles24-paired-mass-effect"))
    parser.add_argument(
        "--screen", type=Path, default=Path("outputs/isles24-cohort-screen/cohort_screen.csv")
    )
    parser.add_argument("--split", type=Path, default=Path("outputs/isles24-split/split.csv"))
    parser.add_argument("--coverage-threshold", type=float, default=0.9)
    parser.add_argument(
        "--ventricular-depth-mm",
        type=float,
        default=VENTRICULAR_DEPTH_MM,
        help="depth inside the brain surface below which fluid is treated as sulcal, not ventricular; 0 disables",
    )
    parser.add_argument(
        "--exclude-lesion",
        action="store_true",
        help="remove the infarct from the measurement region at both timepoints; "
        "sensitivity analysis against the computed-tomography hypodensity artefact",
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    eligible: dict[str, float] = {}
    with args.screen.open() as handle:
        for row in csv.DictReader(handle):
            coverage = row.get("lesion_covered_fraction")
            if row.get("analysable") != "True" or not coverage:
                continue
            if float(coverage) >= args.coverage_threshold:
                eligible[row["subject"]] = float(row["lesion_volume_ml"])

    split: dict[str, str] = {}
    if args.split.is_file():
        with args.split.open() as handle:
            split = {row["subject"]: row["split"] for row in csv.DictReader(handle)}

    subjects = sorted(eligible)
    if args.limit is not None:
        subjects = subjects[: args.limit]

    records = []
    for subject in subjects:
        record = measure_subject(
            args.root, subject, args.ventricular_depth_mm, args.exclude_lesion
        )
        record["lesion_volume_ml"] = eligible[subject]
        record["split"] = split.get(subject, "unassigned")
        records.append(record)

    usable = [record for record in records if record.get("usable")]
    laterality = np.array([float(record["lesion_laterality_mm"]) for record in usable])
    change = np.array([float(record["change_asymmetry_percent"]) for record in usable])
    single = np.array([float(record["followup_asymmetry_percent"]) for record in usable])
    volumes = np.array([float(record["lesion_volume_ml"]) for record in usable])

    args.out.mkdir(parents=True, exist_ok=True)
    field_names = sorted({key for record in records for key in record})
    with (args.out / "paired_mass_effect.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(records)

    summary: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": STATUS,
        "boundary": BOUNDARY,
        "eligible": len(subjects),
        "usable": len(usable),
        "excluded_reasons": sorted(
            {str(r.get("reason") or r.get("quality_flags")) for r in records if not r.get("usable")}
        ),
        "outputs": ["paired_mass_effect.csv", "summary.json"],
        "comparison_note": (
            "'single_timepoint' repeats the follow-up-only endpoint on the SAME subjects, so the "
            "two rows differ only in whether each patient's own admission asymmetry was subtracted"
        ),
    }

    for label, values in (("single_timepoint", single), ("paired_change", change)):
        subgroups: dict[str, object] = {"all": _accuracy(laterality, values)}
        for threshold in (10.0, 30.0, 50.0):
            mask = volumes > threshold
            if mask.sum() >= 5:
                subgroups[f"lesion_above_{threshold:.0f}_ml"] = _accuracy(
                    laterality[mask], values[mask]
                )
        # Spread among subjects too small to show mass effect estimates the noise.
        null_mask = volumes <= 3.0
        if null_mask.sum() >= 5:
            subgroups["noise_sd_percent"] = float(np.std(values[null_mask], ddof=1))
        summary[label] = subgroups

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
