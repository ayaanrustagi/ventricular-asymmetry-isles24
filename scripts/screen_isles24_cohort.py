"""Screen the ISLES 2024 training cohort for longitudinal-analysis eligibility.

The released archive pairs a baseline acute session (NCCT, CTA, CTP and derived
perfusion maps) with a follow-up session (DWI, ADC and an expert lesion mask),
all resampled onto the baseline NCCT grid.  That makes it a genuine
baseline-to-follow-up cohort -- but two properties of the release make a naive
screen wrong, and both are checked here:

1. **The perfusion maps carry sentinel backgrounds, not zeros.**  Tmax uses
   -30 outside the perfusion field of view while CBF/CBV/MTT use 0, so a
   clinical threshold applied to the raw array silently includes background.
   The non-sentinel voxels agree exactly across modalities, so they define the
   usable perfusion field of view.

2. **The perfusion field of view does not always cover the follow-up lesion.**
   Coverage varies widely between subjects.  A case whose lesion lies largely
   outside the baseline perfusion volume cannot be predicted from that volume,
   and including it would score the model on information it never received.

This script measures both and writes a per-subject table plus a summary.  It
makes no prediction and fits nothing; it exists so the inclusion rule can be
fixed from cohort structure *before* any outcome is modelled.

Screening only.  Nothing here is a clinical or predictive result.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import json
from pathlib import Path

import nibabel as nib
import numpy as np

# The released Tmax background.  Voxels at this value are outside the perfusion
# field of view, not zero-delay tissue.
TMAX_SENTINEL = -30.0
SENTINEL_TOLERANCE = 1e-6

# Modalities that must be present for a subject to be analysable at all.
REQUIRED_PERFUSION = ("tmax", "cbf", "cbv", "mtt")

STATUS = "cohort structure screening; no prediction, no fitting, no clinical result"
BOUNDARY = (
    "measures data coverage and follow-up lesion size only; lesion volume is a DWI "
    "infarct measure and is not edema volume, midline shift, or a clinical endpoint"
)


def _perfusion_path(root: Path, subject: str, modality: str) -> Path:
    return (
        root
        / "derivatives"
        / subject
        / "ses-01"
        / "perfusion-maps"
        / f"{subject}_ses-01_space-ncct_{modality}.nii.gz"
    )


def _lesion_path(root: Path, subject: str) -> Path:
    return (
        root
        / "derivatives"
        / subject
        / "ses-02"
        / f"{subject}_ses-02_space-ncct_lesion-msk.nii.gz"
    )


def _voxel_volume_ml(affine: np.ndarray) -> float:
    """Voxel volume in millilitres from the image affine."""
    return float(abs(np.linalg.det(affine[:3, :3])) / 1000.0)


def perfusion_field_of_view(tmax: np.ndarray) -> np.ndarray:
    """Boolean mask of voxels inside the released perfusion field of view."""
    return tmax > TMAX_SENTINEL + SENTINEL_TOLERANCE


def screen_subject(root: Path, subject: str) -> dict[str, object]:
    """Coverage and size measurements for one subject.

    Returns a record with `analysable` set False and a stated reason whenever a
    required file is missing or the images disagree, rather than raising: a
    single malformed subject should not abort a cohort screen.
    """
    record: dict[str, object] = {"subject": subject}

    missing = [
        modality
        for modality in REQUIRED_PERFUSION
        if not _perfusion_path(root, subject, modality).is_file()
    ]
    lesion_file = _lesion_path(root, subject)
    if not lesion_file.is_file():
        missing.append("lesion-msk")
    if missing:
        record.update(analysable=False, reason=f"missing: {','.join(sorted(missing))}")
        return record

    tmax_image = nib.load(_perfusion_path(root, subject, "tmax"))
    lesion_image = nib.load(lesion_file)

    if not np.allclose(tmax_image.affine, lesion_image.affine):
        record.update(
            analysable=False,
            reason="baseline and follow-up affines differ; images are not on a common grid",
        )
        return record

    tmax = np.asarray(tmax_image.dataobj, dtype=np.float64)
    lesion = np.asarray(lesion_image.dataobj)
    voxel_ml = _voxel_volume_ml(lesion_image.affine)

    field_of_view = perfusion_field_of_view(tmax)
    lesion_mask = lesion > 0

    # Every released mask seen so far is binary; a graded mask would change what
    # "lesion volume" means, so record it rather than silently thresholding.
    unique_values = np.unique(lesion)
    record["lesion_mask_binary"] = bool(np.array_equal(unique_values, unique_values.astype(bool)))

    lesion_voxels = int(lesion_mask.sum())
    covered_voxels = int((lesion_mask & field_of_view).sum())

    record.update(
        analysable=True,
        voxel_volume_ml=voxel_ml,
        perfusion_fov_ml=float(field_of_view.sum() * voxel_ml),
        lesion_volume_ml=float(lesion_voxels * voxel_ml),
        lesion_voxels=lesion_voxels,
        lesion_covered_fraction=(float(covered_voxels / lesion_voxels) if lesion_voxels else None),
        covered_lesion_volume_ml=float(covered_voxels * voxel_ml),
        hypoperfused_ml=float(((tmax > 6.0) & field_of_view).sum() * voxel_ml),
    )
    return record


def _mask_agreement(root: Path, subject: str) -> float | None:
    """Fraction of voxels where the Tmax and CBV field-of-view masks agree.

    The two are derived from different sentinels, so exact agreement is evidence
    that the field of view is a real shared property of the release rather than
    an artefact of one modality.
    """
    tmax_file = _perfusion_path(root, subject, "tmax")
    cbv_file = _perfusion_path(root, subject, "cbv")
    if not tmax_file.is_file() or not cbv_file.is_file():
        return None
    tmax = np.asarray(nib.load(tmax_file).dataobj, dtype=np.float64)
    cbv = np.asarray(nib.load(cbv_file).dataobj, dtype=np.float64)
    return float((perfusion_field_of_view(tmax) == (cbv != 0)).mean())


def _quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "min": float(array.min()),
        "q1": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "q3": float(np.percentile(array, 75)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="extracted ISLES 2024 train directory containing derivatives/ and raw_data/",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/isles24-cohort-screen"))
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=0.9,
        help="minimum fraction of the follow-up lesion that must lie inside the baseline "
        "perfusion field of view for a subject to be eligible",
    )
    parser.add_argument(
        "--mask-agreement-subjects",
        type=int,
        default=10,
        help="how many subjects to spot-check for cross-modality field-of-view agreement",
    )
    parser.add_argument("--limit", type=int, help="screen only the first N subjects (smoke test)")
    args = parser.parse_args()

    if not 0.0 < args.coverage_threshold <= 1.0:
        raise ValueError("coverage threshold must lie in (0, 1]")

    derivatives = args.root / "derivatives"
    if not derivatives.is_dir():
        raise FileNotFoundError(f"no derivatives/ directory under {args.root}")

    subjects = sorted(path.name for path in derivatives.glob("sub-stroke*") if path.is_dir())
    if args.limit is not None:
        subjects = subjects[: args.limit]
    if not subjects:
        raise FileNotFoundError(f"no sub-stroke* subjects under {derivatives}")

    records = [screen_subject(args.root, subject) for subject in subjects]

    analysable = [record for record in records if record.get("analysable")]
    unanalysable = [record for record in records if not record.get("analysable")]

    coverages = [
        float(record["lesion_covered_fraction"])
        for record in analysable
        if record.get("lesion_covered_fraction") is not None
    ]
    eligible = [
        record
        for record in analysable
        if record.get("lesion_covered_fraction") is not None
        and float(record["lesion_covered_fraction"]) >= args.coverage_threshold
    ]
    empty_lesion = [
        record for record in analysable if record.get("lesion_covered_fraction") is None
    ]

    agreements = [
        value
        for value in (
            _mask_agreement(args.root, record["subject"])
            for record in analysable[: args.mask_agreement_subjects]
        )
        if value is not None
    ]

    args.out.mkdir(parents=True, exist_ok=True)

    field_names = sorted({key for record in records for key in record})
    table = args.out / "cohort_screen.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(records)

    summary: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": STATUS,
        "boundary": BOUNDARY,
        "root": str(args.root),
        "subjects_found": len(subjects),
        "analysable": len(analysable),
        "unanalysable": [
            {"subject": record["subject"], "reason": record["reason"]} for record in unanalysable
        ],
        "coverage_threshold": args.coverage_threshold,
        "eligible": len(eligible),
        "excluded_by_coverage": len(analysable) - len(eligible) - len(empty_lesion),
        "empty_follow_up_lesion": len(empty_lesion),
        "field_of_view_mask_agreement": {
            "subjects_checked": len(agreements),
            "minimum": float(min(agreements)) if agreements else None,
            "note": "Tmax-sentinel and CBV-zero masks compared; agreement near 1 means the "
            "perfusion field of view is a shared property of the release",
        },
        "coverage_note": (
            "lesion_covered_fraction is the share of the follow-up lesion lying inside the "
            "baseline perfusion field of view; a low value means the baseline imaging never "
            "observed the tissue that later infarcted"
        ),
        "outputs": ["cohort_screen.csv", "summary.json"],
    }
    if coverages:
        summary["lesion_covered_fraction_distribution"] = _quantiles(coverages)
    if analysable:
        summary["perfusion_fov_ml_distribution"] = _quantiles(
            [float(record["perfusion_fov_ml"]) for record in analysable]
        )
        summary["lesion_volume_ml_distribution"] = _quantiles(
            [float(record["lesion_volume_ml"]) for record in analysable]
        )

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
