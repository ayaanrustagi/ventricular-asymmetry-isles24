"""Screen the diffusion maps for whether a fluid population is present at all.

A quarter of the paired cohort was discarded by a post-hoc plausibility guard
that fired on the *result* -- "implausibly little central fluid" -- without ever
saying why. That is an unsatisfying exclusion criterion: it inspects the number
the pipeline produced rather than the scan the number came from, so it cannot be
stated in advance and cannot be checked by a reader.

The cause turns out to be visible in the diffusion map itself. A usable apparent
diffusion coefficient map is strongly bimodal: parenchyma forms a sharp peak,
and cerebrospinal fluid -- which diffuses three to four times faster -- forms a
long tail well above it. Some maps in this release have no such tail. Their
histogram is broad and flat and stops dead at about twice the parenchymal
median, which is *below* where fluid should sit. The fluid contrast has been
destroyed somewhere upstream, most likely by clipping.

No threshold can recover it. Any ratio window either sits below the cutoff and
selects parenchyma, or above it and selects nothing -- which is exactly the
0.0 mL the guard was reporting.

So the criterion becomes a property of the scan:

    contrast = percentile(ADC, 99.5) / median(ADC)

On a map with a fluid population this is comfortably above three. On a clipped
map it is about two, because two is where the clip is. The statistic is computed
from the diffusion map alone -- it never sees the lesion, the side, or the
outcome -- so it can be applied blind, and it explains the exclusions instead of
merely performing them.

Screening only. No model is run and no prediction is made here.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from poroedema.mass_effect import (
    FLUID_CONTRAST_PERCENTILE,
    MAXIMUM_FLUID_CONTRAST,
    MINIMUM_FLUID_CONTRAST,
    adc_fluid_contrast,
)

STATUS = "diffusion-map quality screen; no model, no prediction"
BOUNDARY = (
    "whether a diffusion map retains a resolvable fluid population; an imaging-quality "
    "criterion, not a judgement about the patient"
)


def screen_subject(root: Path, subject: str) -> dict[str, object]:
    record: dict[str, object] = {"subject": subject}
    adc_file = (
        root / "derivatives" / subject / "ses-02" / f"{subject}_ses-02_space-ncct_adc.nii.gz"
    )
    if not adc_file.is_file():
        record.update(screened=False, reason="missing diffusion map")
        return record

    adc = np.asarray(nib.load(adc_file).dataobj).astype(float)
    try:
        contrast = adc_fluid_contrast(adc)
    except ValueError as error:
        record.update(screened=False, reason=str(error))
        return record

    if contrast < MINIMUM_FLUID_CONTRAST:
        verdict = "clipped: no fluid population above parenchyma"
    elif contrast > MAXIMUM_FLUID_CONTRAST:
        verdict = "corrupt: intensity range physically impossible for a diffusion map"
    else:
        verdict = "usable"

    record.update(
        screened=True,
        fluid_contrast=contrast,
        verdict=verdict,
        has_fluid_population=MINIMUM_FLUID_CONTRAST <= contrast <= MAXIMUM_FLUID_CONTRAST,
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/isles24-adc-contrast"))
    parser.add_argument(
        "--screen", type=Path, default=Path("outputs/isles24-cohort-screen/cohort_screen.csv")
    )
    parser.add_argument("--coverage-threshold", type=float, default=0.9)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    eligible: list[str] = []
    with args.screen.open() as handle:
        for row in csv.DictReader(handle):
            coverage = row.get("lesion_covered_fraction")
            if row.get("analysable") != "True" or not coverage:
                continue
            if float(coverage) >= args.coverage_threshold:
                eligible.append(row["subject"])

    subjects = sorted(eligible)
    if args.limit is not None:
        subjects = subjects[: args.limit]

    records = [screen_subject(args.root, subject) for subject in subjects]

    args.out.mkdir(parents=True, exist_ok=True)
    field_names = sorted({key for record in records for key in record})
    with (args.out / "adc_contrast.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(records)

    screened = [record for record in records if record.get("screened")]
    contrasts = np.array([float(record["fluid_contrast"]) for record in screened])
    intact = int(sum(1 for record in screened if record["has_fluid_population"]))

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": STATUS,
        "boundary": BOUNDARY,
        "minimum_fluid_contrast": MINIMUM_FLUID_CONTRAST,
        "maximum_fluid_contrast": MAXIMUM_FLUID_CONTRAST,
        "fluid_percentile": FLUID_CONTRAST_PERCENTILE,
        "eligible": len(subjects),
        "screened": len(screened),
        "with_fluid_population": intact,
        "clipped": sum(1 for r in screened if r["verdict"].startswith("clipped")),
        "corrupt": sum(1 for r in screened if r["verdict"].startswith("corrupt")),
        "contrast_percentiles": {
            name: float(np.percentile(contrasts, value))
            for name, value in (("p5", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95))
        }
        if contrasts.size
        else {},
        "outputs": ["adc_contrast.csv", "summary.json"],
    }

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
