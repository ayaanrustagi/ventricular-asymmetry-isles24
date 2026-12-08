"""Export a blinded subset of scans for manual lateral-ventricle delineation.

Reviewers asked whether the automated fluid segmentation agrees with a human
rater. This writes the scans a rater needs and nothing else.

Selection is fixed before any manual mask exists: ten subjects drawn at random
under a fixed seed from the 64 analysed subjects, five with infarcts of 10 mL or
less and five above, so agreement is checked both where the persistence result
lives and where mass effect is present.

Blinding: each scan gets a random case code, admission CT and follow-up ADC are
shuffled together, and the key linking codes to subjects and timepoints is
written to a separate folder the rater should not open until tracing is done.
The rater therefore traces each scan without knowing which other scan belongs to
the same patient, the infarct side, or the automated result.

Only subjects already usable under both protocols are eligible, so no protocol
v2 confirmatory subject is exported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

SEED = 20261207
PER_STRATUM = 5
SMALL_INFARCT_ML = 10.0


def _usable(path: Path) -> dict[str, dict[str, str]]:
    with path.open() as handle:
        return {row["subject"]: row for row in csv.DictReader(handle) if row.get("usable") == "True"}


def select_subjects(v1: Path, v2: Path, seed: int = SEED) -> list[str]:
    under_v1, under_v2 = _usable(v1), _usable(v2)
    shared = sorted(set(under_v1) & set(under_v2))
    volume = {subject: float(under_v2[subject]["lesion_volume_ml"]) for subject in shared}
    small = [s for s in shared if volume[s] <= SMALL_INFARCT_ML]
    large = [s for s in shared if volume[s] > SMALL_INFARCT_ML]
    generator = np.random.default_rng(seed)
    chosen = list(generator.choice(small, PER_STRATUM, replace=False))
    chosen += list(generator.choice(large, PER_STRATUM, replace=False))
    return sorted(str(s) for s in chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--v1", type=Path, default=Path("outputs/isles24-paired-mass-effect/paired_mass_effect.csv")
    )
    parser.add_argument(
        "--v2", type=Path, default=Path("outputs/isles24-paired-v2/paired_mass_effect.csv")
    )
    args = parser.parse_args()

    subjects = select_subjects(args.v1, args.v2)
    scans = []
    for subject in subjects:
        scans.append(
            (subject, "admission_ct", args.root / "raw_data" / subject / "ses-01" / f"{subject}_ses-01_ncct.nii.gz")
        )
        scans.append(
            (
                subject,
                "followup_adc",
                args.root / "derivatives" / subject / "ses-02" / f"{subject}_ses-02_space-ncct_adc.nii.gz",
            )
        )
    missing = [str(path) for _, _, path in scans if not path.is_file()]
    if missing:
        raise SystemExit(f"missing imaging: {missing}")

    order = np.random.default_rng(SEED + 1).permutation(len(scans))
    images = args.out / "images"
    masks = args.out / "masks"
    key_dir = args.out / "_key_do_not_open_until_done"
    for folder in (images, masks, key_dir):
        folder.mkdir(parents=True, exist_ok=True)

    key_rows = []
    for position, index in enumerate(order, start=1):
        subject, timepoint, source = scans[index]
        code = f"case_{position:02d}"
        shutil.copyfile(source, images / f"{code}.nii.gz")
        key_rows.append({"code": code, "subject": subject, "timepoint": timepoint})

    with (key_dir / "key.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["code", "subject", "timepoint"])
        writer.writeheader()
        writer.writerows(sorted(key_rows, key=lambda row: row["code"]))

    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "subjects": len(subjects),
        "scans": len(scans),
        "selection": f"{PER_STRATUM} at or below {SMALL_INFARCT_ML:g} mL and {PER_STRATUM} above, "
        "random under a fixed seed from the 64 subjects usable under both protocols",
        "membership_sha256": hashlib.sha256(",".join(subjects).encode()).hexdigest(),
    }
    (key_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
