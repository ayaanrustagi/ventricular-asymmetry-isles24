"""Pull the clinical outcome and baseline tables out of the ISLES 2024 release.

The imaging side of this project has so far predicted a *proxy*: which ventricle
gets compressed. That proxy was chosen because it is measurable, not because
anybody cares about it directly. What people care about is whether the patient
walks out of the hospital.

The release carries that, and it had not been read. Each subject has a
`ses-02_outcome.xlsx` holding the modified Rankin Scale at 24 hours, at
discharge, and at **three months** -- the primary endpoint of essentially every
randomised stroke trial -- alongside NIHSS severity scores and the TICI
reperfusion grade. `ses-01_demographic_baseline.xlsx` carries the admission
picture.

Reading it turns the question from "can mechanics predict a proxy" into "does
measured mass effect carry information about how the patient actually does",
which is a different and much better question.

The workbooks are read without pandas or openpyxl, neither of which is installed
in the environments here, and both of which would be a heavy dependency for what
is a small pile of single-row sheets. The parser below handles the exact subset
of the format these files use: inline strings and numbers, no shared-string
table, one header row and one data row.

Extraction only. No model is fitted and no prediction is made here.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import json
from pathlib import Path
import re
import zipfile

STATUS = "clinical outcome extraction; no model, no prediction"

# Rankin 0-2 is the conventional dividing line: independent in daily activities
# versus dependent or dead. Every stroke trial reports it.
GOOD_OUTCOME_MAX_RANKIN = 2

# Rankin 6 is death.
RANKIN_DEATH = 6

# Attributes appear in no fixed order -- these files write s="1" before
# t="inlineStr" -- so capture the whole attribute blob and search it, rather
# than assuming the type follows the reference.
_CELL = re.compile(r"<c\s+([^>]*)>(.*?)</c>", re.S)
_REF = re.compile(r'r="([A-Z]+)\d+"')
_TYPE = re.compile(r't="([^"]+)"')
_INLINE = re.compile(r"<t[^>]*>(.*?)</t>", re.S)
_VALUE = re.compile(r"<v>(.*?)</v>", re.S)


def _read_single_row_sheet(path: Path) -> dict[str, str]:
    """Header row plus one data row, keyed by header text.

    Returns an empty mapping rather than raising when the sheet is missing or
    malformed: a subject with no outcome recorded is a normal occurrence in a
    clinical release, not an error in the pipeline.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("xl/worksheets/sheet1.xml").decode("utf8", errors="replace")
    except (OSError, KeyError, zipfile.BadZipFile):
        return {}

    rows = re.findall(r"<row[^>]*>(.*?)</row>", xml, re.S)
    if len(rows) < 2:
        return {}

    def cells(row: str) -> dict[str, str]:
        found: dict[str, str] = {}
        for attributes, body in _CELL.findall(row):
            reference = _REF.search(attributes)
            if not reference:
                continue
            kind = _TYPE.search(attributes)
            if kind and kind.group(1) == "inlineStr":
                match = _INLINE.search(body)
            else:
                match = _VALUE.search(body)
            found[reference.group(1)] = match.group(1).strip() if match else ""
        return found

    header, data = cells(rows[0]), cells(rows[1])
    return {name: data.get(column, "") for column, name in header.items() if name}


def _as_number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def extract_subject(root: Path, subject: str) -> dict[str, object]:
    record: dict[str, object] = {"subject": subject}
    phenotype = root / "phenotype" / subject
    outcome = _read_single_row_sheet(phenotype / "ses-02" / f"{subject}_ses-02_outcome.xlsx")
    baseline = _read_single_row_sheet(
        phenotype / "ses-01" / f"{subject}_ses-01_demographic_baseline.xlsx"
    )
    if not outcome and not baseline:
        record.update(found=False)
        return record

    record.update(found=True)
    for name, value in list(outcome.items()) + list(baseline.items()):
        record[name] = value

    rankin = _as_number(outcome.get("mRS 3 months", ""))
    if rankin is not None:
        record["rankin_3_months"] = rankin
        record["good_outcome"] = rankin <= GOOD_OUTCOME_MAX_RANKIN
        record["died"] = rankin >= RANKIN_DEATH
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/isles24-outcomes"))
    args = parser.parse_args()

    subjects = sorted(
        path.name for path in (args.root / "phenotype").iterdir() if path.is_dir()
    )
    records = [extract_subject(args.root, subject) for subject in subjects]

    args.out.mkdir(parents=True, exist_ok=True)
    field_names = sorted({key for record in records for key in record})
    with (args.out / "outcomes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(records)

    scored = [r for r in records if "rankin_3_months" in r]
    distribution: dict[str, int] = {}
    for record in scored:
        key = str(int(record["rankin_3_months"]))
        distribution[key] = distribution.get(key, 0) + 1

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": STATUS,
        "subjects": len(records),
        "with_any_phenotype": sum(1 for r in records if r.get("found")),
        "with_rankin_3_months": len(scored),
        "good_outcome_rankin_0_2": sum(1 for r in scored if r["good_outcome"]),
        "poor_outcome_rankin_3_5": sum(
            1 for r in scored if not r["good_outcome"] and not r["died"]
        ),
        "died_rankin_6": sum(1 for r in scored if r["died"]),
        "rankin_distribution": dict(sorted(distribution.items())),
        "fields_present": sorted({k for r in records for k in r} - {"subject", "found"}),
        "outputs": ["outcomes.csv", "summary.json"],
    }

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
