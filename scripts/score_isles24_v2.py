"""Score protocol v2. Refuses to run until the preregistration is signed.

A preregistration is only binding if something enforces it, and the thing most
likely to breach it is the person who wants the answer. So the gate is code
rather than intention: this script reads section 9 of
`docs/isles24-preregistration-v2.md` and exits without computing anything if the
adoption block is still blank.

Two sets are scored, and the distinction between them is the whole point of the
protocol:

**Confirmatory** -- subjects that protocol v1 could not measure and v2 recovers.
Their endpoint has never entered any statistic. Membership follows from the two
mechanical criteria in v2 section 2, neither of which can see the outcome, so
the set is not chosen; it falls out. It is also *not* a random sample -- it is
selected on having had an imaging defect -- and every report of it must say so.

**Exploratory** -- every subject usable under v2. Its outcomes are substantially
known in advance and it may never be described as confirmatory. It answers only
whether the improved measurement moves the v1 numbers, and in which direction.

Scored once. Step 6 of v2 section 10 forbids any change after that.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import re
import sys

from poroedema.exact_binomial import binomial_tail_probability, clopper_pearson_interval

# The blank adoption block in the preregistration. While these survive
# unmodified, the protocol is not in force.
UNSIGNED_MARKERS = ("Adopted by: ______", "Signature: ______")

# Below this the recovered set is declared uninformative rather than reported as
# a confirmation. Fixed in v2 section 3 before the count was known.
MINIMUM_CONFIRMATORY_SUBJECTS = 10

STATUS = "protocol v2 scoring; confirmatory on the recovered set, exploratory on the full cohort"


def _direction_accuracy(records: list[dict[str, str]]) -> dict[str, object]:
    """Fraction whose compression is on the mechanically expected side."""
    trials = successes = 0
    for record in records:
        try:
            laterality = float(record["lesion_laterality_mm"])
            change = float(record["change_asymmetry_percent"])
        except (KeyError, TypeError, ValueError):
            continue
        if laterality == 0.0 or change == 0.0:
            continue
        if not (laterality == laterality and change == change):  # reject not-a-number
            continue
        trials += 1
        successes += int((laterality < 0.0) == (change > 0.0))
    if trials == 0:
        return {"n": 0}
    lower, upper = clopper_pearson_interval(successes, trials)
    return {
        "n": trials,
        "correct": successes,
        "accuracy": successes / trials,
        "confidence_interval_95": [lower, upper],
        "p_value": binomial_tail_probability(successes, trials),
    }


def _subgroups(records: list[dict[str, str]]) -> dict[str, object]:
    """Every prespecified subgroup, reported whatever it shows."""
    result: dict[str, object] = {"all": _direction_accuracy(records)}
    for threshold in (10.0, 30.0, 50.0):
        subset = [r for r in records if float(r["lesion_volume_ml"]) > threshold]
        result[f"lesion_above_{threshold:.0f}_ml"] = _direction_accuracy(subset)
    return result


SEALED_V2 = Path("outputs/_sealed/paired-v2-per-subject.SEALED.csv")


def _usable(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        if path.name == "paired_mass_effect.csv" and SEALED_V2.is_file():
            raise SystemExit(
                f"{path} is sealed.\n\n"
                "It holds the per-subject endpoint for all 26 confirmatory subjects, so\n"
                "leaving it in place made the signature gate decorative -- the result was\n"
                "one line of pandas away. It now lives at\n"
                f"  {SEALED_V2}\n\n"
                "Unseal it deliberately at scoring time:\n"
                f"  --v2 {SEALED_V2}\n"
                "Doing that is a decision, which is the point."
            )
        raise SystemExit(f"required input not found: {path}")
    with path.open() as handle:
        return {row["subject"]: row for row in csv.DictReader(handle) if row.get("usable") == "True"}


def _passes_contrast_screen(path: Path) -> set[str] | None:
    """Subjects whose diffusion map retains a usable fluid population.

    Applied to the v2 sets only. v1 was scored under v1's rules and is not
    retrospectively re-filtered -- doing so would rewrite a result that has
    already been reported.

    This costs subjects. Four subjects flagged by the screen nonetheless
    produced a plausible measurement downstream, and the screen excludes them
    anyway, because a criterion fixed in advance and then dropped when it turns
    out to be expensive was never a criterion.
    """
    if not path.is_file():
        return None
    with path.open() as handle:
        return {
            row["subject"]
            for row in csv.DictReader(handle)
            if row.get("screened") == "True" and row.get("has_fluid_population") == "True"
        }


# A blank filled with underscores is not a signature. An audit found the gate
# accepting "Adopted by: A Student  Date: ____________" because the date regex
# happily matched a rule of underscores.
_BLANK = re.compile(r"^[_\s]*$")

# The adoption block has to be the real document's, not any file with one
# matching line -- the audit defeated the gate with a two-line shopping list.
_REQUIRED_ANCHORS = (
    "Preregistration v2",
    "## 9. Adoption record",
    "## 10. Scoring procedure",
)


def _signature_state(preregistration: Path) -> tuple[bool, str]:
    """Whether the protocol is in force. Fails closed on anything ambiguous."""
    if not preregistration.is_file():
        return False, f"preregistration not found at {preregistration}"
    text = preregistration.read_text()

    missing = [anchor for anchor in _REQUIRED_ANCHORS if anchor not in text]
    if missing:
        return False, f"this does not look like the v2 preregistration (no {missing[0]!r})"

    for marker in UNSIGNED_MARKERS:
        if marker in text:
            return False, "the adoption block in section 9 is still blank"

    # Tolerate a signature written across lines or with a single space, which
    # the previous pattern rejected.
    match = re.search(r"Adopted by:[ \t]*(.*?)[ \t]*(?:\n|\s{2,})Date:[ \t]*(.*)", text)
    if not match:
        return False, "the adoption block is present but could not be parsed"

    name, date = match.group(1).strip(), match.group(2).strip().splitlines()[0].strip()
    if _BLANK.match(name) or not name:
        return False, "the adoption block has no name"
    if _BLANK.match(date) or not date:
        return False, (
            "the adoption block is signed but UNDATED. Section 9 requires a date "
            "before scoring; an undated signature cannot establish that it "
            "preceded the result, which is the only thing it is for"
        )
    return True, f"adopted by {name} on {date}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=Path("outputs/isles24-paired-mass-effect/paired_mass_effect.csv"))
    parser.add_argument("--v2", type=Path, default=Path("outputs/isles24-paired-v2/paired_mass_effect.csv"))
    parser.add_argument(
        "--preregistration", type=Path, default=Path("docs/isles24-preregistration-v2.md")
    )
    parser.add_argument(
        "--contrast-screen",
        type=Path,
        default=Path("outputs/isles24-adc-contrast/adc_contrast.csv"),
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/isles24-v2-result"))
    parser.add_argument(
        "--freeze-only",
        action="store_true",
        help="record the confirmatory set and its hash without scoring; safe before adoption",
    )
    args = parser.parse_args()

    usable_v1 = _usable(args.v1)
    usable_v2 = _usable(args.v2)

    screened_out = 0
    passing = _passes_contrast_screen(args.contrast_screen)
    if passing is None:
        raise SystemExit(
            f"the protocol v2 contrast screen is required but {args.contrast_screen} is missing; "
            "run scripts.screen_isles24_adc_contrast first"
        )
    screened_out = len(set(usable_v2) - passing)
    usable_v2 = {s: r for s, r in usable_v2.items() if s in passing}

    confirmatory = sorted(set(usable_v2) - set(usable_v1))
    membership_hash = hashlib.sha256("\n".join(confirmatory).encode()).hexdigest()

    frozen = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol_version": "2.0",
        "usable_v1": len(usable_v1),
        "usable_v2": len(usable_v2),
        "removed_by_contrast_screen": screened_out,
        "confirmatory_set_size": len(confirmatory),
        "lost_from_v1": len(set(usable_v1) - set(usable_v2)),
        "confirmatory_membership_sha256": membership_hash,
        "minimum_confirmatory_subjects": MINIMUM_CONFIRMATORY_SUBJECTS,
        "informative": len(confirmatory) >= MINIMUM_CONFIRMATORY_SUBJECTS,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "confirmatory_set.json").write_text(json.dumps(frozen, indent=2) + "\n")

    signed, detail = _signature_state(args.preregistration)
    if args.freeze_only or not signed:
        print(json.dumps(frozen, indent=2))
        if args.freeze_only:
            print("\nFrozen only. Not scored.")
            return
        print(
            f"\nNOT SCORED: {detail}.\n"
            f"Sign section 9 of {args.preregistration} and run this again.\n"
            "The confirmatory set above is frozen; signing after seeing it changes nothing,\n"
            "because its membership follows from criteria that cannot see the outcome."
        )
        sys.exit(1)

    if not frozen["informative"]:
        print(json.dumps(frozen, indent=2))
        print(
            f"\nUNINFORMATIVE: {len(confirmatory)} recovered subjects is below the "
            f"prespecified floor of {MINIMUM_CONFIRMATORY_SUBJECTS}."
        )
        return

    summary = {
        **frozen,
        "status": STATUS,
        "adoption": detail,
        "confirmatory": {
            "set": "subjects protocol v1 could not measure and v2 recovers",
            "selection_caveat": (
                "not a random sample: membership requires having had an imaging defect. "
                "The lesion-size attrition audit must be read alongside this."
            ),
            **_subgroups([usable_v2[subject] for subject in confirmatory]),
        },
        "exploratory_replication": {
            "set": "every subject usable under protocol v2",
            "caveat": (
                "outcomes substantially known in advance; may not be described as "
                "confirmatory under any circumstance"
            ),
            **_subgroups(list(usable_v2.values())),
        },
        "outputs": ["confirmatory_set.json", "summary.json"],
    }

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
