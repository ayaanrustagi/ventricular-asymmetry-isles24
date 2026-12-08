"""Persistence and agreement using SynthSeg lateral-ventricle volumes.

Asymmetry per scan is 100 x (L - R) / (L + R) over the lateral plus inferior
lateral ventricle labels, the patient's anatomical left and right as SynthSeg
assigns them. The threshold pipeline's endpoint is computed in image-index
space; every scan in this release has its first axis running toward the
patient's left, so the two are on the same sign convention, and their
correlation is a check of that.

Gross-failure guard, fixed before any SynthSeg output was examined: a scan whose
total lateral-ventricle volume falls outside 2 to 200 mL is treated as a failed
segmentation. Results are reported with and without the guard.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import stats

from poroedema.agreement import asymmetry_percent, bland_altman, icc_2_1
from poroedema.paired_statistics import linear_residuals, pitman_morgan

GUARD_ML = (2.0, 200.0)
THRESHOLDS_ML = (3.0, 5.0, 10.0, float("inf"))
LEFT = ("left lateral ventricle", "left inferior lateral ventricle")
RIGHT = ("right lateral ventricle", "right inferior lateral ventricle")
SEED = 20261207


def read_volumes(path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            name = Path(row["subject"]).name
            for suffix in (".nii.gz", ".nii", "_synthseg"):
                name = name.removesuffix(suffix)
            # SynthSeg writes volumes in cubic millimetres.
            out[name] = (sum(float(row[k]) for k in LEFT) / 1000.0, sum(float(row[k]) for k in RIGHT) / 1000.0)
    return out


def ci(x: np.ndarray, y: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(10_000):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            draws.append(np.corrcoef(x[i], y[i])[0, 1])
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def pipeline(path: Path) -> dict[str, dict[str, float]]:
    with path.open() as handle:
        return {
            r["subject"]: {
                "adm": float(r["baseline_asymmetry_percent"]),
                "fup": float(r["followup_asymmetry_percent"]),
                "laterality": float(r["lesion_laterality_mm"]),
            }
            for r in csv.DictReader(handle)
            if r.get("usable") == "True"
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=Path, required=True)
    parser.add_argument("--ct-volumes", type=Path, required=True)
    parser.add_argument("--adc-volumes", type=Path, required=True)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--screen", type=Path, default=Path("outputs/isles24-cohort-screen/cohort_screen.csv"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    subjects = [s.strip() for s in args.subjects.read_text().splitlines() if s.strip()]
    ct, adc = read_volumes(args.ct_volumes), read_volumes(args.adc_volumes)
    with args.screen.open() as handle:
        volume = {r["subject"]: float(r["lesion_volume_ml"]) for r in csv.DictReader(handle) if r["lesion_volume_ml"]}
    reference = {"v1": pipeline(args.v1), "v2": pipeline(args.v2)}

    rows = []
    for s in subjects:
        if s not in ct or s not in adc:
            continue
        (cl, cr), (al, ar) = ct[s], adc[s]
        rows.append({
            "subject": s, "lesion_ml": volume[s],
            "adm": asymmetry_percent(cl, cr), "fup": asymmetry_percent(al, ar),
            "adm_total_ml": cl + cr, "fup_total_ml": al + ar,
            "passes_guard": GUARD_ML[0] <= cl + cr <= GUARD_ML[1] and GUARD_ML[0] <= al + ar <= GUARD_ML[1],
        })

    summary: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model": "SynthSeg 1.0 (--v1); admission with --ct",
        "segmented": len(rows),
        "failing_guard": [r["subject"] for r in rows if not r["passes_guard"]],
        "lateral_ventricle_ml": {
            tp: {"median": float(np.median([r[f"{tp}_total_ml"] for r in rows])),
                 "range": [float(min(r[f"{tp}_total_ml"] for r in rows)),
                           float(max(r[f"{tp}_total_ml"] for r in rows))]}
            for tp in ("adm", "fup")
        },
    }

    for label, keep in (("guarded", lambda r: r["passes_guard"]), ("all", lambda r: True)):
        use = [r for r in rows if keep(r)]
        block: dict[str, object] = {"n": len(use)}
        for threshold in THRESHOLDS_ML:
            sel = [r for r in use if r["lesion_ml"] <= threshold]
            if len(sel) < 8:
                continue
            a = np.asarray([r["adm"] for r in sel])
            f = np.asarray([r["fup"] for r in sel])
            r_value, p_value = stats.pearsonr(a, f)
            key = "all_subjects" if np.isinf(threshold) else f"at_or_below_{threshold:g}_ml"
            block[key] = {"n": len(sel), "pearson_r": float(r_value), "p_value": float(p_value),
                          "ci_95": ci(a, f), "spearman_r": float(stats.spearmanr(a, f)[0])}

        lateral = np.asarray([reference["v2"][r["subject"]]["laterality"] for r in use])
        signed = -np.sign(lateral) * np.asarray([r["lesion_ml"] for r in use])
        single = linear_residuals(np.asarray([r["fup"] for r in use]), signed)
        change = linear_residuals(np.asarray([r["fup"] - r["adm"] for r in use]), signed)
        block["variance_ratio_pairing"] = {
            "ratio": float(np.sum(single**2) / np.sum(change**2)),
            "pitman_morgan": pitman_morgan(single, change),
        }

        agreement = {}
        for protocol, table in reference.items():
            for tp in ("adm", "fup"):
                pairs = [(r[tp], table[r["subject"]][tp]) for r in use if r["subject"] in table]
                x, y = np.asarray(pairs).T
                agreement[f"{protocol}_{tp}"] = {
                    "n": len(pairs), "pearson_r": float(np.corrcoef(x, y)[0, 1]),
                    "icc_2_1": icc_2_1(np.column_stack([x, y])),
                    "bland_altman_synthseg_minus_pipeline": bland_altman(x, y),
                }
        block["agreement_with_pipeline"] = agreement
        summary[label] = block

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "synthseg_asymmetry.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
