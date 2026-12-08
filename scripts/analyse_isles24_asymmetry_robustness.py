"""Summarise the shared-input robustness measurements.

Reads `robustness_long.csv` from `measure_isles24_asymmetry_robustness` and
reports, under each protocol:

  * persistence (admission versus follow-up correlation) for each variant, at
    each no-mass-effect threshold, on the subjects usable under that variant;
  * agreement between the two independently estimated midsagittal planes;
  * sensitivity of the asymmetry to plane translation and rotation;
  * persistence when the plane is jittered independently at each timepoint.

A shared plane error that differs between subjects adds the same quantity to
both timepoints. Its contribution to their covariance is bounded by
(sensitivity x plane-error SD)^2, which is reported next to the observed
covariance so the reader can see how much of the correlation it could explain.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

THRESHOLDS_ML = (3.0, 5.0, 10.0)
VARIANTS = ("shared", "indep_plane", "indep_mask", "indep_both")
# Primary: plane error of the size the two independent estimates disagree by.
# Stress: roughly twice that.
JITTER = {
    "empirical": ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0)),
    "stress": ((-2.0, -1.0, 0.0, 1.0, 2.0), (-4.0, -2.0, 0.0, 2.0, 4.0)),
}
JITTER_DRAWS = 2000
SEED = 20261207


def _ci(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, draws: int = 10_000) -> list[float]:
    values = []
    for _ in range(draws):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            values.append(np.corrcoef(x[i], y[i])[0, 1])
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--screen", type=Path, default=Path("outputs/isles24-cohort-screen/cohort_screen.csv"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with args.screen.open() as handle:
        volume = {r["subject"]: float(r["lesion_volume_ml"]) for r in csv.DictReader(handle) if r["lesion_volume_ml"]}

    point: dict[tuple, dict[str, tuple[float, str]]] = defaultdict(dict)
    grid: dict[tuple, dict[tuple, float]] = defaultdict(dict)
    plane_offset: dict[str, float] = {}
    with args.table.open() as handle:
        for r in csv.DictReader(handle):
            if r["variant"] == "plane_agreement":
                plane_offset[r["subject"]] = float(r["shift_mm"])
                continue
            value = float(r["asymmetry_percent"])
            if r["variant"] == "perturbed":
                key = (float(r["shift_mm"]), float(r["yaw_deg"]), float(r["roll_deg"]))
                grid[(r["subject"], r["protocol"], r["timepoint"])][key] = value
            else:
                point[(r["subject"], r["protocol"], r["variant"])][r["timepoint"]] = (value, r["flag"])

    subjects = sorted({k[0] for k in point})
    summary: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "subjects": len(subjects),
        "status": "exploratory robustness analysis; no direction accuracy",
    }

    offsets = np.asarray([plane_offset[s] for s in subjects if s in plane_offset])
    summary["plane_agreement_mm"] = {
        "n": int(len(offsets)),
        "median_abs": float(np.median(np.abs(offsets))),
        "sd": float(np.std(offsets, ddof=1)),
        "fraction_within_1mm": float(np.mean(np.abs(offsets) <= 1.0)),
        "fraction_within_2mm": float(np.mean(np.abs(offsets) <= 2.0)),
        "max_abs": float(np.max(np.abs(offsets))),
        "implied_single_plane_error_sd": float(np.std(offsets, ddof=1) / np.sqrt(2.0)),
    }

    for protocol in ("v1", "v2"):
        block: dict[str, object] = {}
        for variant in VARIANTS:
            rows = []
            for s in subjects:
                tp = point.get((s, protocol, variant), {})
                if "adm" in tp and "fup" in tp and not tp["adm"][1] and not tp["fup"][1]:
                    rows.append((s, tp["adm"][0], tp["fup"][0]))
            per_threshold = {"usable": len(rows)}
            for threshold in THRESHOLDS_ML:
                sel = [(a, f) for s, a, f in rows if volume[s] <= threshold]
                if len(sel) < 8:
                    continue
                a, f = np.asarray(sel).T
                r = float(np.corrcoef(a, f)[0, 1])
                per_threshold[f"at_or_below_{threshold:g}_ml"] = {
                    "n": len(sel), "pearson_r": r, "r_squared": r * r,
                    "ci_95": _ci(a, f, np.random.default_rng(SEED)),
                }
            block[variant] = per_threshold

        slopes = {"shift_per_mm": [], "yaw_per_deg": [], "roll_per_deg": []}
        for s in subjects:
            for tp in ("adm", "fup"):
                g = grid.get((s, protocol, tp))
                base = point.get((s, protocol, "shared"), {}).get(tp)
                if not g or base is None:
                    continue
                g = {**g, (0.0, 0.0, 0.0): base[0]}
                for name, axis, values in (
                    ("shift_per_mm", 0, (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)),
                    ("yaw_per_deg", 1, (-4.0, -2.0, 0.0, 2.0, 4.0)),
                    ("roll_per_deg", 2, (-4.0, -2.0, 0.0, 2.0, 4.0)),
                ):
                    keys = [tuple(v if i == axis else 0.0 for i in range(3)) for v in values]
                    ys = np.asarray([g[k] for k in keys])
                    if np.all(np.isfinite(ys)):
                        slopes[name].append(abs(np.polyfit(values, ys, 1)[0]))
        block["sensitivity_abs_median"] = {k: float(np.median(v)) for k, v in slopes.items() if v}

        small = [s for s in subjects if volume[s] <= 10.0]
        shared_small = [(s,) + tuple(point[(s, protocol, "shared")][tp][0] for tp in ("adm", "fup"))
                        for s in small if not point[(s, protocol, "shared")]["adm"][1]
                        and not point[(s, protocol, "shared")]["fup"][1]]
        if shared_small and block["sensitivity_abs_median"]:
            a, f = np.asarray([x[1:] for x in shared_small]).T
            plane_sd = summary["plane_agreement_mm"]["implied_single_plane_error_sd"]
            s_mm = block["sensitivity_abs_median"]["shift_per_mm"]
            block["shared_plane_error_bound"] = {
                "observed_covariance_le10ml": float(np.cov(a, f)[0, 1]),
                "max_covariance_from_shared_plane_error": float((s_mm * plane_sd) ** 2),
                "fraction_of_covariance": float((s_mm * plane_sd) ** 2 / np.cov(a, f)[0, 1]),
            }

        for label, (shifts, angles) in JITTER.items():
            rng = np.random.default_rng(SEED)
            choices = [(d, y, r) for d in shifts for y in angles for r in angles]
            rs = []
            for _ in range(JITTER_DRAWS):
                pairs = []
                for s in small:
                    values = []
                    for tp in ("adm", "fup"):
                        key = choices[rng.integers(len(choices))]
                        if key == (0.0, 0.0, 0.0):
                            values.append(point[(s, protocol, "shared")][tp][0])
                        else:
                            values.append(grid[(s, protocol, tp)][key])
                    pairs.append(values)
                a, f = np.asarray(pairs).T
                ok = np.isfinite(a) & np.isfinite(f)
                rs.append(np.corrcoef(a[ok], f[ok])[0, 1])
            block[f"independent_jitter_le10ml_{label}"] = {
                "n_subjects": len(small),
                "shift_mm": list(shifts),
                "angle_deg": list(angles),
                "median_r": float(np.median(rs)),
                "r_2_5_percentile": float(np.percentile(rs, 2.5)),
                "r_min": float(np.min(rs)),
            }
        summary[f"under_{protocol}"] = block

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
