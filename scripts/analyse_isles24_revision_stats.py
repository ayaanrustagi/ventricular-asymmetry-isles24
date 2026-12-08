"""Statistics requested in peer review of the ventricular-asymmetry manuscript.

Reads only the per-subject measurement tables already on disk, restricted to an
explicit subject list, so the same script runs on the 64-subject exploratory
cohort now and on the full protocol cohort once the preregistered v2 test has
been scored. Nothing here reads imaging.

Sections, each answering a reviewer point:

  threshold_sweep        R1, R3.3: persistence at every infarct-volume cut-off,
                         including cut-offs where mass effect is present
  strata_decomposition   R3.3: in each infarct-volume stratum, how much of the
                         follow-up asymmetry variance is pre-existing asymmetry
                         and how much is lesion-driven mass effect (LMG shares)
  variance_algebra       R2: why pairing reduces variance, stated as algebra
  power                  R2, R3.5: the design behind the cohort-size table, as a
                         one-sample (single-arm) test and as a two-arm comparison,
                         normal approximation and exact noncentral t
  selection              R3.4: included versus excluded subjects on admission
                         covariates only
  construct_validity     R1: the paired endpoint against the single-scan readouts
                         it would replace, judged by association with the infarct
  learned_prediction     R3.7: does a per-subject baseline improve a learned
                         predictor of the follow-up asymmetry readout

Exploratory throughout. No direction accuracy is computed.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20260802
RESAMPLES = 10_000
THRESHOLDS_ML = (2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 50.0, float("inf"))
STRATA_ML = ((0.0, 10.0), (10.0, 40.0), (40.0, float("inf")))
EFFECTS = (2.0, 3.0, 5.0)
CV_REPEATS = 50


def load(path: Path, subjects: list[str]) -> dict[str, np.ndarray]:
    with path.open() as handle:
        table = {row["subject"]: row for row in csv.DictReader(handle) if row.get("usable") == "True"}
    rows = [table[s] for s in subjects]
    column = lambda name: np.asarray([float(r[name]) for r in rows])  # noqa: E731
    volume, laterality = column("lesion_volume_ml"), column("lesion_laterality_mm")
    return {
        "admission": column("baseline_asymmetry_percent"),
        "follow_up": column("followup_asymmetry_percent"),
        "change": column("change_asymmetry_percent"),
        "volume": volume,
        "laterality": laterality,
        "signed_volume": -np.sign(laterality) * volume,
        "admission_fluid_ml": column("baseline_fluid_ml"),
    }


def bootstrap_r(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> list[float]:
    draws = []
    for _ in range(RESAMPLES):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            draws.append(np.corrcoef(x[i], y[i])[0, 1])
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def threshold_sweep(d: dict[str, np.ndarray]) -> list[dict[str, object]]:
    out = []
    for threshold in THRESHOLDS_ML:
        m = d["volume"] <= threshold
        if m.sum() < 8:
            continue
        r, p = stats.pearsonr(d["admission"][m], d["follow_up"][m])
        out.append({
            "threshold_ml": None if np.isinf(threshold) else threshold,
            "n": int(m.sum()),
            "pearson_r": float(r),
            "p_value": float(p),
            "ci_95": bootstrap_r(d["admission"][m], d["follow_up"][m], np.random.default_rng(SEED)),
            "spearman_r": float(stats.spearmanr(d["admission"][m], d["follow_up"][m])[0]),
            "r_squared": float(r * r),
        })
    return out


def _r2(y: np.ndarray, *xs: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(y)), *xs])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    return float(1.0 - residual.var() / y.var())


def lmg(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Lindeman-Merenda-Gold shares for two predictors: average sequential R^2 gain."""
    full, only_a, only_b = _r2(y, a, b), _r2(y, a), _r2(y, b)
    return {
        "r2_full": full,
        "r2_admission_only": only_a,
        "r2_signed_volume_only": only_b,
        "share_admission": 0.5 * (only_a + (full - only_b)),
        "share_signed_volume": 0.5 * (only_b + (full - only_a)),
    }


def strata_decomposition(d: dict[str, np.ndarray]) -> list[dict[str, object]]:
    out = []
    bands = list(STRATA_ML) + [(0.0, float("inf"))]
    for low, high in bands:
        m = (d["volume"] > low) & (d["volume"] <= high) if low > 0 else d["volume"] <= high
        n = int(m.sum())
        if n < 8:
            continue
        y, a, b = d["follow_up"][m], d["admission"][m], d["signed_volume"][m]
        point = lmg(y, a, b)
        rng = np.random.default_rng(SEED)
        draws = {k: [] for k in point}
        for _ in range(2000):
            i = rng.integers(0, n, n)
            if np.std(a[i]) == 0 or np.std(b[i]) == 0:
                continue
            for k, v in lmg(y[i], a[i], b[i]).items():
                draws[k].append(v)
        out.append({
            "stratum_ml": [low, None if np.isinf(high) else high],
            "n": n,
            **point,
            "ci_95": {k: [float(v) for v in np.percentile(draws[k], [2.5, 97.5])] for k in point},
        })
    return out


def variance_algebra(d: dict[str, np.ndarray]) -> dict[str, float]:
    """Var(F - A) = Var F + Var A - 2 rho sd_F sd_A, on lesion-residualised endpoints."""
    def resid(y: np.ndarray) -> np.ndarray:
        design = np.column_stack([np.ones(len(y)), d["signed_volume"]])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        return y - design @ beta

    f, a = resid(d["follow_up"]), resid(d["admission"])
    sd_f, sd_a = float(np.std(f, ddof=2)), float(np.std(a, ddof=2))
    rho = float(np.corrcoef(f, a)[0, 1])
    predicted = sd_f**2 / (sd_f**2 + sd_a**2 - 2 * rho * sd_f * sd_a)
    observed = float(np.sum(f**2) / np.sum(resid(d["change"]) ** 2))
    return {
        "sd_follow_up_residual": sd_f,
        "sd_admission_residual": sd_a,
        "rho_admission_follow_up_residual": rho,
        "variance_ratio_from_algebra": float(predicted),
        "variance_ratio_observed": observed,
        "break_even_rho": sd_a / (2 * sd_f),
    }


def _n_normal(sd: float, delta: float, arms: int) -> int:
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    return int(np.ceil(arms * (z * sd / delta) ** 2))


def _n_exact(sd: float, delta: float, arms: int) -> int:
    for n in range(3, 100_000):
        df = n - 1 if arms == 1 else 2 * n - 2
        nc = delta / sd * np.sqrt(n if arms == 1 else n / 2)
        crit = stats.t.ppf(0.975, df)
        power = 1 - stats.nct.cdf(crit, df, nc) + stats.nct.cdf(-crit, df, nc)
        if power >= 0.80:
            return n
    return -1


def power(sd_single: float, sd_paired: float) -> list[dict[str, object]]:
    out = []
    for delta in EFFECTS:
        row = {"effect_percent": delta}
        for label, sd in (("single", sd_single), ("paired", sd_paired)):
            row[f"{label}_one_arm_normal"] = _n_normal(sd, delta, 1)
            row[f"{label}_one_arm_exact_t"] = _n_exact(sd, delta, 1)
            row[f"{label}_per_arm_two_arm_normal"] = _n_normal(sd, delta, 2)
            row[f"{label}_per_arm_two_arm_exact_t"] = _n_exact(sd, delta, 2)
        out.append(row)
    return out


def selection(screen: Path, outcomes: Path, included: set[str], coverage: float = 0.9) -> dict[str, object]:
    eligible = {}
    with screen.open() as handle:
        for row in csv.DictReader(handle):
            if row.get("analysable") == "True" and row.get("lesion_covered_fraction") and float(
                row["lesion_covered_fraction"]
            ) >= coverage:
                eligible[row["subject"]] = float(row["lesion_volume_ml"])
    with outcomes.open() as handle:
        clinical = {row["subject"]: row for row in csv.DictReader(handle)}

    def numbers(group: list[str], name: str) -> np.ndarray:
        values = []
        for s in group:
            raw = clinical.get(s, {}).get(name, "")
            try:
                value = float(raw)
                if np.isfinite(value):
                    values.append(value)
            except ValueError:
                continue
        return np.asarray(values)

    inside = sorted(s for s in eligible if s in included)
    outside = sorted(s for s in eligible if s not in included)
    report: dict[str, object] = {"eligible": len(eligible), "included": len(inside), "excluded": len(outside)}
    columns = {
        "lesion_volume_ml": (np.asarray([eligible[s] for s in inside]), np.asarray([eligible[s] for s in outside])),
        "age": (numbers(inside, "Age"), numbers(outside, "Age")),
        "nihss_24h": (numbers(inside, "NIHSS 24h"), numbers(outside, "NIHSS 24h")),
        "mrs_3_months": (numbers(inside, "mRS 3 months"), numbers(outside, "mRS 3 months")),
    }
    for name, (a, b) in columns.items():
        report[name] = {
            "included_median": float(np.median(a)), "included_iqr": [float(v) for v in np.percentile(a, [25, 75])],
            "excluded_median": float(np.median(b)), "excluded_iqr": [float(v) for v in np.percentile(b, [25, 75])],
            "n": [len(a), len(b)],
            "mann_whitney_p": float(stats.mannwhitneyu(a, b).pvalue),
        }
    female = lambda group: sum(clinical.get(s, {}).get("Sex") == "F" for s in group)  # noqa: E731
    known = lambda group: sum(clinical.get(s, {}).get("Sex") in ("F", "M") for s in group)  # noqa: E731
    table = [[female(inside), known(inside) - female(inside)], [female(outside), known(outside) - female(outside)]]
    report["female"] = {"table_included_then_excluded": table, "fisher_p": float(stats.fisher_exact(table)[1])}
    return report


def construct_validity(d: dict[str, np.ndarray]) -> dict[str, object]:
    """Association of each readout with the infarct that should drive mass effect.

    Single-scan signed asymmetry (the conventional left-right readout), the
    larger-to-smaller ratio of Toth et al. (unsigned), and the paired change.
    """
    larger = np.maximum(50 + d["follow_up"] / 2, 50 - d["follow_up"] / 2)
    ratio = larger / (100 - larger)
    sign_toward = -np.sign(d["laterality"])
    out = {}
    for name, value, against in (
        ("single_scan_signed_asymmetry", d["follow_up"], d["signed_volume"]),
        ("paired_change", d["change"], d["signed_volume"]),
        ("toth_ratio_unsigned", ratio, d["volume"]),
        ("single_scan_asymmetry_toward_lesion", d["follow_up"] * sign_toward, d["volume"]),
        ("paired_change_toward_lesion", d["change"] * sign_toward, d["volume"]),
    ):
        rho, p = stats.spearmanr(value, against)
        out[name] = {"spearman_rho": float(rho), "p_value": float(p),
                     "ci_95": bootstrap_spearman(value, against)}
    return out


def bootstrap_spearman(x: np.ndarray, y: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        draws.append(stats.spearmanr(x[i], y[i])[0])
    return [float(v) for v in np.nanpercentile(draws, [2.5, 97.5])]


def learned_prediction(d: dict[str, np.ndarray]) -> dict[str, object]:
    """Repeated cross-validated R^2 for predicting follow-up asymmetry.

    Features: signed lesion volume, lesion volume and lesion laterality. The
    question is whether adding the admission asymmetry -- the per-subject
    baseline -- changes what a learned model can achieve, used either as an
    input feature or by predicting the change and adding the baseline back.
    """
    base = np.column_stack([d["signed_volume"], d["volume"], d["laterality"]])
    with_baseline = np.column_stack([base, d["admission"]])
    y = d["follow_up"]
    models = {
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "gradient_boosting": lambda: GradientBoostingRegressor(
            n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0
        ),
    }
    results = {}
    for name, factory in models.items():
        scores = {"no_baseline": [], "baseline_as_feature": [], "baseline_as_offset": []}
        for repeat in range(CV_REPEATS):
            predictions = {k: np.zeros_like(y) for k in scores}
            for train, test in KFold(5, shuffle=True, random_state=repeat).split(y):
                predictions["no_baseline"][test] = factory().fit(base[train], y[train]).predict(base[test])
                predictions["baseline_as_feature"][test] = (
                    factory().fit(with_baseline[train], y[train]).predict(with_baseline[test])
                )
                change_model = factory().fit(base[train], y[train] - d["admission"][train])
                predictions["baseline_as_offset"][test] = change_model.predict(base[test]) + d["admission"][test]
            for k in scores:
                scores[k].append(1.0 - np.mean((y - predictions[k]) ** 2) / np.var(y))
        results[name] = {
            k: {"cv_r2_mean": float(np.mean(v)), "cv_r2_sd": float(np.std(v)),
                "cv_r2_range": [float(np.min(v)), float(np.max(v))]}
            for k, v in scores.items()
        }
    return results


def analyse(path: Path, subjects: list[str], args: argparse.Namespace) -> dict[str, object]:
    d = load(path, subjects)
    algebra = variance_algebra(d)
    sd_paired = algebra["sd_follow_up_residual"] / np.sqrt(algebra["variance_ratio_observed"])
    return {
        "threshold_sweep": threshold_sweep(d),
        "strata_decomposition": strata_decomposition(d),
        "variance_algebra": algebra,
        "power": power(algebra["sd_follow_up_residual"], float(sd_paired)),
        "construct_validity": construct_validity(d),
        "learned_prediction": learned_prediction(d),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=Path, required=True)
    parser.add_argument("--v1", type=Path, default=Path("outputs/isles24-paired-mass-effect/paired_mass_effect.csv"))
    parser.add_argument("--v2", type=Path, default=Path("outputs/isles24-paired-v2/paired_mass_effect.csv"))
    parser.add_argument("--screen", type=Path, default=Path("outputs/isles24-cohort-screen/cohort_screen.csv"))
    parser.add_argument("--outcomes", type=Path, default=Path("outputs/isles24-outcomes/outcomes.csv"))
    parser.add_argument("--protocols", default="v1,v2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    subjects = [s.strip() for s in args.subjects.read_text().splitlines() if s.strip()]
    summary: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "subjects": len(subjects),
        "status": "exploratory; no direction accuracy computed",
        "selection": selection(args.screen, args.outcomes, set(subjects)),
    }
    for protocol in args.protocols.split(","):
        summary[f"under_{protocol}"] = analyse(getattr(args, protocol), subjects, args)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
