"""Draw the persistence scatter: admission asymmetry against follow-up asymmetry.

The single most convincing image in the project. Each point is a patient whose
infarct is too small to displace anything, so any asymmetry is theirs rather
than their stroke's, and the points fall on the identity line.

**The output is patient data and must never be committed.** Twenty-seven plotted
points are twenty-seven per-subject measurements, which the ISLES data use
agreement covers exactly as it covers the imaging. It is written under
`outputs/`, which `.gitignore` excludes, and the re-admission list at the bottom
of that file must not be extended to include it. Present it from a local screen;
do not put it in the repository, a public deck, or a poster that is photographed
and posted.

No confirmatory subject appears: the plot is restricted to subjects usable under
both protocols, and v2's confirmatory set is by construction the subjects v1
could not measure.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from poroedema.paired_statistics import correlation_p_value  # noqa: E402

NO_MASS_EFFECT_MAX_ML = 10.0


def _usable(path: Path) -> dict[str, dict[str, str]]:
    with path.open() as handle:
        return {r["subject"]: r for r in csv.DictReader(handle) if r.get("usable") == "True"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v1", type=Path, default=Path("outputs/isles24-paired-mass-effect/paired_mass_effect.csv")
    )
    parser.add_argument(
        "--v2", type=Path, default=Path("outputs/isles24-paired-v2/paired_mass_effect.csv")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/isles24-asymmetry-persistence/persistence.png")
    )
    args = parser.parse_args()

    v1, v2 = _usable(args.v1), _usable(args.v2)
    rows = [v2[s] for s in sorted(set(v1) & set(v2))]
    volume = np.array([float(r["lesion_volume_ml"]) for r in rows])
    small = volume <= NO_MASS_EFFECT_MAX_ML
    admission = np.array([float(r["baseline_asymmetry_percent"]) for r in rows])[small]
    follow_up = np.array([float(r["followup_asymmetry_percent"]) for r in rows])[small]

    correlation = float(np.corrcoef(admission, follow_up)[0, 1])
    count = len(admission)

    figure, axes = plt.subplots(figsize=(6.4, 6.0), dpi=200)
    limit = 1.1 * max(np.abs(admission).max(), np.abs(follow_up).max())

    axes.axhline(0, color="#c9ced6", linewidth=0.8, zorder=1)
    axes.axvline(0, color="#c9ced6", linewidth=0.8, zorder=1)
    axes.plot(
        [-limit, limit],
        [-limit, limit],
        color="#9aa3ae",
        linestyle="--",
        linewidth=1.1,
        zorder=2,
        label="no change (identity)",
    )

    slope, intercept = np.polyfit(admission, follow_up, 1)
    line = np.array([-limit, limit])
    axes.plot(line, slope * line + intercept, color="#c1440e", linewidth=1.8, zorder=3,
              label=f"fit: r = {correlation:.3f}")
    axes.scatter(admission, follow_up, s=46, color="#1f4e79", alpha=0.85,
                 edgecolor="white", linewidth=0.7, zorder=4)

    axes.set_xlim(-limit, limit)
    axes.set_ylim(-limit, limit)
    axes.set_aspect("equal")
    axes.set_xlabel("Ventricular asymmetry at admission (%)\ncomputed tomography")
    axes.set_ylabel("diffusion imaging\nVentricular asymmetry at follow-up (%)")
    axes.set_title(
        "Patients whose infarcts are too small to displace anything\n"
        f"n = {count}, r = {correlation:.3f}, p = {correlation_p_value(correlation, count):.1e}"
        f"  —  {100 * correlation**2:.0f}% of the variance is the patient",
        fontsize=10.5,
    )
    axes.legend(loc="upper left", frameon=False, fontsize=9)
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out)
    print(f"wrote {args.out}  (patient data — do not commit)")


if __name__ == "__main__":
    main()
