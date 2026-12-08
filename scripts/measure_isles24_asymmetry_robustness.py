"""Does the admission-follow-up correlation survive breaking every shared input?

Reviewer 3 pointed out that the two timepoints are not as independent as the
manuscript said. The fluid thresholds differ, but both measurements used:

  * the same midsagittal plane, estimated once on admission CT,
  * the same brain mask (the support of the registered ADC map), and
  * under protocol v2, the same depth mask derived from it.

A subject-specific error in any of these enters both timepoints identically,
and a shared error that varies between subjects *does* add a common component
to both, which inflates their correlation. The manuscript's statement that a
plane error "cannot by itself manufacture the correlation" was wrong.

This re-measures every subject with each shared input replaced by one estimated
from that timepoint's own image:

  shared       the published pipeline (reproduces the manuscript numbers)
  indep_plane  follow-up plane re-estimated from the ADC brain support
  indep_mask   admission brain and depth masks built from the CT alone
  indep_both   both of the above; the timepoints now share only the
               affine registration supplied with the release

It also records asymmetry over a grid of plane translations and rotations, so
the sensitivity of the endpoint to plane error can be stated in percentage
points per millimetre and per degree.

Measurement only. No direction accuracy, no model.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from datetime import UTC, datetime
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from poroedema.mass_effect import (
    CENTRAL_HALF_WIDTH_MM,
    PLAUSIBLE_FLUID_ML,
    SKULL_HU_FLOOR,
    VENTRICULAR_DEPTH_MM,
    cerebrospinal_fluid_mask,
    computed_tomography_fluid_mask,
    deep_brain_mask,
    estimate_midsagittal_plane,
)

SHIFTS_MM = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
YAW_DEG = (-4.0, -2.0, 0.0, 2.0, 4.0)
ROLL_DEG = (-4.0, -2.0, 0.0, 2.0, 4.0)
# Intracranial soft tissue and fluid on CT, excluding air and bone.
CT_BRAIN_HU = (-10.0, 100.0)
SEARCH_HALF_WIDTH = 25


def ct_brain_mask(ct: np.ndarray) -> np.ndarray:
    """Intracranial contents from CT alone: inside the skull ring, not bone, not air."""
    skull = ct > SKULL_HU_FLOOR
    cavity = np.zeros_like(skull)
    for z in range(ct.shape[2]):
        cavity[:, :, z] = ndimage.binary_fill_holes(skull[:, :, z]) & ~skull[:, :, z]
    soft = cavity & (ct > CT_BRAIN_HU[0]) & (ct < CT_BRAIN_HU[1])
    soft = ndimage.binary_opening(soft, iterations=2)
    labels, count = ndimage.label(soft)
    if count == 0:
        raise ValueError("no intracranial soft tissue found on CT")
    sizes = ndimage.sum(soft, labels, index=np.arange(1, count + 1))
    brain = labels == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(brain)


def mask_symmetry_plane(mask: np.ndarray, half_width: int = SEARCH_HALF_WIDTH) -> tuple[int, bool]:
    """Sagittal index about which a binary mask is most nearly mirror-symmetric.

    Used on the follow-up ADC support, which is skull-stripped and so cannot use
    the skull method. Searched on a two-fold in-plane downsampling, like the
    admission estimate, and returned at full resolution.
    """
    small = mask[::2, ::2, :].astype(np.int8)
    length = small.shape[0]
    centre = length // 2
    low, high = max(1, centre - half_width), min(length - 2, centre + half_width)
    best, best_cost = None, np.inf
    for candidate in range(low, high + 1):
        span = min(candidate, length - candidate - 1)
        left = small[candidate - span:candidate][::-1]
        right = small[candidate + 1:candidate + 1 + span]
        cost = float(np.mean(left != right))
        if cost < best_cost:
            best, best_cost = candidate, cost
    return int(best) * 2, bool(best in (low, high))


def side_volumes(
    fluid: np.ndarray,
    spacing: np.ndarray,
    voxel_ml: float,
    midline_index: float,
    centre_yz: tuple[float, float],
    shift_mm: float = 0.0,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> tuple[float, float]:
    """Fluid on each side of a (possibly tilted) sagittal plane, within the central band.

    Returns (low-index side, high-index side) in mL. At zero perturbation this
    reproduces `measure_ventricular_asymmetry` exactly: the plane slice itself is
    excluded and the band is the same whole number of voxels.
    """
    x, y, z = np.nonzero(fluid)
    dx = (x - midline_index) * spacing[0] - shift_mm
    dy = (y - centre_yz[0]) * spacing[1]
    dz = (z - centre_yz[1]) * spacing[2]
    yaw, roll = np.radians(yaw_deg), np.radians(roll_deg)
    normal = np.array([np.cos(yaw) * np.cos(roll), np.sin(yaw), np.sin(roll)])
    normal /= np.linalg.norm(normal)
    distance = normal[0] * dx + normal[1] * dy + normal[2] * dz
    band = int(round(CENTRAL_HALF_WIDTH_MM / spacing[0])) * spacing[0]
    inside = np.abs(distance) <= band + 1e-6
    low = float(np.sum(inside & (distance < -1e-6))) * voxel_ml
    high = float(np.sum(inside & (distance > 1e-6))) * voxel_ml
    return low, high


def asymmetry(low: float, high: float) -> tuple[float, str]:
    total = low + high
    if total <= 0.0:
        return float("nan"), "no fluid"
    flag = ""
    if not PLAUSIBLE_FLUID_ML[0] <= total <= PLAUSIBLE_FLUID_ML[1]:
        flag = f"implausible central fluid {total:.1f} mL"
    return 100.0 * (high - low) / total, flag


def measure_subject(root: Path, subject: str, depths: tuple[float, ...]) -> list[dict[str, object]]:
    derivatives = root / "derivatives" / subject / "ses-02"
    ct_image = nib.load(root / "raw_data" / subject / "ses-01" / f"{subject}_ses-01_ncct.nii.gz")
    spacing = np.abs(np.diag(ct_image.affine)[:3]).astype(float)
    voxel_ml = float(abs(np.linalg.det(ct_image.affine[:3, :3])) / 1000.0)
    ct = np.asarray(ct_image.dataobj, dtype=np.float32)
    adc = np.asarray(nib.load(derivatives / f"{subject}_ses-02_space-ncct_adc.nii.gz").dataobj, dtype=np.float32)

    ct_plane = estimate_midsagittal_plane(ct[::2, ::2, :])
    planes = {"ct_skull": (ct_plane.index * 2, not ct_plane.reliable)}
    adc_brain = adc > 0
    planes["adc_brain"] = mask_symmetry_plane(adc_brain)

    brain_ct = ct_brain_mask(ct)
    yz = np.nonzero(adc_brain.any(axis=0))
    centre_yz = (float(np.mean(yz[0])), float(np.mean(yz[1])))

    rows: list[dict[str, object]] = []
    for depth in depths:
        protocol = "v2" if depth > 0 else "v1"
        shared_brain = adc_brain & deep_brain_mask(adc_brain, spacing, depth) if depth > 0 else adc_brain
        own_ct_brain = brain_ct & deep_brain_mask(brain_ct, spacing, depth) if depth > 0 else brain_ct
        fup_fluid = cerebrospinal_fluid_mask(adc) & shared_brain
        ct_fluid_window = computed_tomography_fluid_mask(ct)
        adm_shared = ct_fluid_window & shared_brain
        adm_own = ct_fluid_window & own_ct_brain

        variants = {
            "shared": (adm_shared, "ct_skull", "ct_skull"),
            "indep_plane": (adm_shared, "ct_skull", "adc_brain"),
            "indep_mask": (adm_own, "ct_skull", "ct_skull"),
            "indep_both": (adm_own, "ct_skull", "adc_brain"),
        }
        for name, (adm_fluid, adm_plane, fup_plane) in variants.items():
            for timepoint, fluid, plane in (("adm", adm_fluid, adm_plane), ("fup", fup_fluid, fup_plane)):
                low, high = side_volumes(fluid, spacing, voxel_ml, planes[plane][0], centre_yz)
                value, flag = asymmetry(low, high)
                rows.append(
                    dict(subject=subject, protocol=protocol, variant=name, timepoint=timepoint,
                         shift_mm=0.0, yaw_deg=0.0, roll_deg=0.0, low_ml=low, high_ml=high,
                         asymmetry_percent=value, flag=flag)
                )

        for timepoint, fluid in (("adm", adm_shared), ("fup", fup_fluid)):
            for shift, yaw, roll in itertools.product(SHIFTS_MM, YAW_DEG, ROLL_DEG):
                if shift == yaw == roll == 0.0:
                    continue
                low, high = side_volumes(
                    fluid, spacing, voxel_ml, planes["ct_skull"][0], centre_yz, shift, yaw, roll
                )
                value, flag = asymmetry(low, high)
                rows.append(
                    dict(subject=subject, protocol=protocol, variant="perturbed", timepoint=timepoint,
                         shift_mm=shift, yaw_deg=yaw, roll_deg=roll, low_ml=low, high_ml=high,
                         asymmetry_percent=value, flag=flag)
                )

    plane_row = dict(
        subject=subject, protocol="plane", variant="plane_agreement", timepoint="both",
        shift_mm=(planes["adc_brain"][0] - planes["ct_skull"][0]) * spacing[0],
        yaw_deg=0.0, roll_deg=0.0, low_ml=float(planes["ct_skull"][0]), high_ml=float(planes["adc_brain"][0]),
        asymmetry_percent=float("nan"),
        flag=";".join(n for n, (_, edge) in planes.items() if edge),
    )
    rows.append(plane_row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--subjects", type=Path, required=True, help="text file, one subject per line")
    parser.add_argument("--out", type=Path, default=Path("outputs/isles24-asymmetry-robustness"))
    args = parser.parse_args()

    subjects = [line.strip() for line in args.subjects.read_text().splitlines() if line.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out / "robustness_long.csv"
    done: set[str] = set()
    if table.is_file():
        with table.open() as handle:
            done = {row["subject"] for row in csv.DictReader(handle)}

    fields = ["subject", "protocol", "variant", "timepoint", "shift_mm", "yaw_deg", "roll_deg",
              "low_ml", "high_ml", "asymmetry_percent", "flag"]
    failures = {}
    with table.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not done:
            writer.writeheader()
        for subject in subjects:
            if subject in done:
                continue
            try:
                writer.writerows(measure_subject(args.root, subject, (0.0, VENTRICULAR_DEPTH_MM)))
                handle.flush()
                print(f"{subject} ok", flush=True)
            except (ValueError, FileNotFoundError) as error:
                failures[subject] = str(error)
                print(f"{subject} FAILED: {error}", flush=True)

    (args.out / "run.json").write_text(json.dumps({
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "subjects_requested": len(subjects),
        "failures": failures,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
