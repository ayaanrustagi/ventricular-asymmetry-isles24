"""Measuring mass effect from paired stroke imaging.

Midline shift is the textbook measure of mass effect and it is unusable on the
ISLES 2024 cohort: the lesions are too small, and predicted midline displacement
sits below the measurement floor for 87% of subjects.
Displacement falls as the inverse square of distance from the lesion, so an
endpoint measured near the lesion is far better powered than one measured at the
midline.

This module measures the alternative: **ventricular compression**.  The lateral
ventricles are compliant, deep, and adjacent to MCA territory, so they take up
mass effect well before the midline moves.  A swelling hemisphere squeezes its
own ventricle, leaving relatively more cerebrospinal fluid on the other side.

Two properties of real clinical data drive the design:

* **ADC is not on a consistent scale across subjects.**  The release mixes units
  and the parenchymal median still varies about fourfold within one convention,
  so an absolute diffusivity threshold segments noise on some subjects and
  nothing on others.  Every threshold here is relative to the subject's own
  parenchymal median, which is unit-free.
* **Automated segmentation fails on some subjects**, and a failure that returns
  a plausible-looking number is worse than one that refuses.  Every measurement
  carries quality flags, and a flagged measurement is not silently usable.

Arrays in, numbers out: no file reading here, so the logic is testable on
synthetic volumes without the imaging archive.

Measurement only.  Nothing here predicts, fits, or diagnoses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Cerebrospinal fluid diffuses several times faster than brain parenchyma.
# Expressed as a multiple of the subject's own parenchymal median so the
# threshold survives the release's inconsistent ADC scaling.
CSF_LOW_RATIO = 2.5
# An upper bound trims the artefact and noise tail rather than any real tissue.
CSF_HIGH_RATIO = 6.0

# Lateral ventricles sit near the midline; sulcal fluid at the convexity is
# noisy and is not what a swelling hemisphere compresses first.
CENTRAL_HALF_WIDTH_MM = 45.0

# Cerebrospinal fluid on computed tomography, in Hounsfield units. Water is 0 by
# definition and brain parenchyma runs 20-45, so this window separates cleanly
# without per-subject normalisation.
CT_FLUID_HOUNSFIELD = (0.0, 18.0)

# Plausible range for fluid volume in the central band, in millilitres. Outside
# this, segmentation has failed rather than found an unusual brain.
PLAUSIBLE_FLUID_ML = (5.0, 150.0)

# Fluid diffuses three to four times faster than parenchyma, so an intact map
# reaches well past three times its own median. Some maps in this release stop
# dead at about twice it: the fluid population has been clipped away upstream
# and no threshold can recover it. Three sits in the empty space between the
# two cases rather than inside either.
MINIMUM_FLUID_CONTRAST = 3.0

# The other end of the same statistic catches a different corruption: maps whose
# intensities span five orders of magnitude, with constant plateaus and negative
# values inside the brain. No real diffusion map has fluid ten thousand times
# faster than tissue -- physiology says three to four. The sane cohort tops out
# near 8 and the corrupt maps start near 80,000, so any threshold across four
# orders of magnitude separates them identically; this one is not tuned.
MAXIMUM_FLUID_CONTRAST = 100.0

# High enough to land in the fluid population, low enough that it is not
# measuring the handful of extreme voxels every map has.
FLUID_CONTRAST_PERCENTILE = 99.5

# Skull attenuation floor in Hounsfield units. Bone is far above brain and
# blood, so this separates cleanly.
SKULL_HU_FLOOR = 200.0

# How far inside the brain surface a voxel must sit to be counted as
# ventricular rather than sulcal or subarachnoid. Sulci run along the convexity
# and the subarachnoid space is a shell just inside the skull; both lie within
# about a centimetre of the surface, while the ventricles sit at the centre of
# the hemispheres. Set from that anatomy, not from any outcome.
VENTRICULAR_DEPTH_MM = 12.0

# How far either side of the volume centre to search for the midsagittal plane.
MIDLINE_SEARCH_HALF_WIDTH = 25


@dataclass(frozen=True)
class MidsagittalPlane:
    """Left-right symmetry plane estimated from the skull.

    The skull is rigid and is not deformed by intracranial mass effect, so it
    provides a reference frame that the swelling brain cannot move.  Estimating
    the plane from brain tissue instead would let the very effect being measured
    shift the ruler.
    """

    index: int
    asymmetry: float
    at_search_boundary: bool

    @property
    def reliable(self) -> bool:
        """False when the optimum ran into the edge of the search window.

        A plane pinned at the boundary means the true symmetry plane probably
        lies outside the searched range, so the estimate is not trustworthy.
        """
        return not self.at_search_boundary


@dataclass(frozen=True)
class VentricularAsymmetry:
    """Left-right fluid asymmetry in the central band, with quality flags.

    `left_ml` and `right_ml` are named for the low-index and high-index sides of
    the first array axis, not for anatomy. `asymmetry_percent` is
    100 x (high - low) / total. Which anatomical side is which depends on the
    image orientation: in every ISLES 2024 admission CT the first axis runs
    toward the patient's left (LPS or LAS), so there `right_ml` is the patient's
    LEFT hemisphere and a positive value means more fluid on the patient's left.
    """

    left_ml: float
    right_ml: float
    asymmetry_percent: float
    quality_flags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def usable(self) -> bool:
        return not self.quality_flags

    def to_dict(self) -> dict[str, object]:
        return {
            "left_ml": self.left_ml,
            "right_ml": self.right_ml,
            "asymmetry_percent": self.asymmetry_percent,
            "quality_flags": list(self.quality_flags),
            "usable": self.usable,
            "sign_convention": "positive means more fluid on the high-index side of the first axis "
            "(the patient's left when that axis runs toward the left, as in ISLES 2024 CT)",
        }


def parenchymal_reference(adc: np.ndarray, *, positive_only: bool = True) -> float:
    """The subject's own ADC scale, used to make thresholds unit-free.

    The median over in-brain voxels is dominated by parenchyma, which is stable
    across subjects in physical terms even when the stored numbers are not.
    """
    values = adc[adc > 0] if positive_only else adc[np.isfinite(adc)]
    if values.size == 0:
        raise ValueError("no positive ADC voxels; cannot establish a parenchymal reference")
    reference = float(np.median(values))
    if not np.isfinite(reference) or reference <= 0.0:
        raise ValueError("parenchymal ADC reference is not a positive finite number")
    return reference


def adc_fluid_contrast(adc: np.ndarray) -> float:
    """How far the fluid population sits above parenchyma, in the map's own units.

    A usable diffusion map is strongly bimodal: parenchyma forms a sharp peak and
    cerebrospinal fluid a long tail three to four times above it. Some maps in
    this release have no tail at all -- their histogram is broad, flat, and stops
    at about twice the median, which is *below* where fluid belongs. Their fluid
    contrast was destroyed upstream, most likely by clipping.

    That failure cannot be fixed by choosing a different threshold: any ratio
    window either sits under the cutoff and selects parenchyma, or over it and
    selects nothing. Detecting it matters because the alternative is a guard that
    fires on the *result* -- "implausibly little fluid" -- which cannot be stated
    in advance and explains nothing.

    Computed from the diffusion map alone. It never sees the lesion, the side, or
    the outcome, so it can be applied blind.
    """
    values = np.asarray(adc, dtype=float)
    positive = values[values > 0.0]
    if positive.size == 0:
        raise ValueError("no positive ADC voxels; cannot measure fluid contrast")
    median = float(np.median(positive))
    if not np.isfinite(median) or median <= 0.0:
        raise ValueError("ADC median is not a positive finite number")
    return float(np.percentile(positive, FLUID_CONTRAST_PERCENTILE) / median)


def cerebrospinal_fluid_mask(
    adc: np.ndarray,
    *,
    reference: float | None = None,
    low_ratio: float = CSF_LOW_RATIO,
    high_ratio: float = CSF_HIGH_RATIO,
) -> np.ndarray:
    """Fluid mask, thresholded relative to the subject's own ADC scale."""
    if low_ratio <= 0.0 or high_ratio <= low_ratio:
        raise ValueError("ratios must satisfy 0 < low_ratio < high_ratio")
    scale = parenchymal_reference(adc) if reference is None else float(reference)
    if scale <= 0.0:
        raise ValueError("ADC reference must be positive")
    return (adc > low_ratio * scale) & (adc < high_ratio * scale)


def computed_tomography_fluid_mask(
    computed_tomography: np.ndarray,
    *,
    low_hounsfield: float = CT_FLUID_HOUNSFIELD[0],
    high_hounsfield: float = CT_FLUID_HOUNSFIELD[1],
) -> np.ndarray:
    """Cerebrospinal fluid on non-contrast computed tomography.

    Unlike the diffusion imaging, computed-tomography intensity is calibrated:
    Hounsfield units are defined against water and air, so an absolute window is
    meaningful here and no per-subject normalisation is needed.  Fluid sits near
    water, well below the 20-45 range of brain parenchyma.
    """
    if high_hounsfield <= low_hounsfield:
        raise ValueError("the fluid window must have high above low")
    return (computed_tomography >= low_hounsfield) & (computed_tomography <= high_hounsfield)


def deep_brain_mask(
    brain: np.ndarray,
    spacing_mm: tuple[float, float, float] | np.ndarray,
    depth_mm: float = VENTRICULAR_DEPTH_MM,
) -> np.ndarray:
    """Brain voxels at least `depth_mm` from the brain surface.

    Separates the ventricles from every other pool of cerebrospinal fluid on a
    purely anatomical criterion: **the ventricles are deep, and sulcal and
    subarachnoid fluid is not.**  Sulci run along the convexity, the
    subarachnoid space is a shell just inside the skull, and both sit within a
    centimetre of the surface.  The ventricular system sits at the centre of the
    hemispheres.

    This replaces the failure mode that dominated the paired cohort.  An
    absolute Hounsfield window on computed tomography is correct for *fluid*,
    but it cannot tell ventricular fluid from sulcal fluid, so it returned 150
    to 280 mL where a ventricle holds tens, and a quarter of the cohort was
    discarded by the plausibility guard.

    The criterion carries no free parameter tuned to the outcome: it is a
    distance, in millimetres, from the edge of the brain.  It applies
    identically to both modalities, which matters because the endpoint is a
    difference between them.

    Implemented as a separable erosion so no SciPy dependency is required. A box
    structuring element measures **Chebyshev, not Euclidean** distance, and the
    gap is not small. Measured against a true Euclidean transform on a 40 mm
    sphere at 1 mm spacing, `depth_mm=12` keeps only 39.5% of the voxels a
    Euclidean 12 mm criterion would keep; the shallowest voxel retained sits at
    16.0 mm and the deepest voxel discarded at 20.7 mm. On a curved surface the
    realised depth is therefore roughly 16 mm, reaching 12*sqrt(3) ~ 20.8 mm
    along diagonals.

    An earlier version of this docstring claimed the difference was "smaller
    than a voxel". That was wrong by 4-11 mm and is corrected here rather than
    quietly deleted, because the claim had been copied into the preregistration
    and the README as a statement of fact.

    The consequence is conservative but real: the region is *smaller* than
    advertised, so more genuine ventricle is excluded and the total-fluid
    plausibility guard is more likely to fire. That changes cohort membership,
    which is load-bearing. It does not admit sulcal fluid, which is the failure
    the mask exists to prevent -- over-erosion cannot let peripheral fluid back
    in.

    Read `depth_mm` as "at least this deep, and up to sqrt(3) times deeper along
    diagonals", not as a Euclidean distance.
    """
    mask = np.asarray(brain, dtype=bool)
    if mask.ndim != 3:
        raise ValueError("expected a 3-D brain mask")
    spacing = np.asarray(spacing_mm, dtype=float)
    if spacing.shape != (3,) or not np.all(spacing > 0.0):
        raise ValueError("spacing_mm must be three positive numbers")
    if depth_mm < 0.0:
        raise ValueError("depth must not be negative")
    if depth_mm == 0.0:
        return mask

    eroded = mask
    for axis, step in enumerate(spacing):
        iterations = int(round(depth_mm / float(step)))
        for _ in range(iterations):
            forward = np.roll(eroded, 1, axis=axis)
            backward = np.roll(eroded, -1, axis=axis)
            # A rolled array wraps; the outermost slice has no neighbour, so
            # treat it as outside the brain. Without this the volume boundary
            # would count as interior and the erosion would not close there.
            leading: list[slice] = [slice(None)] * 3
            leading[axis] = slice(0, 1)
            trailing: list[slice] = [slice(None)] * 3
            trailing[axis] = slice(-1, None)
            forward = forward.copy()
            backward = backward.copy()
            forward[tuple(leading)] = False
            backward[tuple(trailing)] = False
            eroded = eroded & forward & backward
            if not eroded.any():
                return eroded
    return eroded


def estimate_midsagittal_plane(
    computed_tomography: np.ndarray,
    *,
    skull_floor: float = SKULL_HU_FLOOR,
    search_half_width: int = MIDLINE_SEARCH_HALF_WIDTH,
) -> MidsagittalPlane:
    """Locate the left-right symmetry plane from the skull.

    Sweeps candidate planes along the first axis and keeps the one whose
    reflected skull profiles match best.  Returns the mismatch and whether the
    optimum landed on the search boundary, so an unreliable estimate is visible
    rather than silently used.
    """
    if computed_tomography.ndim != 3:
        raise ValueError("expected a 3-D computed-tomography volume")
    profile = (computed_tomography > skull_floor).sum(axis=(1, 2)).astype(float)
    length = len(profile)
    if profile.sum() <= 0:
        raise ValueError("no voxels above the skull threshold; wrong modality or units")

    centre = length // 2
    low = max(1, centre - search_half_width)
    high = min(length - 1, centre + search_half_width)

    best_index, best_mismatch = None, np.inf
    for candidate in range(low, high + 1):
        width = min(candidate, length - 1 - candidate)
        if width < 30:
            continue
        left = profile[candidate - width:candidate]
        right = profile[candidate + 1:candidate + 1 + width][::-1]
        span = min(len(left), len(right))
        if span == 0:
            continue
        # Normalize so a plane is not favoured merely for having less skull
        # within its comparison window.
        mismatch = float(np.abs(left[-span:] - right[:span]).sum() / span)
        if mismatch < best_mismatch:
            best_index, best_mismatch = candidate, mismatch

    if best_index is None:
        raise ValueError("no admissible midsagittal candidate; volume is too small along the first axis")

    return MidsagittalPlane(
        index=int(best_index),
        asymmetry=float(best_mismatch),
        at_search_boundary=bool(best_index in (low, high)),
    )


def measure_ventricular_asymmetry(
    fluid_mask: np.ndarray,
    midline_index: int,
    voxel_volume_ml: float,
    voxel_size_mm: float,
    *,
    central_half_width_mm: float = CENTRAL_HALF_WIDTH_MM,
    plausible_fluid_ml: tuple[float, float] = PLAUSIBLE_FLUID_ML,
) -> VentricularAsymmetry:
    """Left-right fluid volumes about the midline, with quality flags.

    Restricted to a central band because sulcal fluid at the convexity is noisy
    and responds to mass effect later than the ventricles do.
    """
    if fluid_mask.ndim != 3:
        raise ValueError("expected a 3-D fluid mask")
    if voxel_volume_ml <= 0.0 or voxel_size_mm <= 0.0:
        raise ValueError("voxel volume and size must be positive")
    if not 0 <= midline_index < fluid_mask.shape[0]:
        raise ValueError("midline index lies outside the volume")

    half_width = int(round(central_half_width_mm / voxel_size_mm))
    low = max(0, midline_index - half_width)
    high = min(fluid_mask.shape[0], midline_index + half_width + 1)
    band = fluid_mask[low:high]
    axis = midline_index - low

    left_ml = float(band[:axis].sum()) * voxel_volume_ml
    right_ml = float(band[axis + 1:].sum()) * voxel_volume_ml
    total = left_ml + right_ml

    flags: list[str] = []
    if total <= 0.0:
        flags.append("no fluid found in the central band")
        return VentricularAsymmetry(left_ml, right_ml, float("nan"), tuple(flags))

    minimum, maximum = plausible_fluid_ml
    if total < minimum:
        flags.append(f"implausibly little central fluid ({total:.1f} mL); segmentation likely failed")
    elif total > maximum:
        flags.append(f"implausibly much central fluid ({total:.1f} mL); threshold likely too permissive")

    asymmetry = 100.0 * (right_ml - left_ml) / total
    return VentricularAsymmetry(left_ml, right_ml, float(asymmetry), tuple(flags))


def lesion_laterality_mm(
    lesion_mask: np.ndarray, midline_index: int, voxel_size_mm: float
) -> float:
    """Signed offset of the lesion centroid from the midline, in millimetres.

    Negative is the low-index side of the midline, positive the high-index side,
    matching `measure_ventricular_asymmetry`. These are image-index sides; see
    `VentricularAsymmetry` for how they map to anatomy.
    """
    if lesion_mask.ndim != 3:
        raise ValueError("expected a 3-D lesion mask")
    if voxel_size_mm <= 0.0:
        raise ValueError("voxel size must be positive")
    counts = lesion_mask.sum(axis=(1, 2)).astype(float)
    total = counts.sum()
    if total <= 0:
        raise ValueError("lesion mask is empty; laterality is undefined")
    centroid = float((np.arange(lesion_mask.shape[0]) * counts).sum() / total)
    return float((centroid - midline_index) * voxel_size_mm)


def compression_consistency(
    lesion_offsets_mm: np.ndarray | list[float],
    asymmetries_percent: np.ndarray | list[float],
) -> float:
    """Fraction of subjects whose fluid asymmetry has the mechanically expected sign.

    A lesion on the low-index side of the midline should compress that side's
    ventricle and leave relatively more fluid on the high-index side, giving a
    positive asymmetry (sides in image-index space, as elsewhere here).  This
    counts how often that holds -- a sign test that needs no magnitude model and
    so cannot be tuned.  Chance is 0.5.
    """
    offsets = np.asarray(lesion_offsets_mm, dtype=float)
    asymmetry = np.asarray(asymmetries_percent, dtype=float)
    if offsets.shape != asymmetry.shape or offsets.ndim != 1:
        raise ValueError("offsets and asymmetries must be 1-D and the same length")
    valid = np.isfinite(offsets) & np.isfinite(asymmetry) & (offsets != 0.0) & (asymmetry != 0.0)
    if not valid.any():
        raise ValueError("no subject has both a lateralized lesion and a measured asymmetry")
    expected_positive = offsets[valid] < 0.0
    observed_positive = asymmetry[valid] > 0.0
    return float(np.mean(expected_positive == observed_positive))
