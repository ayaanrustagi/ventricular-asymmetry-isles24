"""Checks for the ventricular-compression mass-effect measurement.

Every case is built on a synthetic volume whose answer is known by
construction, so the tests do not need the imaging archive and cannot be
satisfied by a formula that merely reproduces itself.  The scale-invariance
tests matter most: the released ADC data mixes units between subjects, and a
measurement that silently depends on that scaling would produce different
answers for identical anatomy.
"""

from __future__ import annotations

import numpy as np

from poroedema.mass_effect import (
    CSF_LOW_RATIO,
    MAXIMUM_FLUID_CONTRAST,
    MINIMUM_FLUID_CONTRAST,
    adc_fluid_contrast,
    cerebrospinal_fluid_mask,
    compression_consistency,
    deep_brain_mask,
    estimate_midsagittal_plane,
    lesion_laterality_mm,
    measure_ventricular_asymmetry,
    parenchymal_reference,
)


def _skull_volume(width: int = 120, midline: int = 60) -> np.ndarray:
    """A hollow box whose left-right symmetry plane sits at `midline`."""
    volume = np.zeros((width, 80, 40), dtype=float)
    for offset in range(1, 41):
        left, right = midline - offset, midline + offset
        if 0 <= left < width:
            volume[left, 10:70, 5:35] = 300.0 if offset == 40 else 30.0
        if 0 <= right < width:
            volume[right, 10:70, 5:35] = 300.0 if offset == 40 else 30.0
    return volume


def _fluid_mask(left_voxels: int, right_voxels: int, midline: int = 60, width: int = 120) -> np.ndarray:
    """Fluid filled outward from the midline, where the ventricles actually sit.

    Filling from the edge of the volume instead would place the fluid outside
    the central band the measurement restricts to, and the test would be
    checking the band rather than the asymmetry.
    """
    mask = np.zeros((width, 20, 20), dtype=bool)
    per_slice = mask.shape[1] * mask.shape[2]

    def fill(indices: list[int], voxels: int) -> None:
        remaining = voxels
        for index in indices:
            if remaining <= 0:
                return
            take = min(per_slice, remaining)
            flat = mask[index].reshape(-1)
            flat[:take] = True
            mask[index] = flat.reshape(mask[index].shape)
            remaining -= take
        if remaining > 0:
            raise ValueError("requested more fluid than the volume can hold")

    fill(list(range(midline - 1, -1, -1)), left_voxels)
    fill(list(range(midline + 1, width)), right_voxels)
    return mask


def test_midsagittal_plane_finds_a_symmetric_skull() -> None:
    plane = estimate_midsagittal_plane(_skull_volume(midline=60))
    assert plane.index == 60
    assert plane.reliable


def test_midsagittal_plane_follows_a_shifted_skull() -> None:
    plane = estimate_midsagittal_plane(_skull_volume(midline=68))
    assert abs(plane.index - 68) <= 1


def test_midsagittal_plane_flags_an_optimum_at_the_search_boundary() -> None:
    # A skull symmetric far from the volume centre pins the optimum at the edge
    # of the search window, which must be reported rather than trusted.
    plane = estimate_midsagittal_plane(_skull_volume(midline=95), search_half_width=5)
    assert not plane.reliable


def test_midsagittal_plane_refuses_a_volume_with_no_bone() -> None:
    try:
        estimate_midsagittal_plane(np.zeros((120, 80, 40)))
    except ValueError as error:
        assert "skull threshold" in str(error)
    else:
        raise AssertionError("a volume with no bone must not yield a midline")


def test_parenchymal_reference_ignores_background_zeros() -> None:
    adc = np.zeros((10, 10, 10))
    adc[:5] = 0.0008
    adc[5:] = 0.0012
    # Background zeros would drag a naive median to 0.
    assert np.isclose(parenchymal_reference(adc), 0.0010, atol=1e-9)


def test_fluid_mask_is_invariant_to_adc_rescaling() -> None:
    # The release stores ADC in mixed units; identical anatomy must segment
    # identically whether it arrives in mm^2/s or 1e-3 mm^2/s.
    rng = np.random.default_rng(20260731)
    adc = rng.uniform(0.0005, 0.0015, size=(12, 12, 12))
    adc[:3] = 0.0035  # fluid
    native = cerebrospinal_fluid_mask(adc)
    rescaled = cerebrospinal_fluid_mask(adc * 1000.0)
    assert np.array_equal(native, rescaled)


def test_fluid_mask_selects_the_fast_diffusing_voxels() -> None:
    adc = np.full((6, 6, 6), 0.0008)
    adc[0] = 0.0008 * (CSF_LOW_RATIO + 0.5)
    mask = cerebrospinal_fluid_mask(adc)
    assert mask[0].all()
    assert not mask[1:].any()


def test_fluid_mask_excludes_the_artefact_tail() -> None:
    adc = np.full((6, 6, 6), 0.0008)
    adc[0] = 0.0008 * 50.0  # far above any real fluid
    assert not cerebrospinal_fluid_mask(adc)[0].any()


def test_symmetric_fluid_gives_zero_asymmetry() -> None:
    mask = _fluid_mask(4000, 4000)
    result = measure_ventricular_asymmetry(mask, 60, voxel_volume_ml=0.002, voxel_size_mm=1.0)
    assert result.usable
    assert np.isclose(result.asymmetry_percent, 0.0)


def test_a_compressed_left_side_gives_positive_asymmetry() -> None:
    # Left compressed -> less fluid on the left -> positive by the stated
    # convention, which is what a swelling left hemisphere produces.
    mask = _fluid_mask(3000, 5000)
    result = measure_ventricular_asymmetry(mask, 60, voxel_volume_ml=0.002, voxel_size_mm=1.0)
    assert result.asymmetry_percent > 0.0
    assert np.isclose(result.asymmetry_percent, 25.0)


def test_asymmetry_is_flagged_when_almost_no_fluid_is_found() -> None:
    # The observed failure mode on real subjects: segmentation collapses and
    # returns a confident-looking ratio from a handful of voxels.
    mask = _fluid_mask(20, 10)
    result = measure_ventricular_asymmetry(mask, 60, voxel_volume_ml=0.002, voxel_size_mm=1.0)
    assert not result.usable
    assert any("implausibly little" in flag for flag in result.quality_flags)


def test_asymmetry_is_flagged_when_the_threshold_is_too_permissive() -> None:
    # Whole-brain fluid rather than ventricles: what a too-low ADC ratio gives.
    mask = _fluid_mask(20000, 20000)
    result = measure_ventricular_asymmetry(mask, 60, voxel_volume_ml=0.01, voxel_size_mm=1.0)
    assert not result.usable
    assert any("implausibly much" in flag for flag in result.quality_flags)


def test_empty_fluid_reports_not_a_number_rather_than_zero() -> None:
    # Zero would read as perfect symmetry, the opposite of "no measurement".
    mask = np.zeros((120, 20, 20), dtype=bool)
    result = measure_ventricular_asymmetry(mask, 60, voxel_volume_ml=0.002, voxel_size_mm=1.0)
    assert np.isnan(result.asymmetry_percent)
    assert not result.usable


def test_central_band_excludes_distant_fluid() -> None:
    # Fluid far lateral to the midline is sulcal, not ventricular, and must not
    # enter the measurement.
    mask = np.zeros((120, 20, 20), dtype=bool)
    mask[5:10] = True  # far left of a midline at 60
    result = measure_ventricular_asymmetry(
        mask, 60, voxel_volume_ml=0.002, voxel_size_mm=1.0, central_half_width_mm=20.0
    )
    assert result.left_ml == 0.0


def test_lesion_laterality_sign_matches_the_asymmetry_convention() -> None:
    lesion = np.zeros((120, 20, 20), dtype=bool)
    lesion[20:30] = True
    assert lesion_laterality_mm(lesion, 60, 1.0) < 0.0

    lesion = np.zeros((120, 20, 20), dtype=bool)
    lesion[90:100] = True
    assert lesion_laterality_mm(lesion, 60, 1.0) > 0.0


def test_lesion_laterality_scales_with_voxel_size() -> None:
    lesion = np.zeros((120, 20, 20), dtype=bool)
    lesion[20:30] = True
    fine = lesion_laterality_mm(lesion, 60, 1.0)
    coarse = lesion_laterality_mm(lesion, 60, 2.0)
    assert np.isclose(coarse, 2.0 * fine)


def test_lesion_laterality_refuses_an_empty_mask() -> None:
    try:
        lesion_laterality_mm(np.zeros((10, 10, 10), dtype=bool), 5, 1.0)
    except ValueError as error:
        assert "empty" in str(error)
    else:
        raise AssertionError("an empty lesion must not report a laterality")


def test_compression_consistency_is_one_when_every_sign_agrees() -> None:
    offsets = [-30.0, -10.0, 25.0, 40.0]
    asymmetry = [12.0, 3.0, -8.0, -20.0]
    assert compression_consistency(offsets, asymmetry) == 1.0


def test_compression_consistency_is_zero_when_every_sign_opposes() -> None:
    offsets = [-30.0, -10.0, 25.0, 40.0]
    asymmetry = [-12.0, -3.0, 8.0, 20.0]
    assert compression_consistency(offsets, asymmetry) == 0.0


def test_compression_consistency_ignores_unmeasured_subjects() -> None:
    offsets = [-30.0, -10.0, 25.0]
    asymmetry = [12.0, np.nan, -8.0]
    assert compression_consistency(offsets, asymmetry) == 1.0


def test_computed_tomography_fluid_window_selects_water_not_parenchyma() -> None:
    from poroedema.mass_effect import computed_tomography_fluid_mask

    volume = np.array([[[-1000.0, 5.0, 35.0, 300.0]]])  # air, fluid, brain, bone
    mask = computed_tomography_fluid_mask(volume)[0, 0]
    assert list(mask) == [False, True, False, False]


def test_computed_tomography_fluid_window_is_absolute_not_normalised() -> None:
    # Hounsfield units are calibrated against water, so unlike ADC the same
    # window must apply to every subject without rescaling.
    from poroedema.mass_effect import computed_tomography_fluid_mask

    volume = np.full((4, 4, 4), 8.0)
    assert computed_tomography_fluid_mask(volume).all()
    assert not computed_tomography_fluid_mask(volume * 5.0).any()


def test_computed_tomography_fluid_window_rejects_an_inverted_range() -> None:
    from poroedema.mass_effect import computed_tomography_fluid_mask

    try:
        computed_tomography_fluid_mask(np.zeros((2, 2, 2)), low_hounsfield=20.0, high_hounsfield=0.0)
    except ValueError as error:
        assert "high above low" in str(error)
    else:
        raise AssertionError("an inverted window must be refused")


def _brain_with_sulci_and_ventricles() -> tuple[np.ndarray, np.ndarray]:
    """A crude head: a solid brain, peripheral sulcal fluid, deep ventricles."""
    brain = np.zeros((60, 60, 60), dtype=bool)
    brain[5:55, 5:55, 5:55] = True

    fluid = np.zeros_like(brain)
    # Sulcal fluid: a shell just inside the brain surface.
    fluid[6:8, 6:54, 6:54] = True
    fluid[52:54, 6:54, 6:54] = True
    # Ventricles: two deep pools either side of the midline at index 30.
    fluid[26:29, 26:34, 26:34] = True
    fluid[31:34, 26:34, 26:34] = True
    return brain, fluid


def test_depth_mask_removes_sulcal_fluid_and_keeps_ventricles() -> None:
    brain, fluid = _brain_with_sulci_and_ventricles()
    deep = deep_brain_mask(brain, (1.0, 1.0, 1.0), depth_mm=10.0)

    kept = fluid & deep
    # Both ventricular pools survive intact.
    assert kept[26:29, 26:34, 26:34].all()
    assert kept[31:34, 26:34, 26:34].all()
    # No peripheral shell voxel survives.
    assert not kept[6:8].any()
    assert not kept[52:54].any()


def test_depth_mask_shrinks_by_the_requested_distance() -> None:
    brain = np.zeros((40, 40, 40), dtype=bool)
    brain[10:30, 10:30, 10:30] = True
    deep = deep_brain_mask(brain, (1.0, 1.0, 1.0), depth_mm=3.0)
    coordinates = np.argwhere(deep)
    assert coordinates.min() == 13
    assert coordinates.max() == 26


def test_depth_mask_respects_anisotropic_spacing() -> None:
    """A 4 mm slice thickness must erode far fewer slices than 1 mm in-plane."""
    brain = np.zeros((40, 40, 40), dtype=bool)
    brain[5:35, 5:35, 5:35] = True
    deep = deep_brain_mask(brain, (1.0, 1.0, 4.0), depth_mm=4.0)
    coordinates = np.argwhere(deep)
    assert coordinates[:, 0].min() == 9  # 4 voxels of 1 mm
    assert coordinates[:, 2].min() == 6  # 1 voxel of 4 mm


def test_depth_mask_closes_at_the_volume_boundary() -> None:
    """A brain touching the array edge must still be eroded there."""
    brain = np.ones((20, 20, 20), dtype=bool)
    deep = deep_brain_mask(brain, (1.0, 1.0, 1.0), depth_mm=2.0)
    assert not deep[0].any() and not deep[-1].any()
    assert deep[2:-2, 2:-2, 2:-2].all()


def test_depth_mask_of_a_thin_structure_is_empty() -> None:
    brain = np.zeros((20, 20, 20), dtype=bool)
    brain[9:11, :, :] = True
    assert not deep_brain_mask(brain, (1.0, 1.0, 1.0), depth_mm=5.0).any()


def test_zero_depth_is_the_identity() -> None:
    brain, _ = _brain_with_sulci_and_ventricles()
    assert np.array_equal(deep_brain_mask(brain, (1.0, 1.0, 1.0), depth_mm=0.0), brain)


def test_depth_mask_rejects_bad_spacing() -> None:
    brain = np.ones((5, 5, 5), dtype=bool)
    for spacing in ((0.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, 1.0)):
        try:
            deep_brain_mask(brain, spacing, depth_mm=1.0)
        except ValueError:
            continue
        raise AssertionError(f"spacing {spacing} must be rejected")


def _bimodal_adc(parenchyma: float = 0.8e-3, fluid_ratio: float = 3.6) -> np.ndarray:
    """A healthy diffusion map: a sharp tissue peak plus a distinct fluid population.

    Fluid is 2% of the volume, which is roughly what the ventricles occupy, and
    sits far enough above tissue that the two do not overlap.
    """
    generator = np.random.default_rng(20240617)
    tissue = generator.normal(parenchyma, 0.05 * parenchyma, 98_000)
    fluid = generator.normal(fluid_ratio * parenchyma, 0.05 * parenchyma, 2_000)
    return np.abs(np.concatenate([tissue, fluid]))


def test_intact_map_shows_a_fluid_population() -> None:
    contrast = adc_fluid_contrast(_bimodal_adc())
    assert contrast >= MINIMUM_FLUID_CONTRAST, contrast


def test_clipped_map_has_no_fluid_population() -> None:
    """Clipping at twice the median destroys the tail the criterion looks for."""
    adc = _bimodal_adc()
    clipped = np.minimum(adc, 2.0 * np.median(adc))
    contrast = adc_fluid_contrast(clipped)
    assert contrast < MINIMUM_FLUID_CONTRAST, contrast


def test_contrast_is_invariant_to_the_stored_unit_scale() -> None:
    """The release stores ADC in two conventions a thousandfold apart.

    A criterion applied across the cohort has to be blind to that, or it would
    be measuring the file format rather than the image.
    """
    adc = _bimodal_adc()
    assert np.isclose(adc_fluid_contrast(adc), adc_fluid_contrast(adc * 1000.0))


def test_background_voxels_do_not_change_the_contrast() -> None:
    """Zeros are outside the head and must not shift the parenchymal reference."""
    adc = _bimodal_adc()
    padded = np.concatenate([adc, np.zeros(500_000)])
    assert np.isclose(adc_fluid_contrast(adc), adc_fluid_contrast(padded))


def test_contrast_rejects_a_map_with_no_positive_voxels() -> None:
    for empty in (np.zeros(64), np.full(64, -1.0)):
        try:
            adc_fluid_contrast(empty)
        except ValueError:
            continue
        raise AssertionError("a map with no positive voxels must be rejected")


def test_a_corrupt_map_exceeds_the_upper_contrast_bound() -> None:
    """The second corruption: plateaus and a five-order-of-magnitude range.

    Twenty maps in this release carry constant plateaus, negative values inside
    the brain, and intensities up to 2e5. No real map has fluid ten thousand
    times faster than tissue, so the same statistic catches them from above.
    """
    adc = _bimodal_adc()
    corrupt = adc.copy()
    corrupt[:1000] = 1e5 * np.median(adc)
    assert adc_fluid_contrast(corrupt) > MAXIMUM_FLUID_CONTRAST


def test_the_upper_bound_sits_in_an_empty_gap_four_orders_wide() -> None:
    """The claim is about the gap in the DATA, not the ratio of the two bounds.

    An earlier version of this test asserted
    `MAXIMUM_FLUID_CONTRAST / MINIMUM_FLUID_CONTRAST > 10`, which is 33 -- one
    and a half orders, not four -- and could not fail against the claim it
    named. The real statement is that the sane cohort tops out at 8.10 and the
    corrupt maps begin at 79,384, so any cut placed between them gives an
    identical partition. That is what makes the upper bound untunable.
    """
    highest_intact, lowest_corrupt = 8.10, 79_384.0
    assert highest_intact < MAXIMUM_FLUID_CONTRAST < lowest_corrupt
    assert lowest_corrupt / highest_intact > 1e3


def test_the_lower_bound_is_NOT_in_an_empty_gap() -> None:
    """And the same argument must not be borrowed for the lower bound.

    Eleven subjects fall below 3.0 but the cohort median is 3.54, so roughly
    half the cohort sits between the threshold and the median. The lower bound
    is on the steep part of the density, not in a gap, and is defended on
    physiology alone. Asserted so nobody later claims otherwise.
    """
    cohort_median = 3.54
    assert MINIMUM_FLUID_CONTRAST < cohort_median < 2.0 * MINIMUM_FLUID_CONTRAST


def test_small_negative_noise_does_not_condemn_a_map() -> None:
    """Fitted ADC maps routinely carry small negatives near background.

    79 of 125 subjects have them and 53 of those measure fine, so negativity
    alone must not be an exclusion -- only the magnitude structure is.
    """
    adc = _bimodal_adc()
    noisy = np.concatenate([adc, -1e-6 * np.ones(5_000)])
    contrast = adc_fluid_contrast(noisy)
    assert MINIMUM_FLUID_CONTRAST <= contrast <= MAXIMUM_FLUID_CONTRAST
