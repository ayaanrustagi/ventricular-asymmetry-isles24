import numpy as np
import pytest

from poroedema.agreement import asymmetry_percent, bland_altman, dice, icc_2_1

# Shrout and Fleiss (1979), Table 2: six targets rated by four judges.
SHROUT_FLEISS = np.array(
    [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]],
    dtype=float,
)


def test_icc_matches_shrout_fleiss_published_value():
    assert icc_2_1(SHROUT_FLEISS) == pytest.approx(0.29, abs=0.005)


def test_icc_is_one_for_identical_raters():
    values = np.array([1.0, 4.0, 2.0, 8.0])
    assert icc_2_1(np.column_stack([values, values])) == pytest.approx(1.0)


def test_icc_penalises_a_constant_offset():
    values = np.array([1.0, 4.0, 2.0, 8.0])
    assert icc_2_1(np.column_stack([values, values + 3.0])) < 1.0


def test_icc_rejects_bad_shapes():
    with pytest.raises(ValueError):
        icc_2_1(np.array([1.0, 2.0]))


def test_bland_altman_bias_and_limits():
    result = bland_altman(np.array([2.0, 4.0, 6.0]), np.array([1.0, 3.0, 5.0]))
    assert result["bias"] == pytest.approx(1.0)
    assert result["lower"] == pytest.approx(1.0)
    assert result["upper"] == pytest.approx(1.0)


def test_dice_known_overlap():
    a = np.array([1, 1, 0, 0], dtype=bool)
    b = np.array([1, 0, 1, 0], dtype=bool)
    assert dice(a, b) == pytest.approx(0.5)
    assert np.isnan(dice(np.zeros(3, bool), np.zeros(3, bool)))


def test_asymmetry_sign_is_left_minus_right():
    assert asymmetry_percent(30.0, 10.0) == pytest.approx(50.0)
    assert asymmetry_percent(10.0, 30.0) == pytest.approx(-50.0)
    assert np.isnan(asymmetry_percent(0.0, 0.0))
