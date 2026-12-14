import numpy as np
import pytest

from ftt_source.Power.ftt_p_dspch import calibrate_derating, derate_load_bands, dspch


def dispatch_inputs(dispatchable_share):
    suitability = np.zeros((4, 6))
    suitability[1:3, :2] = 1.0
    suitability[3, 5] = 1.0
    shares = np.array([[
        0.0, dispatchable_share * 0.6, dispatchable_share * 0.4,
        1.0 - dispatchable_share,
    ]])
    bands = np.array([[
        dispatchable_share * 0.7, dispatchable_share * 0.3,
        0.0, 0.0, 0.0, 1.0 - dispatchable_share,
    ]])
    return (
        suitability, np.zeros((1, 4)), shares, bands,
        np.zeros(1), np.full((1, 4), 0.3),
        np.array([[0.0, 30.0, 50.0, 0.0]]),
        np.array([[0.0, 10.0, 15.0, 0.0]]), 1, 4, 6, 0,
    )


@pytest.mark.parametrize("dispatch", [dspch.py_func, dspch])
def test_ineligible_capacity_does_not_change_relative_dispatch(dispatch):
    high_share = dispatch(*dispatch_inputs(0.8))[0][0, 1:3, :2] / 0.8
    low_share = dispatch(*dispatch_inputs(0.4))[0][0, 1:3, :2] / 0.4
    np.testing.assert_allclose(high_share, low_share, atol=0.0001, rtol=0)


@pytest.mark.parametrize("zero_cost_sd", [False, True])
def test_empty_bands_and_zero_dispersion_do_not_divide_by_zero(zero_cost_sd):
    inputs = dispatch_inputs(0.8)
    if zero_cost_sd:
        inputs[7][:] = 0.0
    with np.errstate(divide="raise", invalid="raise"):
        allocation, factors, _, _ = dspch.py_func(*inputs)
    assert np.isfinite(allocation).all()
    assert np.isfinite(factors).all()
    np.testing.assert_array_equal(allocation[:, :, 2:5], 0.0)
    if zero_cost_sd:
        np.testing.assert_array_equal(allocation[:, :, :5], 0.0)


@pytest.mark.parametrize(
    "target, expected_multiplier, expected_cf",
    [(0.112, 0.5, 0.112), (0.35, 2.34375, 0.35),
     (0.5, 3.0, 0.392), (0.001, 0.1, 0.0224)],
)
def test_calibration_matches_capped_dispatch_or_nearest_bound(
    target, expected_multiplier, expected_cf
):
    data = {
        "MSLB": np.array([[[0.2, 0.8, 0.0, 0.0, 0.0, 0.0]]]),
        "MLLB": np.array([[[0.8, 0.08, 0.0, 0.0, 0.0, 1.0]]]),
        "MEWL": np.array([[0.224]]),
    }
    multiplier = calibrate_derating(
        data, np.array([[target]]), np.ones((1, 1)), np.zeros((1, 1))
    )
    np.testing.assert_allclose(multiplier, expected_multiplier, atol=1e-10, rtol=0)
    derate_load_bands(data, multiplier, np.zeros((1, 1)))
    achieved = np.sum(data["MSLB"] * data["MLLB"], axis=2)
    np.testing.assert_allclose(achieved, expected_cf, atol=1e-10, rtol=0)


def test_calibration_leaves_must_run_variable_and_absent_technologies_unchanged():
    data = {
        "MSLB": np.zeros((1, 3, 6)),
        "MLLB": np.full((1, 3, 6), 0.4),
        "MEWL": np.full((1, 3), 0.4),
    }
    data["MSLB"][0, :2, 0] = 1.0
    multiplier = calibrate_derating(
        data, np.full((1, 3), 0.7),
        np.array([[1.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]),
    )
    np.testing.assert_array_equal(multiplier, 1.0)
