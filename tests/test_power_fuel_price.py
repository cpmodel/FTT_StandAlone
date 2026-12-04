import numpy as np
import pytest

from ftt_source.Power.ftt_p_fuel_price import (
    get_marginal_fuel_prices_mewp,
    get_merit_order_price,
)


@pytest.mark.parametrize("mixed_pricing", [False, True])
@pytest.mark.parametrize("weighted_mode", [0, 1])
def test_weighted_prices_handle_empty_old_and_new_capacity(mixed_pricing, weighted_mode):
    data = {
        "MPRI": np.full(5, weighted_mode, dtype=float),
        "MEWP": np.full((5, 7), -1.0),
        "MERC": np.tile([1.0, 2.0, 3.0, 4.0], (5, 1)),
        "MEWK": np.array([[0, 0, 0], [80, 20, 0], [0, 0, 10],
                          [10, 0, 0], [10, 10, 0]], dtype=float),
        "MEWI": np.array([[0, 0, 0], [20, 0, 0], [0, 0, 20],
                          [0, 0, 0], [15, 0, 0]], dtype=float),
        "MEWL": np.array([[1, 1, 1], [0.5, 1, 1], [1, 1, 1],
                          [0, 0, 0], [1, 1, 1]], dtype=float),
        "MECC incl CO2": np.tile([100.0, 200.0, 300.0], (5, 1)),
        "MECC only CO2": np.tile([40.0, 80.0, 120.0], (5, 1)),
        "MEWG": np.zeros((5, 3)),
        "Gen_by_lb": np.zeros((5, 3, 6)),
        "MWMC": np.tile([5.0, 100.0, 10.0], (5, 1)),
        "MLB1": np.zeros((5, 6)),
        "MLBP": np.full((5, 6), -1.0),
    }
    if mixed_pricing:
        data["MPRI"][[0, 2, 4]] = 2
    pricing_modes = np.where(data["MPRI"] == 0, 1, data["MPRI"])
    data["MEWG"][1] = [50.0, 0.0, 50.0]
    data["MEWG"][2, 2] = 100.0
    data["MEWG"][4] = [20.0, 80.0, 0.0]
    indices = {
        "hard_coal_fuel_idx": 0, "other_coal_fuel_idx": 1,
        "crude_oil_fuel_idx": 2, "heavy_fuel_oil_fuel_idx": 3,
        "biofuels_fuel_idx": 4, "electricity_fuel_idx": 5,
        "oil_res_idx": 0, "coal_res_idx": 1, "gas_res_idx": 2, "biomass_res_idx": 3,
    }
    with np.errstate(divide="raise", invalid="raise"):
        result = get_marginal_fuel_prices_mewp(
            data, {"RTI": list(range(5))}, np.tile([1, 0, 1], (5, 1)),
            {"solar": 2, "wind": [0]}, indices,
        )

    expected_prices = [0, 80.44, 16.9, 0, 0] if mixed_pricing else [0, 80.44, 315.64, 0, 96.8904]
    np.testing.assert_allclose(result["MEWP"][:, 5], expected_prices)
    np.testing.assert_array_equal(result["MEWP"][:, :5], np.tile([2, 2, 1, 3, 4], (5, 1)))
    np.testing.assert_array_equal(result["MEWP"][:, 6], -1)
    np.testing.assert_array_equal(result["MPRI"], pricing_modes)
    np.testing.assert_array_equal(result["MLBP"][pricing_modes == 1], -1)
    if mixed_pricing:
        np.testing.assert_allclose(
            result["MLBP"][pricing_modes == 2],
            np.tile([10, 13, 13.65, 15.6, 17.55, 16.9], (3, 1)),
        )


@pytest.mark.parametrize("baseload_height, shares, baseload_price, vre_weight", [
    (0.1, [0.4, 0.4, 0.2], 60.0, 0.0),
    (0.025, [0.2, 0.2, 0.6], 35.0, 1 / 3),
    (0.0, [0.0, 0.0, 1.0], 10.0, 1.0),
])
def test_merit_order_prices_include_smoothing_and_load_band_adjustments(
    baseload_height, shares, baseload_price, vre_weight,
):
    data = {
        "Gen_by_lb": np.array([[[1, 0, 0, 0, 0, 0],
                                [1, 2, 3, 4, 0, 0],
                                [0, 0, 0, 0, 0, 5]]], dtype=float),
        "MWMC": np.array([[20.0, 100.0, 10.0]]),
        "MLBP": np.zeros((1, 6)),
        "MLB1": np.array([[baseload_height, 0, 0, 0, 0, 0]]),
        "MEWG": np.array([shares]),
    }
    expected_bands = [baseload_price, 100.0, 105.0, 120.0, 17.55, 13.0]
    expected_non_vre = (
        baseload_price * 4366 + 100 * 2200 + 105 * 1500 + 120 * 620 + 17.55 * 80
    ) / 8766
    expected_price = vre_weight * 13 + (1 - vre_weight) * expected_non_vre

    for _ in range(2):
        price = get_merit_order_price(data, 0, np.array([[0, 0, 1]]))
        np.testing.assert_allclose(data["MLBP"][0], expected_bands)
        assert price == pytest.approx(expected_price)


def test_merit_order_prices_with_empty_load_bands():
    data = {
        "Gen_by_lb": np.zeros((1, 3, 6)),
        "MWMC": np.array([[20.0, 100.0, 10.0]]),
        "MLBP": np.zeros((1, 6)),
        "MLB1": np.zeros((1, 6)),
        "MEWG": np.array([[0.0, 0.0, 1.0]]),
    }
    price = get_merit_order_price(data, 0, np.array([[0, 0, 1]]))
    np.testing.assert_allclose(data["MLBP"][0], [10, 13, 13.65, 15.6, 17.55, 16.9])
    assert price == pytest.approx(16.9)
