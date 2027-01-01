import numpy as np
import pytest

from ftt_source.Freight.ftt_fr_lcof import get_lcof

C6TI = [
    '1 Purchase cost (USD/veh)', '2 Std of purchase cost',
    '3 fuel cost (USD/km)', '4 std fuel cost',
    '5 O&M costs (USD/km)', '6 std O&M',
    '7 Discount rate', '8 Lifetime (y)', '9 Energy use (MJ/vkm)',
    '10 Loads (t or passengers/veh)', '11 Gamma',
    '12 CO2 emissions (gCO2/km)', '15 Average mileage (km/y)',
]
VALUES = [100000, 0, 0.4, 0, 0.1, 0, 0.05, 15, 10, 10, 0, 800, 50000]
N_TECHS = 45


def get_cost_with_policy(**policies):
    """Levelised cost with policy for one truck type in one region."""
    titles = {'C6TI': C6TI, 'RTI': ['Region'], 'FTTI': range(N_TECHS)}
    data = {
        'BZTC': np.tile(np.array(VALUES, dtype=float), (1, N_TECHS, 1)),
        'ZTVT': np.zeros((1, N_TECHS)),
        'ZTRT': np.zeros((1, N_TECHS)),
        'RZCO': np.zeros(1),
        'RZFT': np.zeros(1),
    }
    for name, value in policies.items():
        data[name] = data[name] + value
    get_lcof(data, titles, carbon_costs=np.zeros((1, N_TECHS)), year=2030)
    return data['ZTTC'][0, 0]


def test_registration_carbon_tax_equals_same_tax_on_purchase_price():
    # 10 USD/(gCO2/km) * 800 gCO2/km = 8,000 USD, or 8% of the purchase price
    assert get_cost_with_policy(RZCO=10) == pytest.approx(
        get_cost_with_policy(ZTVT=0.08))


def test_annual_road_tax_is_spread_over_mileage_and_load():
    # 1,000 USD per vehicle-year over 50,000 km and 10 t
    assert (get_cost_with_policy(ZTRT=1000) - get_cost_with_policy()
            == pytest.approx(1000 / 50000 / 10))
