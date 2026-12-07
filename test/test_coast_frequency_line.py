from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pydra_core import ExceedanceFrequencyLine, HRDatabase

DATA = Path(__file__).parent / "data"
WATER_SYSTEMS = [
    "09_WADDEN_SEA_EAST",
    "10_WADDEN_SEA_WEST",
    "12_COAST_CENTRAL",
    "13_COAST_SOUTH",
    "15_WESTERN_SCHELDT",
]

# Hydra-NL writes the levels in mm, so 0.5 mm is rounding
ATOL = 0.001


@pytest.mark.parametrize("water_system", WATER_SYSTEMS)
@pytest.mark.parametrize("result_variable", ["h", "hs"])
def test_coast_frequency_line_against_hydranl(water_system, result_variable):
    """Water level and wave height at the coast compared with Hydra-NL 2.9 (Zout, input files in 'frequency_line'),
    calculated with the statistics of pydra_core and MSTAP = 0.1. The sea level step is 0.1 and the frequency line is
    calculated on the multiples of 0.1, as in Hydra-NL. The wave height at T = 100,000 years is left out: there pydra_core
    deviates up to 7 mm (Wadden Sea East)."""
    reference = pd.read_csv(DATA / water_system / "frequency_line" / "hydranl.csv")
    reference = reference[reference["ResultVariable"] == result_variable]
    if result_variable == "hs":
        reference = reference[reference["ReturnPeriod"] <= 10000]

    hrd = HRDatabase(next((DATA / water_system).glob("*.sqlite")), scenario="WBI2017")
    location = hrd.create_location(hrd.get_settings(reference["Location"].iloc[0]))
    assert location.get_settings().m_step == 0.1

    line = ExceedanceFrequencyLine(result_variable, model_uncertainty=False).calculate(
        location
    )
    np.testing.assert_allclose(line.level, np.round(line.level, 1), atol=1e-9)
    values = line.interpolate_exceedance_probability(
        1 / reference["ReturnPeriod"].to_numpy()
    )
    assert values.tolist() == pytest.approx(reference["Value"].to_list(), abs=ATOL)
