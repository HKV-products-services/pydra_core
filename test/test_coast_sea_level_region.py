from pathlib import Path

import pandas as pd
import pytest

from pydra_core import ExceedanceFrequencyLine, HRDatabase

DATA = Path(__file__).parent / "data" / "11_COAST_NORTH"
DATABASE = DATA / "DEMO_HollandseKust.sqlite"

# Water level without model uncertainty from Hydra-NL 2.9 (Rekenhart_Zout, input files in 'sea_level_region')
REFERENCE = pd.read_csv(DATA / "sea_level_region" / "hydranl_h.csv")
ATOL = 0.01


@pytest.mark.parametrize(
    "location",
    [
        # Just north-west of IJmuiden, but south of the line IJmuiden - IJmuiden virtueel
        "HK_3_hd02-00005",
        # Between Hoek van Holland and IJmuiden
        "HK_3_kw03-00044",
    ],
)
def test_sea_level_stations_between_hoek_van_holland_and_ijmuiden(location):
    settings = HRDatabase(DATABASE, scenario="WBI2017").get_settings(location)
    stations = [
        getattr(settings, f"sea_level_probability_point{i}").split("/")[-2]
        for i in [1, 2, 3]
    ]
    assert stations == ["Hoek van Holland", "IJmuiden", "Den Helder"]


@pytest.mark.parametrize("location", sorted(REFERENCE["Location"].unique()))
def test_water_level_against_hydranl(location):
    hrd = HRDatabase(DATABASE, scenario="WBI2017")
    result = ExceedanceFrequencyLine("h", model_uncertainty=False).calculate(
        hrd.create_location(hrd.get_settings(location))
    )

    reference = REFERENCE[REFERENCE["Location"] == location]
    h = [
        float(result.interpolate_exceedance_probability(1 / t)[0])
        for t in reference["ReturnPeriod"]
    ]
    assert h == pytest.approx(reference["h"].to_list(), abs=ATOL)
