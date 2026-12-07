from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pydra_core import ExceedanceFrequencyLine, HRDatabase
from pydra_core.common.enum import WaterSystem
from pydra_core.location.settings.settings import Settings

# DEMO_HollandseKust is labelled coast north, but its locations lie in all three sub areas of the Dutch coast
DATA = Path(__file__).parent / "data" / "11_COAST_NORTH"
DATABASE = DATA / "DEMO_HollandseKust.sqlite"

# Hs without model uncertainty from Hydra-NL 2.9 (Rekenhart_Zout, input files in 'sub_area')
REFERENCE = pd.read_csv(DATA / "sub_area" / "hydranl_hs.csv")
ATOL = 0.03


@pytest.mark.parametrize(
    "watersystem, x, y, expected",
    [
        (WaterSystem.COAST_NORTH, 100000.0, 479999.0, WaterSystem.COAST_SOUTH),
        (WaterSystem.COAST_SOUTH, 100000.0, 480000.0, WaterSystem.COAST_CENTRAL),
        (WaterSystem.COAST_SOUTH, 100000.0, 540000.0, WaterSystem.COAST_CENTRAL),
        (WaterSystem.COAST_CENTRAL, 100000.0, 540001.0, WaterSystem.COAST_NORTH),
        (WaterSystem.WADDEN_SEA_EAST, 159999.0, 600000.0, WaterSystem.WADDEN_SEA_WEST),
        (WaterSystem.WADDEN_SEA_WEST, 160000.0, 600000.0, WaterSystem.WADDEN_SEA_EAST),
        (WaterSystem.IJSSEL_LAKE, 100000.0, 400000.0, WaterSystem.IJSSEL_LAKE),
    ],
)
def test_coastal_sub_area_boundaries(watersystem, x, y, expected):
    location = SimpleNamespace(watersystem=watersystem, x_coordinate=x, y_coordinate=y)
    assert Settings._Settings__determine_coastal_sub_area(location) is expected


@pytest.mark.parametrize(
    "location, watersystem, wind_speed, sigma_function",
    [
        (
            "HK_1_25-1_dk_00046",
            WaterSystem.COAST_SOUTH,
            "Hoek van Holland",
            "Kust_Zuid",
        ),
        ("HK_3_hd02-00005", WaterSystem.COAST_CENTRAL, "IJmuiden", "Kust_Midden"),
        ("HK_2_13-4_dk_00010", WaterSystem.COAST_NORTH, "De Kooy", "Kust_Noord"),
    ],
)
def test_settings_follow_the_sub_area(
    location, watersystem, wind_speed, sigma_function
):
    settings = HRDatabase(DATABASE, scenario="WBI2017").get_settings(location)
    assert settings.watersystem is watersystem
    assert settings.wind_speed_probability.startswith(
        f"WBI2017/Windsnelheid/{wind_speed}/"
    )
    assert sigma_function in settings.sigma_function


@pytest.mark.parametrize("location", sorted(REFERENCE["Location"].unique()))
def test_wave_height_against_hydranl(location):
    hrd = HRDatabase(DATABASE, scenario="WBI2017")
    result = ExceedanceFrequencyLine("hs", model_uncertainty=False).calculate(
        hrd.create_location(hrd.get_settings(location))
    )

    reference = REFERENCE[REFERENCE["Location"] == location]
    hs = [
        float(result.interpolate_exceedance_probability(1 / t)[0])
        for t in reference["ReturnPeriod"]
    ]
    assert hs == pytest.approx(reference["Hs"].to_list(), abs=ATOL)
