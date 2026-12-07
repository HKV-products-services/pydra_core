from pathlib import Path

import numpy as np
import pytest

from pydra_core import ExceedanceFrequencyLine, HRDatabase
from pydra_core.common.enum import WaterSystem
from pydra_core.location.settings.settings import Settings

DATA = Path(__file__).parent / "data"
CASES = [
    (
        DATA / "03_RHINE_TIDAL" / "WBI2017_Benedenrijn_210_v04.sqlite",
        "vk0210-0002_9_HI_km0018",
    ),
    (
        DATA / "04_MEUSE_TIDAL" / "WBI2017_Benedenmaas_37-1_v03.sqlite",
        "MA_1_37-1_dk_00015",
    ),
]
RETURN_PERIODS = np.array([10, 100, 1000, 10000, 100000])


def water_level(settings: Settings) -> tuple:
    hrd = HRDatabase(settings.database_path, scenario="WBI2017")
    location = hrd.create_location(settings)
    efl = ExceedanceFrequencyLine("h", model_uncertainty=False)
    result = efl.calculate(location)
    return location, result.interpolate_exceedance_probability(1 / RETURN_PERIODS)


@pytest.mark.parametrize("database, name", CASES)
def test_sea_level_translation_setting(database, name):
    settings = HRDatabase(database, scenario="WBI2017").get_settings(name)
    assert settings.watersystem in [WaterSystem.RHINE_TIDAL, WaterSystem.MEUSE_TIDAL]

    # The shift from Hoek van Holland to Maasmond is 0.02 m for WBI2017
    assert settings.sea_level_translation == 0.02

    location, _ = water_level(settings)
    sea_level = location.get_model().get_statistics().sea_level
    assert sea_level.translation_m == 0.02 - settings.sea_level_rise


@pytest.mark.parametrize("database, name", CASES)
def test_sea_level_translation_effect(database, name):
    settings = HRDatabase(database, scenario="WBI2017").get_settings(name)
    _, h_default = water_level(settings)

    # Without the shift, the water level changes slightly, as the shift only enters the wind-sea level correlation
    settings.sea_level_translation = 0.0
    location, h_zero = water_level(settings)
    assert (
        location.get_model().get_statistics().sea_level.translation_m
        == -settings.sea_level_rise
    )
    assert np.abs(h_zero - h_default).max() > 0.0
    np.testing.assert_allclose(h_zero, h_default, rtol=0, atol=1e-4)
