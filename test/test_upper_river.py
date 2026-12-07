import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from pydra_core import ExceedanceFrequencyLine, HRDatabase

DATABASE = (
    Path(__file__).parent
    / "data"
    / "01_RHINE_NON_TIDAL"
    / "WBI2017_Bovenrijn_213_v04.sqlite"
)
LOCATION = "vk0213_0002_1_WA_hm0149"
RETURN_PERIODS = np.array([10, 100, 1000, 10000, 100000])


@pytest.fixture(scope="module")
def database_without_waves(tmp_path_factory):
    """
    Copy of the upper Rhine database without the wave variables (Hs, Tp, Tm-1,0 and wave direction).
    """
    path = tmp_path_factory.mktemp("upper_river") / "Bovenrijn_without_waves.sqlite"
    shutil.copy(DATABASE, path)
    with sqlite3.connect(path) as con:
        columns = [
            row[0]
            for row in con.execute(
                "SELECT HRDResultColumnId FROM HRDResultVariables WHERE ResultVariableId <> 1"
            )
        ]
        assert len(columns) == 4
        ids = ", ".join(str(c) for c in columns)
        for table in [
            "HydroDynamicResultData",
            "UncertaintyModelFactor",
            "HRDResultVariables",
        ]:
            con.execute(f"DELETE FROM {table} WHERE HRDResultColumnId IN ({ids})")
    con.close()
    return path


def water_level(path: Path, model_uncertainty: bool) -> tuple:
    hrd = HRDatabase(path, scenario="WBI2017")
    location = hrd.create_location(hrd.get_settings(LOCATION))
    efl = ExceedanceFrequencyLine("h", model_uncertainty=model_uncertainty)
    result = efl.calculate(location)
    return location, result.interpolate_exceedance_probability(1 / RETURN_PERIODS)


@pytest.mark.parametrize("model_uncertainty", [False, True])
def test_water_level_without_waves(database_without_waves, model_uncertainty):
    location, h_without_waves = water_level(database_without_waves, model_uncertainty)
    _, h_full = water_level(DATABASE, model_uncertainty)

    # The loading only has the water level
    for _, model in location.get_model().get_loading().iter_models():
        assert model.result_variables == ["h"]

    # The water level is the same as with the full database
    np.testing.assert_allclose(h_without_waves, h_full, rtol=0, atol=1e-12)
