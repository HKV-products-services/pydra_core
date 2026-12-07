from pathlib import Path

import pandas as pd
import pytest

from pydra_core import HBN, HRDatabase, Profile

DATA = Path(__file__).parent / "data" / "14_EASTERN_SCHELDT"


@pytest.mark.parametrize("model_uncertainty", [False, True])
def test_hbn_against_hydranl(model_uncertainty):
    """HBN of the Eastern Scheldt compared with Hydra-NL 2.9 (Zout), calculated with the same statistics, a water
    level step of 0.1 m and repairs only along u (input files in 'crest_level'). The crest level is calculated on the
    wave table and interpolated along u and h to the grid points, as in Hydra-NL."""
    reference = pd.read_csv(DATA / "crest_level" / "hydranl_hbn.csv")
    reference = reference[reference["ModelUncertainty"] == model_uncertainty]

    hrd = HRDatabase(DATA / "WBI2023_Oosterschelde_0221_v01.sqlite", scenario="WBI2017")
    location = hrd.create_location(hrd.get_settings(reference["Location"].iloc[0]))
    location.set_profile(
        Profile("Profile", crest_level=10, orientation=80, cota_slope=3)
    )

    hbn = HBN(q_overtopping=0.01, model_uncertainty=model_uncertainty)
    hbn.set_verbose(False)
    values = hbn.calculate(location).interpolate_exceedance_probability(
        1 / reference["ReturnPeriod"].to_numpy()
    )
    assert values.tolist() == pytest.approx(reference["Value"].to_list(), abs=0.02)
