from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pydra_core import ExceedanceFrequencyLine, HRDatabase
from pydra_core.location.model.statistics.stochastics import model_uncertainty
from pydra_core.location.model.statistics.stochastics.model_uncertainty import (
    ModelUncertainty,
)

DATA = Path(__file__).parent / "data"
ATOL = 0.02

# A database with only one wave period: the coast has only Tm-1,0, the Grevelingen only Tp. The frequency line of the
# missing wave period is compared with Hydra-NL 2.9 (input files in 'wave_period').
CASES = [
    (
        DATA
        / "12_COAST_CENTRAL"
        / "WBI2017_Hollandse_Kust_Midden_13-2_44-3_v04.sqlite",
        DATA / "12_COAST_CENTRAL" / "wave_period" / "hydranl_tp.csv",
    ),
    (
        DATA / "19_GREVELINGEN" / "WBI2017_Grevelingen_25-4_v02.sqlite",
        DATA / "19_GREVELINGEN" / "wave_period" / "hydranl_tspec.csv",
    ),
]


@pytest.mark.parametrize("database, reference", CASES)
def test_missing_wave_period_against_hydranl(database, reference):
    reference = pd.read_csv(reference)
    hrd = HRDatabase(database, scenario="WBI2017")
    location = hrd.create_location(hrd.get_settings(reference["Location"].iloc[0]))

    for (result_variable, monz), expected in reference.groupby(
        ["ResultVariable", "ModelUncertainty"]
    ):
        result = ExceedanceFrequencyLine(
            result_variable, model_uncertainty=monz
        ).calculate(location)
        values = result.interpolate_exceedance_probability(
            1 / expected["ReturnPeriod"].to_numpy()
        )
        assert values.tolist() == pytest.approx(
            expected["Value"].to_list(), abs=ATOL
        ), (result_variable, monz)

    assert location.get_settings().factor_tp_tspec == 1.1


def test_derived_wave_period_gets_model_uncertainty_and_correlation(monkeypatch):
    """With only Tp in the database, Tm-1,0 gets the model uncertainty of Tp and its correlation with Hs."""
    mu = pd.DataFrame(
        [[1, "hs", 0.96, 0.27], [1, "tp", 1.03, 0.13]],
        columns=["k", "rvid", "mean", "stdev"],
    )
    cu = pd.DataFrame([[1, "hs", "tp", 0.5]], columns=["k", "rvid", "rvid2", "rho"])
    database = SimpleNamespace(
        get_model_uncertainties=lambda settings: mu,
        get_correlation_uncertainties=lambda settings: cu,
    )
    monkeypatch.setattr(
        model_uncertainty.HRDReader,
        "from_settings",
        lambda settings: nullcontext(database),
    )
    settings = SimpleNamespace(
        model_uncertainty_water_level_steps=7,
        model_uncertainty_wave_height_steps=5,
        model_uncertainty_wave_period_steps=5,
    )

    monz = ModelUncertainty(settings)
    tspec = monz.model_uncertainties[1, "tspec"]
    assert (tspec.rvid, tspec.mu, tspec.sigma) == ("tspec", 1.03, 0.13)
    assert monz.get_correlation("hs", "tspec").rho == 0.5
    assert monz.get_correlation("tspec", "hs").rho == 0.5
