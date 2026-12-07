from pathlib import Path

import numpy as np
import pandas as pd

from pydra_core import HRDatabase

DATA = Path(__file__).parent / "data" / "14_EASTERN_SCHELDT"


def test_wave_height_at_repaired_water_level_against_hydranl():
    """Hs of the loading models per point of the database grid, compared with Hydra-NL 2.9 (Zout, the intermediate
    output 'Belasting<r>.txt' of a Hs calculation, input file in 'waves'), for the wind directions 67.5 and 112.5.
    The waves are read from the wave table at the repaired water level and then repaired, as in Hydra-NL."""
    reference = pd.read_csv(DATA / "waves" / "hydranl_hs.csv")

    hrd = HRDatabase(DATA / "WBI2023_Oosterschelde_0221_v01.sqlite", scenario="WBI2017")
    loading = (
        hrd.create_location(hrd.get_settings("OS_3_kw07-00004"))
        .get_model()
        .get_loading()
    )

    for (r, k), points in reference.groupby(["r", "k"]):
        model = loading.model[(r, k)]
        assert model.input_variables == ["u", "m", "d", "p"]
        iu = np.searchsorted(model.u, points["u"])
        im = np.searchsorted(model.m, points["m"].round(4))
        idd = np.searchsorted(model.d, points["d"])
        np.testing.assert_allclose(model.u[iu], points["u"])
        np.testing.assert_allclose(model.m[im], points["m"])
        np.testing.assert_allclose(model.d[idd], points["d"])
        np.testing.assert_allclose(
            model.hs[iu, im, idd, 0],
            points["hs"],
            rtol=0.0,
            atol=0.003,
            err_msg=f"wind direction {r}, closing situation {k}",
        )
