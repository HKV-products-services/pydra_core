import numpy as np
import pandas as pd
import pytest

from pathlib import Path
from pydra_core import HRDatabase, Profile, HBN


DATA = Path(__file__).parent / "data" / "07_IJSSEL_LAKE"

# Foreshores that the Dam and Foreshore module rejects, with its message
REJECTED_FORESHORES = [
    ([-20, -10, 0], [-4.0, -0.3, -0.3], "exceeds 1:10"),
    ([-10, -30, 0], [-4.0, -2.0, 0.0], "x-values not increasing"),
    ([-200, -100, 0], [-3.0, -5.0, -2.0], "bottom below toe"),
]


def profile_with_foreshore(foreshore_x, foreshore_y, orientation=270):
    prof = Profile("Profile", orientation=orientation)
    prof.set_foreshore_geometry(foreshore_x, foreshore_y)
    prof.set_dike_geometry([0, 24], [foreshore_y[-1], 8.0])
    prof.set_dike_crest_level(8.0)
    return prof


def test_foreshore_min_step_size_wave_height():
    # A short foreshore of 1:10 up to the toe, on which the waves break
    prof = Profile("Profile", orientation=20)
    prof.set_foreshore_geometry([-60, -20, 0], [-5.0, -2.0, 0.0])
    prof.set_dike_geometry([0, 6, 9, 18], [0.0, 3.0, 3.05, 6.0])
    prof.set_dike_crest_level(5.0)

    # Wave height at the toe with the minimum step size of Hydra-NL (0.5 m); 1.178 m with 1.0 m
    _, hs, _, _ = prof.transform_wave_conditions(1.0, 1.5, 6.0, 20.0)
    assert np.isclose(hs, 1.214, atol=0.001)


def test_foreshore_min_step_size_hbn_hydranl():
    # Location and profile with a foreshore, as calculated with Hydra-NL 2.9 ('foreshore/invoer.hyd')
    hrd = HRDatabase(DATA / "WBI2017_IJsselmeer_7-2_v02.sqlite", scenario="WBI2017")
    loc = hrd.create_location(hrd.get_settings("YM_2_7-2_dk_00669"))
    loc.set_profile(Profile.from_prfl(str(DATA / "foreshore" / "profile.prfl")))

    # Crest level for q = 10 l/s/m without model uncertainty
    hbn = HBN(q_overtopping=0.01, model_uncertainty=False)
    hbn.set_verbose(False)
    res = hbn.calculate(loc)

    # Compare with Hydra-NL
    ref = pd.read_csv(DATA / "foreshore" / "hbn_hydranl.csv")
    deviation = (
        res.interpolate_exceedance_probability(1 / ref["ReturnPeriod"].to_numpy())
        - ref["HBN"].to_numpy()
    )

    # With a minimum step size of 1.0 m the crest level is systematically too low (mean -0.061 m, max 0.085 m).
    # The remaining deviation of a few centimetres is not caused by the step size.
    assert abs(deviation.mean()) <= 0.02
    assert np.abs(deviation).max() <= 0.06


@pytest.mark.parametrize("foreshore_x, foreshore_y, message", REJECTED_FORESHORES)
def test_foreshore_rejected_wave_conditions(foreshore_x, foreshore_y, message):
    # A foreshore that the Dam and Foreshore module rejects stops the calculation
    prof = profile_with_foreshore(foreshore_x, foreshore_y)
    with pytest.raises(ValueError, match=message):
        prof.transform_wave_conditions(1.0, 1.5, 5.0, 270.0)


def test_foreshore_rejected_hbn():
    # Before, the crest level was calculated silently as if there were no foreshore
    hrd = HRDatabase(DATA / "WBI2017_IJsselmeer_7-2_v02.sqlite", scenario="WBI2017")
    loc = hrd.create_location(hrd.get_settings("YM_2_7-2_dk_00669"))
    foreshore_x, foreshore_y, message = REJECTED_FORESHORES[0]
    loc.set_profile(profile_with_foreshore(foreshore_x, foreshore_y))

    hbn = HBN(q_overtopping=0.01, model_uncertainty=False)
    hbn.set_verbose(False)
    with pytest.raises(ValueError, match=message):
        hbn.calculate(loc)


def test_foreshore_without_waves_unchanged():
    # Without waves there is nothing to transform; the DLL returns an error code, which is not an error here
    prof = profile_with_foreshore([-48, -5, 0], [-4.0, 0.3, 0.3])
    h, hs, tspec, wdir = prof.transform_wave_conditions(
        [1.0, 2.0], [0.0, 0.0], [5.0, 0.0], [270.0, 270.0]
    )
    np.testing.assert_array_equal(h, [1.0, 2.0])
    np.testing.assert_array_equal(hs, [0.0, 0.0])


if __name__ == "__main__":
    test_foreshore_min_step_size_wave_height()
    test_foreshore_min_step_size_hbn_hydranl()
    for case in REJECTED_FORESHORES:
        test_foreshore_rejected_wave_conditions(*case)
    test_foreshore_rejected_hbn()
    test_foreshore_without_waves_unchanged()
