import numpy as np

from pathlib import Path
from pydra_core import HRDatabase


DATA = Path(__file__).parent / "data"
DATABASE = DATA / "08_MARKER_LAKE" / "WBI2017_Markermeer_13-8_v02.sqlite"
DATABASE_IJSSEL_DELTA = (
    DATA / "05_IJSSEL_DELTA" / "WBI2023_IJsseldelta_206_v00_terBeoordeling.sqlite"
)


def read_loading(database=DATABASE, location="MM_2_13-8_dk_01397"):
    hrd = HRDatabase(database, scenario="WBI2017")
    loc = hrd.create_location(hrd.get_settings(location))
    return loc.get_model().get_loading()


def read_loading_ijssel_delta():
    return read_loading(DATABASE_IJSSEL_DELTA, "vk0206_000_IJ_hm000")


def value_at(model, variable, **coordinates):
    index = tuple(
        int(np.argmin(np.abs(np.asarray(getattr(model, iv)) - coordinates[iv])))
        for iv in model.input_variables
    )
    return float(np.asarray(getattr(model, variable))[index])


def is_non_decreasing(arr, axis):
    return bool((np.diff(arr, axis=axis) >= 0.0).all())


def test_repair_reading_keeps_raw_wave_period():
    # Wind from 330 degrees: at the lowest lake level the wave period decreases at the highest wind speeds
    model = read_loading().model[(330.0, 1)]
    iu = model.input_variables.index("u")
    ia = model.input_variables.index("a")
    tspec = np.take(model.tspec, 0, axis=ia)

    # The raw wave period is not raised to its running maximum along the wind speed (3.44 s before)
    assert model.u[-1] == 42.0
    assert np.isclose(tspec[-1], 0.36, atol=0.01)
    assert not is_non_decreasing(model.tspec, iu)

    # The water level is still repaired while reading, as in Hydra-NL
    assert is_non_decreasing(model.h, iu)


def test_repair_explicit_wave_period():
    # An explicitly requested repair of the wave period (e.g. for its frequency line) is unchanged
    loading = read_loading()
    loading.repair_loadingmodels("tspec")
    model = loading.model[(330.0, 1)]
    assert is_non_decreasing(model.tspec, model.input_variables.index("u"))
    assert np.isclose(
        np.take(model.tspec, 0, axis=model.input_variables.index("a"))[-1],
        3.44,
        atol=0.01,
    )


def test_repair_reading_ijssel_delta_keeps_raw_waves():
    # IJssel delta, wind from 22.5 degrees: the raw wave period decreases with the discharge
    model = read_loading_ijssel_delta().model[(22.5, 1)]
    iq = model.input_variables.index("q")

    # Not raised to its running maximum along the discharge (3.165 s before)
    assert np.isclose(
        value_at(model, "tspec", u=47.0, q=500.0, a=2.2), 3.062, atol=0.001
    )
    assert not is_non_decreasing(model.tspec, iq)

    # The water level is still repaired while reading, as in Hydra-NL
    for iv in ["u", "q", "a"]:
        assert is_non_decreasing(model.h, model.input_variables.index(iv))


def test_repair_explicit_ijssel_delta():
    # An explicitly requested repair of the wave period is unchanged
    loading = read_loading_ijssel_delta()
    loading.repair_loadingmodels("tspec")
    model = loading.model[(22.5, 1)]
    assert is_non_decreasing(model.tspec, model.input_variables.index("q"))
    assert np.isclose(
        value_at(model, "tspec", u=47.0, q=500.0, a=2.2), 3.165, atol=0.001
    )


if __name__ == "__main__":
    test_repair_reading_keeps_raw_wave_period()
    test_repair_explicit_wave_period()
    test_repair_reading_ijssel_delta_keeps_raw_waves()
    test_repair_explicit_ijssel_delta()
