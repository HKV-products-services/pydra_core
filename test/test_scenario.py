"""
The choice of the scenario: 'HRDatabase' and 'Settings' take the scenario of the statistics and settings in
'calculation_settings.sqlite' (the enum 'Scenario' or its name; BOI2023 by default), an unknown name is an error, and
the Settings carry the scenario. 'get_settings', 'create_location' and a calculation of the whole database use the
scenario of the HRDatabase. The statistics files, the sea level points of the Western Scheldt, the closing function
and the prediction error of the Europoort barrier come from the scenario. 'BOI2023' is BOI2023_2035 of Hydra-NL 2.9.2
('tools/import_hydranl_statistics.py'). The scenario is not derived from the database; a creation date
('General.CreationDate') that does not fit the scenario gives a warning.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from pydra_core import HRDatabase, Scenario
from pydra_core.core.calculation import Calculation
from pydra_core.io.calculation_settings_reader import CalculationSettingsReader
from pydra_core.io.file_hydranl import FileHydraNL
from pydra_core.io.water_systems.hrdatabase_lower_river import HRDReaderLowerRiver
from pydra_core.location.settings.settings import (
    DEFAULT_SCENARIO,
    Settings,
    _creation_year,
)

DATA = Path(__file__).parent / "data"
DATABASE = DATA / "07_IJSSEL_LAKE" / "WBI2017_IJsselmeer_7-2_v02.sqlite"
RHINE_TIDAL = DATA / "03_RHINE_TIDAL" / "WBI2017_Benedenrijn_210_v04.sqlite"
MEUSE_TIDAL = DATA / "04_MEUSE_TIDAL" / "WBI2017_Benedenmaas_37-1_v03.sqlite"
WESTERN_SCHELDT = DATA / "15_WESTERN_SCHELDT" / "WBI2017_Westerschelde_30-4_v03.sqlite"

IJSSEL_DELTA_WBI2023 = (
    DATA / "05_IJSSEL_DELTA" / "WBI2023_IJsseldelta_206_v00_terBeoordeling.sqlite"
)
BOI2023_DATABASES = Path(__file__).parent.parent / "test_databases_BOI2023"

# Many tests use the WBI test databases with BOI2023 on purpose, which gives the creation date warning
pytestmark = pytest.mark.filterwarnings(
    "ignore:The database .* was created in:UserWarning"
)

# The WBI2017 database of the Marker lake has 12 wind directions; the BOI2023 statistics of Schiphol have 16 sectors,
# so it does not fit BOI2023 (the B2035 database of the Marker lake has 16 directions)
TEST_DATABASES = sorted(
    path
    for path in DATA.glob("[0-9][0-9]_*/*.sqlite")
    if path.name != "WBI2017_Markermeer_13-8_v02.sqlite"
)


@pytest.fixture(scope="module")
def hrd():
    return HRDatabase(str(DATABASE))


def test_the_scenarios():
    with CalculationSettingsReader() as database:
        assert database.get_scenarios() == ["BOI2023", "WBI2017"]


def test_boi2023_has_the_settings_of_wbi2017():
    with CalculationSettingsReader() as database:
        names = {}
        for scenario, water_system, name in database.con.execute(
            "SELECT Scenario, WaterSystem, SettingName FROM CalculationSettings"
        ):
            names.setdefault(scenario, set()).add((water_system, name))
    assert names["BOI2023"] == names["WBI2017"]


@pytest.mark.parametrize("database", TEST_DATABASES, ids=lambda path: path.parent.name)
def test_every_test_database_builds_a_boi2023_location(database):
    hrd = HRDatabase(str(database), scenario="BOI2023")
    location = hrd.create_location(hrd.get_location_names()[0])
    settings = location.get_settings()
    assert settings.scenario == "BOI2023"
    assert settings.wind_speed_probability.startswith("BOI2023/")
    model = location.get_model()
    statistics = model.get_statistics()
    for (direction, closing_situation), _ in model.get_loading().iter_models():
        assert np.isfinite(
            statistics.calculate_probability(direction, closing_situation)
        ).all()


def test_a_boi2023_location_has_its_own_statistics(hrd):
    location_name = hrd.get_location_names()[0]
    boi2023 = HRDatabase(str(DATABASE), scenario="BOI2023").create_location(
        location_name
    )
    wbi2017 = HRDatabase(str(DATABASE), scenario="WBI2017").create_location(
        location_name
    )
    assert boi2023.get_settings().lake_level_probability.startswith("BOI2023/Meerpeil/")
    assert not np.array_equal(
        boi2023.get_model().get_statistics().get_lake_level().epapeak,
        wbi2017.get_model().get_statistics().get_lake_level().epapeak,
    )


def test_boi2023_has_no_sea_level_shift_to_maasmond():
    with CalculationSettingsReader() as database:
        values = dict(
            database.con.execute(
                "SELECT WaterSystem, SettingValue FROM CalculationSettings WHERE Scenario = 'BOI2023' AND SettingName = 'sea_level_translation'"
            ).fetchall()
        )
    assert values == {3: "0.0", 4: "0.0", 17: "0.0", 22: "0.0"}


def test_the_scenario_enum_equals_the_scenarios_in_the_settings():
    with CalculationSettingsReader() as database:
        assert (
            sorted(scenario.value for scenario in Scenario) == database.get_scenarios()
        )


def test_the_default_scenario_is_boi2023(hrd):
    location_name = hrd.get_location_names()[0]
    assert DEFAULT_SCENARIO is Scenario.BOI2023
    assert hrd.scenario is Scenario.BOI2023
    settings = hrd.get_settings(location_name)
    assert settings.scenario is Scenario.BOI2023
    assert settings.lake_level_probability.startswith("BOI2023/")
    location = hrd.create_location(location_name)
    assert location.get_settings().scenario is Scenario.BOI2023
    assert location.get_settings().wind_speed_probability.startswith("BOI2023/")
    settings = Settings(location_name, str(DATABASE))
    assert settings.scenario is Scenario.BOI2023


def test_wbi2017_gives_the_wbi2017_statistics(hrd):
    location_name = hrd.get_location_names()[0]
    hrd = HRDatabase(str(DATABASE), scenario=Scenario.WBI2017)
    settings = hrd.get_settings(location_name)
    assert settings.lake_level_probability.startswith("WBI2017/")
    location = hrd.create_location(location_name)
    assert location.get_settings().wind_speed_probability.startswith("WBI2017/")
    settings = Settings(location_name, str(DATABASE), "WBI2017")
    assert settings.lake_level_probability.startswith("WBI2017/")


@pytest.mark.parametrize("scenario", list(Scenario), ids=str)
def test_a_name_and_the_enum_give_the_same_settings(hrd, scenario):
    location_name = hrd.get_location_names()[0]
    by_name = vars(
        HRDatabase(str(DATABASE), scenario=scenario.value).get_settings(location_name)
    )
    by_enum = vars(
        HRDatabase(str(DATABASE), scenario=scenario).get_settings(location_name)
    )
    assert by_name["scenario"] is by_enum["scenario"] is scenario
    assert by_name == by_enum
    assert str(scenario) == f"{scenario}" == scenario.value == scenario


class _Scenarios(Calculation):
    """A calculation that returns the scenario of each location."""

    def __init__(self):
        pass

    def calculate_location(self, location):
        return location.get_settings().scenario


def test_the_scenario_of_the_database_is_passed_on_to_its_locations():
    hrd = HRDatabase(str(DATABASE), scenario="WBI2017")
    location_name = hrd.get_location_names()[0]
    assert hrd.scenario is Scenario.WBI2017
    assert hrd.get_settings(location_name).scenario is Scenario.WBI2017
    assert (
        hrd.create_location(location_name).get_settings().scenario is Scenario.WBI2017
    )
    # A calculation of all locations of the database
    assert _Scenarios().calculate(hrd) == {location_name: Scenario.WBI2017}


def test_an_unknown_scenario_is_an_error(hrd):
    with pytest.raises(
        ValueError,
        match=r"Unknown scenario 'BOI2023_2035', choose one of \['WBI2017', 'BOI2023'\]",
    ):
        HRDatabase(str(DATABASE), scenario="BOI2023_2035")
    with pytest.raises(ValueError, match="Unknown scenario 'wbi2017'"):
        Settings(hrd.get_location_names()[0], str(DATABASE), "wbi2017")
    with pytest.raises(ValueError, match="Unknown scenario"):
        Scenario("BOI2023_2035")


def test_every_setting_is_unique_per_scenario():
    with CalculationSettingsReader() as database:
        duplicates = database.con.execute(
            "SELECT Scenario, WaterSystem, SettingName FROM CalculationSettings GROUP BY Scenario, WaterSystem, SettingName HAVING COUNT(*) > 1"
        ).fetchall()
    assert duplicates == []


def test_every_file_in_the_settings_exists_with_and_without_statistical_uncertainty():
    statistics = FileHydraNL.PACKAGE_PATH
    with CalculationSettingsReader() as database:
        paths = list(
            database.con.execute(
                "SELECT Scenario, SettingValue FROM CalculationSettings WHERE SettingValue LIKE '%/%'"
            )
        )
        for table in [
            "CoastSubSystems",
            "WaddenSeaSubSystems",
            "WesternScheldtSubSystems",
        ]:
            for scenario, *points in database.con.execute(
                f"SELECT Scenario, Point1, Point2, Point3 FROM {table}"
            ):
                paths += [(scenario, point) for point in points]
    missing = [
        variant
        for _, path in paths
        for variant in {path, path.replace("_metOnzHeid", "")}
        if not (statistics / variant).is_file()
    ]
    assert paths and not missing
    assert all(path.startswith(f"{scenario}/") for scenario, path in paths)


@pytest.mark.parametrize(
    ("scenario", "points"),
    [
        (
            "WBI2017",
            [
                "WBI2017/Zeewaterstand/Vlissingen/CondPovVlissingen_12u_zichtjaar2017_metOnzHeid.txt",
                "WBI2017/Zeewaterstand/Hansweert/CondPovHansweert_12u_zichtjaar2017_metOnzHeid.txt",
                "WBI2017/Zeewaterstand/Vlissingen virtueel/CondPovVlissingen-Additional_12u_zichtjaar2017_metOnzHeid.txt",
            ],
        ),
        (
            "BOI2023",
            [
                "BOI2023/Zeewaterstand/Vlissingen/Ovkanszee_12r_Vlissingen_BOI2023_2035_metOnzHeid.txt",
                "BOI2023/Zeewaterstand/Hansweert/Ovkanszee_12r_Hansweert_BOI2023_2035_metOnzHeid.txt",
                "BOI2023/Zeewaterstand/Vlissingen virtueel/Ovkanszee_12r_Vlissingen-virt_BOI2023_2035_metOnzHeid.txt",
            ],
        ),
    ],
)
def test_the_western_scheldt_takes_the_sea_level_points_of_the_scenario(
    scenario, points
):
    hrd = HRDatabase(str(WESTERN_SCHELDT), scenario=scenario)
    settings = hrd.get_settings(hrd.get_location_names()[0])
    assert [
        settings.sea_level_probability_point1,
        settings.sea_level_probability_point2,
        settings.sea_level_probability_point3,
    ] == points


def test_every_scenario_has_the_europoort_barrier_in_every_zone():
    import fiona

    with fiona.open(
        Path(FileHydraNL.PACKAGE_PATH).parent / "settings" / "lower_river_settings.shp"
    ) as shp:
        zones = {feature["properties"]["number"] for feature in shp}
    # WBI2017: the values that were in 'lower_river_settings.dbf'; BOI2023: MU, SIGMA and ALFA of 'BerParInfoZoet.ini'
    # of Hydra-NL 2.9.2, zone 8 is the seaward side of the barriers
    expected = {
        "WBI2017": {8: (0.5, 0.001, 0.0)}
        | {zone: (-0.09, 0.18, 0.01) for zone in range(9, 14)},
        "BOI2023": {8: (0.5, 0.001, 0.0)}
        | {zone: (-0.05, 0.13, 0.01) for zone in range(9, 14)},
    }
    with CalculationSettingsReader() as database:
        for scenario in database.get_scenarios():
            for zone in zones:
                assert (
                    tuple(database.get_europoort_barrier_zone(zone, scenario).values())
                    == expected[scenario][zone]
                )
        with pytest.raises(
            ValueError, match="No Europoort barrier settings for zone 1"
        ):
            database.get_europoort_barrier_zone(1, "WBI2017")


@pytest.mark.parametrize(
    ("database", "scenario", "closing_function"),
    [
        (
            RHINE_TIDAL,
            "WBI2017",
            "WBI2017/Sluitpeilen/Sluitfunctie Europoortkering Rijn 2017.csv",
        ),
        (
            MEUSE_TIDAL,
            "WBI2017",
            "WBI2017/Sluitpeilen/Sluitfunctie Europoortkering Maas 2017.csv",
        ),
        (
            RHINE_TIDAL,
            "BOI2023",
            "BOI2023/Sluitpeilen/Sluitfunctie_EPK_Rijn_BOI2023.csv",
        ),
        (
            MEUSE_TIDAL,
            "BOI2023",
            "BOI2023/Sluitpeilen/Sluitfunctie_EPK_Maas_BOI2023.csv",
        ),
    ],
)
def test_the_closing_function_of_the_europoort_barrier_comes_from_the_scenario(
    database, scenario, closing_function
):
    hrd = HRDatabase(str(database), scenario=scenario)
    settings = hrd.get_settings(hrd.get_location_names()[0])
    assert settings.europoort_barrier_closing_function == closing_function

    # The database has no closing function of its own, so the closing function of the scenario is used
    with HRDReaderLowerRiver(str(database)) as reader:
        table = reader.get_closing_levels_table_europoort(closing_function)
        assert list(table.columns[:4]) == ["r", "q", "u", "m"] and len(table) > 0
        with pytest.raises(ValueError, match="No closing levels for water system"):
            reader.get_closing_levels_table_europoort(None)


@pytest.mark.parametrize(
    "creation_date, year",
    [
        ("2017-06-28 20:45", 2017),
        ("06-07-2020 14:23:52", 2020),
        ("20-11-2020 11:38:4", 2020),
        ("2026-09-24", 2026),
        ("", None),
        ("unknown", None),
        ("28/06/2017", None),
        (None, None),
    ],
)
def test_the_year_of_the_creation_date(creation_date, year):
    assert _creation_year(creation_date) == year


@pytest.mark.parametrize(
    "database", [DATABASE, IJSSEL_DELTA_WBI2023], ids=lambda path: path.parent.name
)
def test_a_wbi_database_with_wbi2017_gives_no_warning(database):
    hrd = HRDatabase(str(database), scenario="WBI2017")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hrd.get_settings(hrd.get_location_names()[0])


@pytest.mark.parametrize(
    "database", [DATABASE, IJSSEL_DELTA_WBI2023], ids=lambda path: path.parent.name
)
def test_a_wbi_database_with_boi2023_gives_a_warning(database):
    hrd = HRDatabase(str(database), scenario="BOI2023")
    with pytest.warns(
        UserWarning, match="probably a WBI2017 database, but the scenario is 'BOI2023'"
    ):
        hrd.get_settings(hrd.get_location_names()[0])


@pytest.mark.skipif(not BOI2023_DATABASES.exists(), reason="no BOI2023 test databases")
def test_a_boi2023_database_with_wbi2017_gives_a_warning():
    database = next(BOI2023_DATABASES.glob("07_IJSSEL_LAKE/B2035_*.sqlite"))
    location = HRDatabase(str(database)).get_location_names()[0]
    with pytest.warns(
        UserWarning, match="probably a BOI2023 database, but the scenario is 'WBI2017'"
    ):
        HRDatabase(str(database), scenario="WBI2017").get_settings(location)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        HRDatabase(str(database), scenario="BOI2023").get_settings(location)
