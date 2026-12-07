import numbers
import sqlite3
import warnings

from pathlib import Path
from shapely.geometry import Point, shape

from ...common.common import CommonFunctions
from ...common.enum import Scenario, WaterSystem
from ...io.calculation_settings_reader import CalculationSettingsReader


DEFAULT_SCENARIO = Scenario.BOI2023

# Databases created from this year on are probably BOI2023 databases (B2035), older ones WBI databases. The creation
# date is only a hint: it is not tied to the statistics, so it does not choose the scenario.
BOI_CREATION_YEAR = 2022


def _creation_year(creation_date: str | None) -> int | None:
    """
    Return the year of 'General.CreationDate'.

    The databases use 'YYYY-MM-DD HH:MM' as well as 'DD-MM-YYYY HH:MM:SS' (sometimes cut off).

    Parameters
    ----------
    creation_date : str | None
        The creation date of the database

    Returns
    -------
    int | None
        The year, None if the date cannot be read
    """
    if not isinstance(creation_date, str):
        return None
    parts = creation_date.strip().split(" ")[0].split("-")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        return None
    if len(parts[0]) == 4:
        return int(parts[0])
    if len(parts[2]) == 4:
        return int(parts[2])
    return None


def _check_scenario_against_creation_date(scenario: Scenario, creation_date: str | None, database_path: str) -> None:
    """
    Warn if the creation date of the database does not fit the scenario.

    Parameters
    ----------
    scenario : Scenario
        The chosen scenario
    creation_date : str | None
        The creation date of the database ('General.CreationDate')
    database_path : str
        Path to the database, for the message
    """
    year = _creation_year(creation_date)
    if year is None:
        return
    if scenario == Scenario.WBI2017 and year >= BOI_CREATION_YEAR:
        expected = Scenario.BOI2023
    elif scenario == Scenario.BOI2023 and year < BOI_CREATION_YEAR:
        expected = Scenario.WBI2017
    else:
        return
    warnings.warn(
        f"The database '{Path(database_path).name}' was created in {year}, so it is probably a {expected} database, but the scenario is '{scenario}'. Check the scenario.",
        UserWarning,
        stacklevel=3,
    )


class Settings:
    # Non Hydra-NL related
    watersystem = None
    scenario = None  # The set of statistics and settings in 'calculation_settings.sqlite' (Scenario)

    # Hydra-NL settings (Hydra-NL naming convention in comments)
    # Location-specific settings
    location = None  # LOCATIE
    x_coordinate = None  # XCOORDINAAT
    y_coordinate = None  # YCOORDINAAT
    region = None  # REGIO
    river = None  # RIVIER
    sea = None  # ZEE
    lake = None  # MEER

    # Block duration
    block_duration = None  # BLOKDUUR
    periods_block_duration = None  # NPERIODENWHJ

    # Wind speed
    u_repair = None  # REPAREER_U
    u_max = None  # UMAX
    u_step = None  # USTAP

    # Discharge
    q_repair = None  # REPAREER_Q
    q_min = None  # QMIN
    q_max = None  # QMAX
    q_step = None  # QSTAP
    q_limit = None  # QAFTOP

    # Sea level
    m_repair = None  # REPAREER_M
    m_min = None  # MMIN
    m_max = None  # MMAX
    m_step = None  # MSTAP
    sea_level_rise = None  # ZWS_STIJGING

    # Lake level
    a_repair = None  # REPAREER_A
    a_min = None  # MMIN
    a_max = None  # MMAX
    a_step = None  # MSTAP
    a_limit = None  # MAFTOP
    lake_level_rise = None  # MEERPEIL_STIJGING

    # Europoort
    europoort_barrier = None  # KERING
    europoort_barrier_distribution = None  # VERDELING
    europoort_barrier_mu = None  # MU
    europoort_barrier_sigma = None  # SIGMA
    europoort_barrier_alfa = None  # ALFA
    europoort_barrier_closing_function = None  # Closing function of the barrier, used when the database has none

    # Wave form (discharge (q) and lake level (a))
    base_duration = None  # BASISDUUR
    periods_base_duration = None  # NGEGEVENSBLOK
    waveshape_pw = None  # PW
    waveshape_time_step = None  # DISCRSTAPAFVMP
    top_duration_q = None  # TDQNM
    ifh_q = None  # IFHQ
    ifb_q = None  # IFBQ
    top_duration_a = None  # TDMNM
    ifh_a = None  # IFHM
    ifb_a = None  # IFBM

    # Lakes
    transition_lake_wave_shape = None  # VERSCHUIVING
    sigma_aq = None  # SIGMA_MQ

    # Lower riviers (and VZM)
    transitional_wind = None  # TRANSWIND
    fu = None  # FU
    sea_level_translation = None  # Sea level shift from Hoek van Holland to Maasmond: 0.02 m in WBI2017 and OI2014, 0 in BOI2023

    # IJssel-Vechtdelta
    failure_probability_ramspol = None  # FAALKANSKERING

    # Model uncertainty
    model_uncertainty_water_level_steps = None  # WS_ONZ_AANTAL
    model_uncertainty_wave_height_steps = None  # GH_ONZ_AANTAL
    model_uncertainty_wave_period_steps = None  # GP_ONZ_AANTAL

    # Factor Tp / Tm-1,0 for a database with only one wave period
    factor_tp_tspec = None  # FACTOR_TP_TM

    # File paths
    # Database
    database_path = None  # DBRVW

    # Wind
    wind_direction_probability = None  # KANSRNM
    wind_speed_probability = None  # OVKANSU

    # Discharge
    discharge_probability = None  # OVKANSQ

    # Lake level
    lake_level_probability = None  # OVKANSM

    # Barrier Eastern Scheldt
    barrier_scenario_probability = None  # KANSENFAALSCENARIO
    barrier_closing_probability = None  # KANSSLUITINGEN

    # Phase difference between storm surge and tide
    phase_surge_tide_probability = None  # KANSENFASEVERSCHIL

    # Sea level
    sea_level_probability = None  # OVKANSM
    sea_level_probability_point1 = None  # OVKANSM_HOEKPUNT1
    sea_level_probability_point2 = None  # OVKANSM_HOEKPUNT2
    sea_level_probability_point3 = None  # OVKANSM_HOEKPUNT3

    # Sigma function
    sigma_function = None  # SIGMAFUNCTIE

    # Storm surge duration
    storm_surge_duration_probability = None  # KANSENSTORMDUUR

    # Wind-Sea level probability (for lower rivers/VZM)
    wind_sea_level_probability = None  # PWINDWESTNM

    def __init__(self, hrdlocation: str, database_path: str, scenario: Scenario | str = DEFAULT_SCENARIO):
        """
        Init a Settings object for a location and database

        Parameters
        ----------
        hrdlocation : str
            The HRDLocation
        database_path : str
            Path to the database
        scenario : Scenario | str, optional
            The scenario of the statistics and settings, a Scenario or its name (e.g. 'WBI2017'); BOI2023 by default. A
            UserWarning follows if the creation date of the database does not fit the scenario (only a hint).
        """
        # An unknown scenario would give a Settings without statistics, so it is an error (ValueError)
        scenario = Scenario(scenario)

        # Save info
        self.location = hrdlocation
        self.database_path = database_path
        self.scenario = scenario

        # Obtain the x, y coordinates and the water system
        con = sqlite3.connect(database_path)
        self.x_coordinate = int(con.execute(f"SELECT XCoordinate FROM HRDLocations WHERE Name = '{hrdlocation}'").fetchone()[0])
        self.y_coordinate = int(con.execute(f"SELECT YCoordinate FROM HRDLocations WHERE Name = '{hrdlocation}'").fetchone()[0])
        self.watersystem = WaterSystem(con.execute("SELECT GeneralId FROM General").fetchone()[0])
        try:
            creation_date = con.execute("SELECT CreationDate FROM General").fetchone()[0]
        except sqlite3.OperationalError:
            creation_date = None
        con.close()
        _check_scenario_against_creation_date(scenario, creation_date, database_path)

        # Watersystem specific settings
        if CommonFunctions.is_lower_rivier(self.watersystem):
            self.__determine_lower_river_settings()

        # Location specific settings
        if CommonFunctions.is_coast(self.watersystem):
            self.__determine_sea_level_statistics_points()

        # Obtain and set settings
        with CalculationSettingsReader() as database:
            settings = database.get_settings(self.watersystem, self.scenario.value)

        # Loop through settings
        for _, row in settings.iterrows():
            # Lowercase
            key = row["SettingName"]
            if isinstance(key, str):
                key = key.lower()

            # Set settings
            if hasattr(self, key):
                setattr(self, key, row["SettingValue"])
            else:
                raise ValueError(f"[ERROR] Key '{key}' not defined in Settings.")

        # A coastal database can cover more than one sub area, while its label holds only one. The wind
        # statistics and the sigma function of the sub area of the location itself are used.
        sub_area = self.__determine_coastal_sub_area()
        if sub_area is not self.watersystem:
            self.watersystem = sub_area
            with CalculationSettingsReader() as database:
                settings = database.get_settings(self.watersystem, self.scenario.value)
            for _, row in settings.iterrows():
                key = row["SettingName"]
                if isinstance(key, str) and key.lower() in ["wind_speed_probability", "sigma_function"]:
                    setattr(self, key.lower(), row["SettingValue"])

        # Collect all settings with statistical uncertainty (with '_metOnzHeid')
        self.__vars_with_statistical_uncertainty = {}
        for variable in [var for var in dir(self) if not callable(getattr(self, var)) and not var.startswith("__")]:
            value = getattr(self, variable)
            if "_metOnzHeid" in str(value):
                self.__vars_with_statistical_uncertainty[variable] = value

    def include_statistical_uncertainty(self, include: bool):
        """
        Include statistical uncertainty.
        By default statistical uncertainty is included.

        Parameters
        ----------
        include : bool
            Whether to include statistical uncertainty
        """
        # Loop through all variables with statistical uncertainty
        for setting in self.__vars_with_statistical_uncertainty.keys():
            value = self.__vars_with_statistical_uncertainty[setting]
            setattr(self, setting, value if include else value.replace("_metOnzHeid", ""))

    def __determine_coastal_sub_area(self) -> WaterSystem:
        """
        Determine the sub area of the Dutch coast or the Wadden Sea in which
        the location lies. Other water systems are returned unchanged.

        Returns
        -------
        WaterSystem
            The water system of the sub area
        """
        # Dutch coast: south below y = 480000, north above y = 540000, central in between
        if self.watersystem in [WaterSystem.COAST_NORTH, WaterSystem.COAST_CENTRAL, WaterSystem.COAST_SOUTH]:
            if self.y_coordinate < 480000.0:
                return WaterSystem.COAST_SOUTH
            return WaterSystem.COAST_NORTH if self.y_coordinate > 540000.0 else WaterSystem.COAST_CENTRAL

        # Wadden Sea: west below x = 160000, east otherwise
        if self.watersystem in [WaterSystem.WADDEN_SEA_EAST, WaterSystem.WADDEN_SEA_WEST]:
            return WaterSystem.WADDEN_SEA_WEST if self.x_coordinate < 160000.0 else WaterSystem.WADDEN_SEA_EAST

        return self.watersystem

    def __determine_sea_level_statistics_points(self):
        """
        The sea level statistics along the coast, Wadden Sea and Western
        Scheldt are based on triangulation interpolation. This function
        determines which stations should be used for this interpolation.
        """
        # Coast
        if self.watersystem in [
            WaterSystem.COAST_SOUTH,
            WaterSystem.COAST_CENTRAL,
            WaterSystem.COAST_NORTH,
        ]:
            # Obtain table
            with CalculationSettingsReader() as database:
                refpoints = database.get_sea_level_statistic_points(self.watersystem)
                subsystems = database.get_sea_level_sub_systems(self.watersystem, self.scenario.value)

            # Determine the subregion
            if CommonFunctions.position_from_line(
                "north",
                (self.x_coordinate, self.y_coordinate),
                [refpoints.loc["Den Oever"].values, refpoints.loc["Den Helder"].values],
            ):
                subregion = 1
            # The boundary between subregions 2 and 3 is the line through IJmuiden and IJmuiden virtueel
            elif CommonFunctions.position_from_line(
                "north",
                (self.x_coordinate, self.y_coordinate),
                [refpoints.loc["IJmuiden"].values, refpoints.loc["IJmuiden virtueel"].values],
            ):
                subregion = 2
            elif self.y_coordinate > refpoints.loc["Hoek van Holland"].values[1]:
                subregion = 3
            else:
                subregion = 4

            # Determine subsystem
            subsystem = subsystems.loc[subregion].to_numpy()

        # Wadden sea
        elif self.watersystem in [
            WaterSystem.WADDEN_SEA_WEST,
            WaterSystem.WADDEN_SEA_EAST,
        ]:
            # Obtain table
            with CalculationSettingsReader() as database:
                refpoints = database.get_sea_level_statistic_points(self.watersystem)
                subsystems = database.get_sea_level_sub_systems(self.watersystem, self.scenario.value)

            # Determine the subregion
            if CommonFunctions.position_from_line(
                "east",
                (self.x_coordinate, self.y_coordinate),
                [
                    refpoints.loc["Lauwersoog Haven"].values,
                    refpoints.loc["Huibertgat"].values,
                ],
            ):
                subregion = 1
            elif CommonFunctions.position_from_line(
                "north",
                (self.x_coordinate, self.y_coordinate),
                [
                    refpoints.loc["Lauwersoog Haven"].values,
                    refpoints.loc["West-Terschelling"].values,
                ],
            ):
                subregion = 2
            elif CommonFunctions.position_from_line(
                "east",
                (self.x_coordinate, self.y_coordinate),
                [
                    refpoints.loc["Harlingen"].values,
                    refpoints.loc["West-Terschelling"].values,
                ],
            ):
                subregion = 3
            elif CommonFunctions.position_from_line(
                "east",
                (self.x_coordinate, self.y_coordinate),
                [
                    refpoints.loc["Den Oever"].values,
                    refpoints.loc["West-Terschelling"].values,
                ],
            ):
                subregion = 4
            elif self.x_coordinate < refpoints.loc["Den Helder"].values[0]:
                subregion = 5
            else:
                subregion = 6

            # Determine subsystem
            subsystem = subsystems.loc[subregion].to_numpy()

        # Western scheldt
        elif self.watersystem in [WaterSystem.WESTERN_SCHELDT]:
            # One subsystem for the whole Western Scheldt
            with CalculationSettingsReader() as database:
                subsystems = database.get_sea_level_sub_systems(self.watersystem, self.scenario.value)
            subsystem = subsystems.loc[1].to_numpy()

        # Not implemented
        else:
            raise NotImplementedError(f"[ERROR] Vertices for sea level statistics not implemented for {self.watersystem}.")

        # If the subsystems contains three times the same file, specify the parameter related to a point
        if len(list(set(subsystem))) == 1:
            self.sea_level_probability = subsystem[0]

        # Otherwise, set sea level triangulation points
        else:
            self.sea_level_probability_point1 = subsystem[0]
            self.sea_level_probability_point2 = subsystem[1]
            self.sea_level_probability_point3 = subsystem[2]

    def __determine_lower_river_settings(self):
        """
        Selecting the right settings for the lower rivers
        """
        # Supress GDAL error if fiona is not required
        import fiona as fn

        # The zone and the steps (MSTAP, QSTAP_Maas, QSTAP_rijn) from the shape, MU, SIGMA and ALFA per zone and
        # scenario from 'EuropoortBarrierZones'
        PATH = (Path(__file__).resolve().parent.parent / ".." / "data" / "settings" / "lower_river_settings.shp").resolve()

        with fn.open(PATH, "r") as shp:
            # Define the point using Shapely's Point
            point = Point(self.x_coordinate, self.y_coordinate)

            # Iterate through each subregion in the Shapefile
            for feature in shp:
                # Get the geometry of the feature
                geometry = shape(feature["geometry"])

                # Check if the point is within the geometry
                if point.within(geometry):
                    # Read settings
                    self.m_step = feature["properties"]["m_step"]
                    with CalculationSettingsReader() as database:
                        epsilon = database.get_europoort_barrier_zone(feature["properties"]["number"], self.scenario.value)
                    self.europoort_barrier_mu = epsilon["Mu"]
                    self.europoort_barrier_sigma = epsilon["Sigma"]
                    self.europoort_barrier_alfa = epsilon["Alfa"]
                    if self.watersystem in [
                        WaterSystem.RHINE_TIDAL,
                        WaterSystem.EUROPOORT,
                    ]:
                        self.q_step = feature["properties"]["qs_rhine"]
                    elif self.watersystem == WaterSystem.MEUSE_TIDAL:
                        self.q_step = feature["properties"]["qs_meuse"]
                    else:
                        raise ValueError(f"[ERROR] No lower river settings for {self.watersystem}.")

                    # Stop the loop
                    break

    def __repr__(self):
        """
        Formatting when a settings object is printed. This will show all
        relevant settings with their values in a list.
        """
        lst = []
        for item in dir(self):
            if not item.startswith("_"):
                value = getattr(self, item)
                if value is None:
                    continue
                if isinstance(value, (str, bool, numbers.Real, WaterSystem)):
                    lst.append(f"{item:30s} = {value}")

        return "\n".join(lst)
