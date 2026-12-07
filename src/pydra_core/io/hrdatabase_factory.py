from .hrdatabase_reader import HRDReader
from .water_systems.hrdatabase_eastern_scheldt import HRDReaderEasternScheldt
from .water_systems.hrdatabase_lower_river import HRDReaderLowerRiver
from ..common.enum import WaterSystem
from ..location.settings.settings import Settings


class HRDReaderFactory:
    """
    A factory class to generate the right HRDReader object for a given Settings object.

    Attributes
    ----------
    WATER_SYSTEM_HRDREADER_MAP : dict
        A dictionary containing the corresponding HRDReader class for a WaterSystem
    """

    # Dictionary with HRDReader classes for each WaterSystem
    WATER_SYSTEM_HRDREADER_MAP = {
        # Upper River
        WaterSystem.RHINE_NON_TIDAL: HRDReader,
        WaterSystem.MEUSE_NON_TIDAL: HRDReader,
        WaterSystem.MEUSE_VALLEY_NON_TIDAL: HRDReader,
        # Lower River
        WaterSystem.RHINE_TIDAL: HRDReaderLowerRiver,
        WaterSystem.MEUSE_TIDAL: HRDReaderLowerRiver,
        # TODO: WaterSystem.EUROPOORT
        # Coast
        WaterSystem.WADDEN_SEA_EAST: HRDReader,
        WaterSystem.WADDEN_SEA_WEST: HRDReader,
        WaterSystem.COAST_NORTH: HRDReader,
        WaterSystem.COAST_CENTRAL: HRDReader,
        WaterSystem.COAST_SOUTH: HRDReader,
        WaterSystem.WESTERN_SCHELDT: HRDReader,
        # Eastern Scheldt
        WaterSystem.EASTERN_SCHELDT: HRDReaderEasternScheldt,
        # Lakes
        WaterSystem.IJSSEL_LAKE: HRDReader,
        WaterSystem.MARKER_LAKE: HRDReader,
        WaterSystem.GREVELINGEN: HRDReader,
        WaterSystem.VELUWE_LAKES: HRDReader,
        # IJssel-Vecht Delta
        WaterSystem.VECHT_DELTA: HRDReader,
        WaterSystem.IJSSEL_DELTA: HRDReader,
        # Volkerak-Zoommeer
        # TODO: WaterSystem.VOLKERAK_ZOOMMEER
        # Hollandsche IJssel
        # TODO: WaterSystem.HOLLANDSCHE_IJSSEL
        # Other
        # WaterSystem.DIEFDIJK
    }

    @staticmethod
    def get_hrdreader(settings: Settings) -> HRDReader:
        """
        Returns the HRDReader object for the specified water system.

        Parameters
        ----------
        settings : Settings
            A Settings object to get HRDReader for.

        Returns
        -------
        HRDReader
            A HRDReader object for the specified water system.

        Raises
        ------
        NotImplementedError
            If HRDReader for the specified water system is not implemented.
        """
        # Obtain the right HRDReader class
        hrdreader_class = HRDReaderFactory.WATER_SYSTEM_HRDREADER_MAP.get(settings.watersystem)

        # Return if the class is found, otherwise raise an error
        if hrdreader_class:
            return hrdreader_class(settings.database_path)
        else:
            raise NotImplementedError(f"[ERROR] HRDatabase reader for '{settings.watersystem.name}' not implemented (ID: {settings.watersystem.value})")
