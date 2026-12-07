"""
The HR database reader per water system: the factory chooses the reader by the water system, not by the version of
the database.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from pydra_core.common.enum import WaterSystem
from pydra_core.io.hrdatabase_factory import HRDReaderFactory
from pydra_core.io.hrdatabase_reader import HRDReader
from pydra_core.io.water_systems.hrdatabase_eastern_scheldt import (
    HRDReaderEasternScheldt,
)
from pydra_core.io.water_systems.hrdatabase_lower_river import HRDReaderLowerRiver

DATABASE = str(
    next((Path(__file__).parent / "data" / "01_RHINE_NON_TIDAL").glob("*.sqlite"))
)
SPECIAL = {
    WaterSystem.RHINE_TIDAL: HRDReaderLowerRiver,
    WaterSystem.MEUSE_TIDAL: HRDReaderLowerRiver,
    WaterSystem.EASTERN_SCHELDT: HRDReaderEasternScheldt,
}


@pytest.mark.parametrize(
    "water_system",
    list(HRDReaderFactory.WATER_SYSTEM_HRDREADER_MAP),
    ids=lambda ws: ws.name,
)
def test_reader_per_water_system(water_system):
    settings = SimpleNamespace(watersystem=water_system, database_path=DATABASE)
    reader = HRDReaderFactory.get_hrdreader(settings)
    assert type(reader) is SPECIAL.get(water_system, HRDReader)


@pytest.mark.parametrize(
    "water_system",
    [
        WaterSystem.COAST_DUNES,
        WaterSystem.EUROPOORT,
        WaterSystem.VOLKERAK_ZOOMMEER,
        WaterSystem.HOLLANDSCHE_IJSSEL,
    ],
)
def test_no_reader_for_unsupported_water_systems(water_system):
    settings = SimpleNamespace(watersystem=water_system, database_path=DATABASE)
    with pytest.raises(NotImplementedError):
        HRDReaderFactory.get_hrdreader(settings)
