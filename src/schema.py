"""Canonical schema and metadata for the NASA C-MAPSS FD001 dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class SensorMeta:
    """Metadata describing a single C-MAPSS sensor channel."""

    col_name: str
    symbol: str
    description: str
    unit: str


INDEX_COLUMNS: Final[list[str]] = ["engine_id", "cycle"]

SETTING_COLUMNS: Final[list[str]] = [
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
]

SENSOR_METADATA: Final[list[SensorMeta]] = [
    SensorMeta("s1_T2", "T2", "Total temperature at fan inlet", "°R"),
    SensorMeta("s2_T24", "T24", "Total temperature at LPC outlet", "°R"),
    SensorMeta("s3_T30", "T30", "Total temperature at HPC outlet", "°R"),
    SensorMeta("s4_T50", "T50", "Total temperature at LPT outlet", "°R"),
    SensorMeta("s5_P2", "P2", "Pressure at fan inlet", "psia"),
    SensorMeta("s6_P15", "P15", "Total pressure in bypass-duct", "psia"),
    SensorMeta("s7_P30", "P30", "Total pressure at HPC outlet", "psia"),
    SensorMeta("s8_Nf", "Nf", "Physical fan speed", "rpm"),
    SensorMeta("s9_Nc", "Nc", "Physical core speed", "rpm"),
    SensorMeta("s10_epr", "epr", "Engine pressure ratio (P50/P2)", "--"),
    SensorMeta("s11_Ps30", "Ps30", "Static pressure at HPC outlet", "psia"),
    SensorMeta("s12_phi", "phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    SensorMeta("s13_NRf", "NRf", "Corrected fan speed", "rpm"),
    SensorMeta("s14_NRc", "NRc", "Corrected core speed", "rpm"),
    SensorMeta("s15_BPR", "BPR", "Bypass Ratio", "--"),
    SensorMeta("s16_farB", "farB", "Burner fuel-air ratio", "--"),
    SensorMeta("s17_htBleed", "htBleed", "Bleed Enthalpy", "--"),
    SensorMeta("s18_Nf_dmd", "Nf_dmd", "Demanded fan speed", "rpm"),
    SensorMeta("s19_PCNfR_dmd", "PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    SensorMeta("s20_W31", "W31", "HPT coolant bleed", "lbm/s"),
    SensorMeta("s21_W32", "W32", "LPT coolant bleed", "lbm/s"),
]

SENSOR_COLUMNS: Final[list[str]] = [s.col_name for s in SENSOR_METADATA]

ALL_COLUMNS: Final[list[str]] = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS

SENSOR_INFO_MAP: Final[dict[str, SensorMeta]] = {
    s.col_name: s for s in SENSOR_METADATA
}
