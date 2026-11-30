"""Data containers shared across the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

MEAS_TYPES = {"IdVg": "Id–Vg (transfer)", "IdVd": "Id–Vd (output)", "CV": "C–V", "Other": "Other"}

# Canonical quantities (SI units internally)
CANONICAL = {
    "Vg": ("Gate voltage", "V"), "Vd": ("Drain voltage", "V"), "Vs": ("Source voltage", "V"),
    "Vb": ("Substrate voltage", "V"), "Id": ("Drain current", "A"), "Ig": ("Gate current", "A"),
    "Is": ("Source current", "A"), "Ib": ("Substrate current", "A"), "V": ("Voltage", "V"),
    "I": ("Current", "A"), "C": ("Capacitance", "F"), "G": ("Conductance", "S"),
    "D": ("Dissipation factor", ""), "f": ("Frequency", "Hz"), "P": ("Polarization", "µC/cm²"),
    "t": ("Time", "s"),
}


@dataclass
class ColumnMap:
    index: int                 # column position in the raw table
    header: str                # original header text
    canonical: str | None      # canonical name or None (ignored)
    unit: str = ""             # unit as written
    scale: float = 1.0         # multiply raw values by this to get SI
    group: int | None = None   # step / device index for "wide" layouts (Id1, Id2, DrainI(2) ...)
    cond: dict = field(default_factory=dict)  # bias condition parsed from header, e.g. {'Vd': 0.05}


@dataclass
class RawTable:
    label: str                 # sheet or block label
    headers: list[str]
    values: "object"           # 2-D float ndarray, NaN where non-numeric
    meta: dict = field(default_factory=dict)


@dataclass
class Sweep:
    df: pd.DataFrame           # canonical columns, SI units, monotonic in x
    x: str                     # swept variable
    fixed: dict                # stepped biases held constant, e.g. {'Vd': 0.05} or {'f': 1e5}
    direction: str             # 'up' (x increasing) or 'down'
    loop: int = 0              # up/down segments of one double sweep share a loop id

    def label(self) -> str:
        parts = [f"{k}={_fmt(v)}" for k, v in self.fixed.items()]
        return ", ".join(parts + [self.direction])


@dataclass
class Device:
    name: str
    source: str                # file (and block) it came from
    sweeps: list[Sweep]
    meas_type: str             # 'IdVg' | 'IdVd' | 'CV' | 'Other'
    fmt: str                   # detected analyzer format
    mapping: dict              # canonical -> original header
    notes: list[str] = field(default_factory=list)
    data: pd.DataFrame | None = None   # full canonical table before splitting
    runs: list = field(default_factory=list)   # per-sheet runs with recovered biases
    geo: dict = field(default_factory=dict)    # geometry parsed from the file name


def _fmt(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v != 0 and (abs(v) >= 1e4 or abs(v) < 1e-2):
        return f"{v:.3g}"
    return f"{v:g}"
