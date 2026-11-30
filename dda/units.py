"""Physical constants and unit handling (SI internally; cm for areas/doping as is customary)."""
from __future__ import annotations

import re

import numpy as np

Q = 1.602176634e-19          # elementary charge, C
K_B = 1.380649e-23           # Boltzmann constant, J/K
EPS0_CM = 8.8541878128e-14   # vacuum permittivity, F/cm
K_SIO2 = 3.9                 # relative permittivity of SiO2 (reference for CET/EOT)
LN10 = np.log(10.0)

# Relative permittivity of common semiconductors (Sze & Ng, Physics of Semiconductor Devices)
SEMICONDUCTOR_EPS = {"Si": 11.7, "Ge": 16.0, "GaAs": 12.9}


def thermal_voltage(T: float = 300.0) -> float:
    """kT/q in volts."""
    return K_B * T / Q


def ss_limit_mv_per_dec(T: float = 300.0) -> float:
    """Thermionic limit of subthreshold swing, (kT/q)·ln10, in mV/dec (59.5 mV/dec at 300 K)."""
    return 1e3 * thermal_voltage(T) * LN10


_PREFIX = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6,
           "m": 1e-3, "": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}
_BASES = ["Hz", "Ohm", "Ω", "A", "V", "F", "S", "s"]
_UNIT_RE = re.compile(r"^[fpnuµμmkKMG]?(Hz|Ohm|Ω|A|V|F|S|s)(/.*)?$")


def looks_like_unit(text: str) -> bool:
    t = text.strip().replace(" ", "")
    return bool(_UNIT_RE.match(t)) or t.lower() in {"a.u.", "au", "uc/cm2", "µc/cm2", "uc/cm^2"}


def unit_scale(unit: str) -> tuple[float, str]:
    """('uA') -> (1e-6, 'A'). Unknown units return (1.0, unit) unchanged.
    Units normalised per length (e.g. 'A/um') return scale for the numerator and keep the suffix."""
    u = (unit or "").strip().replace(" ", "")
    if not u:
        return 1.0, ""
    num, _, den = u.partition("/")
    for base in _BASES:
        if num.endswith(base):
            pre = num[: -len(base)]
            if pre in _PREFIX:
                return _PREFIX[pre], base + ("/" + den if den else "")
    return 1.0, u
