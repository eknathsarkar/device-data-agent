"""Analyses for measurements outside the three core types.

  P–V loop (ferroelectric capacitor):
     2Pr = P_down(V=0) - P_up(V=0)       (remanent polarisation from the two branches)
     Vc+ / Vc- = zero crossings of the up / down branches; Vc = (Vc+ - Vc-)/2; imprint = (Vc+ + Vc-)/2
     Ec = Vc / t (MV/cm) when the film thickness t is known.
  Two-terminal I–V (leakage): J = |I| / A at a chosen bias.
"""
from __future__ import annotations

import numpy as np

from .model import Device


def _zero_cross(x, y):
    s = np.sign(y)
    k = np.flatnonzero(s[:-1] * s[1:] <= 0)
    if k.size == 0:
        return np.nan
    k = k[0]
    if y[k + 1] == y[k]:
        return float(x[k])
    return float(x[k] - y[k] * (x[k + 1] - x[k]) / (y[k + 1] - y[k]))


def analyze_pv(dev: Device, x: str = "V", y: str = "P", thickness_nm: float | None = None):
    up = next((s for s in dev.sweeps if s.direction == "up" and {x, y} <= set(s.df)), None)
    dn = next((s for s in dev.sweeps if s.direction == "down" and {x, y} <= set(s.df)), None)
    if up is None or dn is None:
        return {"error": "P–V analysis needs both sweep branches (up and down)."}
    xu, yu = up.df[x].to_numpy(float), up.df[y].to_numpy(float)
    xd, yd = dn.df[x].to_numpy(float), dn.df[y].to_numpy(float)
    pr_pos = float(np.interp(0.0, xd, yd))
    pr_neg = float(np.interp(0.0, xu, yu))
    vc_pos = _zero_cross(xu, yu)
    vc_neg = _zero_cross(xd, yd)
    r = {"2Pr (µC/cm²)": pr_pos - pr_neg, "Pr+ (µC/cm²)": pr_pos, "Pr- (µC/cm²)": pr_neg,
         "Vc+ (V)": vc_pos, "Vc- (V)": vc_neg, "Vc (V)": (vc_pos - vc_neg) / 2,
         "Imprint (V)": (vc_pos + vc_neg) / 2, "Pmax (µC/cm²)": float(np.nanmax(np.abs(np.r_[yu, yd])))}
    if thickness_nm:
        r["Ec (MV/cm)"] = r["Vc (V)"] / (thickness_nm * 1e-7) / 1e6
    return r


def analyze_iv(dev: Device, x: str = "V", y: str = "I", area_cm2: float | None = None, at_v: float = 1.0):
    sws = [s for s in dev.sweeps if {x, y} <= set(s.df)]
    if not sws:
        return {"error": "no I–V sweep"}
    sw = sws[0]
    v, i = sw.df[x].to_numpy(float), np.abs(sw.df[y].to_numpy(float))
    i_at = float(np.interp(at_v, v, i))
    r = {f"|I| at {at_v:g} V (A)": i_at}
    if area_cm2:
        r[f"J at {at_v:g} V (A/cm²)"] = i_at / area_cm2
    return r
