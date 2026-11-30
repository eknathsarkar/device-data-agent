"""Output-curve (Id–Vd) parameter extraction.

  Ron:     total on-resistance (channel + contacts) = 1 / (d|Id|/d|Vd|) at |Vd| -> 0, from a quadratic fit
           over |Vd| <= lin_window on the highest-|Vg| curve; reported as Ron·W (Ohm·um).
  Id,sat:  |Id| at the largest |Vd| for each Vg.
  gds:     output conductance from the slope of the last points (saturation); ro = 1/gds.
  Low-Vd linearity: slope over [0.1, 0.2]·Vd,max vs [0, 0.1]·Vd,max; ratio > 1.2 means a super-linear
           (S-shaped) onset, which points to a contact barrier.
"""
from __future__ import annotations

import numpy as np

from .model import Device


def analyze_device(dev: Device, W_um: float | None, L_um: float | None, opts: dict | None = None):
    o = {"lin_window": 0.1, **(opts or {})}
    sweeps = [sw for sw in dev.sweeps if {"Vd", "Id"} <= set(sw.df.columns) and len(sw.df) >= 6]
    if not sweeps:
        return [], {"flags": ["no usable Id–Vd sweep"]}
    # one curve per Vg (prefer the up sweep)
    curves = {}
    for sw in sweeps:
        vg = sw.fixed.get("Vg", np.nan)
        if vg not in curves or sw.direction == "up":
            curves[vg] = sw
    rows = []
    norm = W_um if W_um else None
    for vg, sw in sorted(curves.items(), key=lambda kv: abs(kv[0]) if np.isfinite(kv[0]) else 0):
        vd = np.abs(sw.df["Vd"].to_numpy(float))
        i = np.abs(sw.df["Id"].to_numpy(float))
        o_ = np.argsort(vd)
        vd, i = vd[o_], i[o_]
        idsat = float(i[-1])
        tail = slice(max(0, vd.size - 5), vd.size)
        gds = float(np.polyfit(vd[tail], i[tail], 1)[0]) if vd.size >= 5 else np.nan
        rows.append({
            "Vg (V)": vg,
            "Id,sat (uA/um)" if norm else "Id,sat (A)": idsat / norm * 1e6 if norm else idsat,
            "gds (uS/um)" if norm else "gds (S)": gds / norm * 1e6 if norm else gds,
            "ro (Ohm)": 1.0 / gds if gds and gds > 0 else np.nan,
            "_vd": vd, "_i": i,
        })
    summary = {"flags": []}
    top = rows[-1]
    vd, i = top["_vd"], top["_i"]
    m = vd <= o["lin_window"] + 1e-12
    if m.sum() < 3:
        m = np.zeros_like(vd, bool)
        m[: min(4, vd.size)] = True
    # quadratic fit Id = c0 + a·Vd + b·Vd² so the slope at Vd -> 0 is not biased by the curvature of the linear region
    deg = 2 if m.sum() >= 4 else 1
    slope = np.polyfit(vd[m], i[m], deg)[-2]
    ron = 1.0 / slope if slope > 0 else np.nan
    summary["Vg for Ron (V)"] = top["Vg (V)"]
    summary["Ron (Ohm)"] = ron
    if W_um:
        summary["Ron·W (Ohm·um)"] = ron * W_um
    vmax = vd.max()
    a = (vd >= 0) & (vd <= 0.1 * vmax)
    b = (vd > 0.1 * vmax) & (vd <= 0.2 * vmax)
    if a.sum() >= 3 and b.sum() >= 3:
        s1 = np.polyfit(vd[a], i[a], 1)[0]
        s2 = np.polyfit(vd[b], i[b], 1)[0]
        if s1 > 0 and s2 / s1 > 1.2:
            summary["flags"].append("super-linear onset at low Vd (possible contact barrier)")
    for r in rows:
        r.pop("_vd")
        r.pop("_i")
    summary["_log"] = (f"Ron: linear fit for |Vd| <= {o['lin_window']} V at Vg = {top['Vg (V)']} V "
                       f"(includes contact resistance); gds: slope of last 5 points")
    return rows, summary
