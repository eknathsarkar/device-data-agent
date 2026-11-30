"""Transfer-curve (Id–Vg) parameter extraction.

All methods are deterministic and logged. Voltages are handled in an "n-equivalent" frame
(v = s·Vg, i = |Id|, s = +1 for n-type, -1 for p-type) and reported back in the device's sign.

Methods (Schroder, Semiconductor Material and Device Characterization, 3rd ed., ch. 4;
Ortiz-Conde et al., Microelectron. Reliab. 42, 583 (2002)):
  Vth (max-gm):  linear region (|Vd| <= lin_vd): extrapolate Id at max gm to Id = 0, then subtract |Vd|/2.
                 saturation: extrapolate sqrt(Id) at its max slope to zero.
  Vth (cc):      Vg at Id = I0 · W/L (constant-current criterion; I0 user-set, default 100 nA).
  SS:            min of dVg/dlog10(Id) from local linear fits (>= 50 mV span) where log Id rises monotonically
                 and straight (rejects noise floor and leakage plateaus), below the Vth current; also the
                 smallest Vg span that raises Id by one decade (SS_1dec).
  DIBL:          (Vth,cc(lin) - Vth,cc(sat)) / (|Vd,sat| - |Vd,lin|)   [mV/V]; only for |Vd,lin| <= 0.2 V,
                 |Vd,sat| >= 0.5 V and hysteresis < 0.1 V.
  Hysteresis:    Vth,cc(off->on) - Vth,cc(on->off) on the n-equivalent axis.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .model import Device, Sweep
from .units import ss_limit_mv_per_dec

DEFAULTS = dict(I0=1e-7, lin_vd=0.2, onoff_mode="max/min", vg_on=None, vg_off=None, T=300.0)


def polarity(vg: np.ndarray, idd: np.ndarray) -> str:
    o = np.argsort(vg)
    a = np.abs(idd[o])
    k = max(3, a.size // 10)
    return "n" if np.median(a[-k:]) >= np.median(a[:k]) else "p"


def _frame(sw: Sweep, pol: str):
    s = 1.0 if pol == "n" else -1.0
    v = s * sw.df["Vg"].to_numpy(float)
    i = np.abs(sw.df["Id"].to_numpy(float))
    o = np.argsort(v)
    v, i = v[o], i[o]
    keep = np.concatenate([[True], np.diff(v) > 0])
    return v[keep], i[keep], s


def _window(n_pts: int, step: float) -> int:
    w = 7 if step < 0.015 else 5
    w = min(w, n_pts if n_pts % 2 else n_pts - 1)
    return max(w, 3)


def _deriv(v, y, step):
    w = _window(v.size, step)
    ys = savgol_filter(y, w, 2) if v.size >= w and w >= 3 else y
    return ys, np.gradient(ys, v)


def vth_constant_current(v, i, icrit):
    if not np.isfinite(icrit) or icrit <= 0:
        return np.nan
    li = np.log10(np.clip(i, 1e-30, None))
    lc = np.log10(icrit)
    up = np.flatnonzero((li[:-1] < lc) & (li[1:] >= lc))
    if up.size == 0:
        return np.nan
    k = up[-1]                                   # last upward crossing = entry into the on-state
    return float(v[k] + (lc - li[k]) * (v[k + 1] - v[k]) / (li[k + 1] - li[k]))


def vth_max_gm(v, i, vd_abs, lin_vd, step):
    if vd_abs <= lin_vd:
        ism, gm = _deriv(v, i, step)
        k = int(np.argmax(gm))
        if gm[k] <= 0:
            return np.nan, np.nan, "ELR"
        return float(v[k] - ism[k] / gm[k] - vd_abs / 2.0), float(gm[k]), "ELR at max gm, minus |Vd|/2"
    r = np.sqrt(i)
    rs, g2 = _deriv(v, r, step)
    k = int(np.argmax(g2))
    _, gm = _deriv(v, i, step)
    if g2[k] <= 0:
        return np.nan, float(np.max(gm)), "sqrt(Id) extrapolation"
    return float(v[k] - rs[k] / g2[k]), float(np.max(gm)), "sqrt(Id) extrapolation (saturation)"


def current_floor(i: np.ndarray) -> tuple[float, bool]:
    """Lowest current level of a sweep and whether it is noise-dominated.
    The floor is the median |Id| around the minimum of a rolling median of log|Id| (so a GIDL rise elsewhere
    does not matter); it is 'noisy' when point-to-point scatter there exceeds 0.05 decade."""
    li = np.log10(np.clip(i, 1e-18, None))
    n = li.size
    w = max(5, n // 20) | 1
    pad = np.pad(li, w // 2, mode="edge")
    roll = np.array([np.median(pad[k:k + w]) for k in range(n)])
    k0 = int(np.argmin(roll))
    a, b = max(0, k0 - w), min(n, k0 + w + 1)
    floor = float(np.median(i[a:b]))
    scatter = float(np.median(np.abs(np.diff(li[a:b])))) if b - a > 2 else 0.0
    return max(floor, 1e-16), scatter > 0.05


def subthreshold_swing(v, i, i_hi, step, max_resid=0.03):
    """Returns (SS_min, SS_1dec, window) in mV/dec.
    Local fits span >= 50 mV and are accepted only where log10|Id| rises monotonically and is straight
    (residual std <= max_resid decades). The window starts 100x above a noisy current floor (noise makes
    local slopes scatter and biases their minimum low) or 3x above a smooth leakage plateau, and ends at
    the Vth current."""
    floor, noisy = current_floor(i)
    lo = (100.0 if noisy else 3.0) * floor
    if not np.isfinite(i_hi) or i_hi <= lo:
        return np.nan, np.nan, (lo, i_hi)
    li = np.log10(np.clip(i, 1e-30, None))
    w = max(3, int(round(0.05 / step)) + 1) if step > 0 else 3      # local fit spans >= 50 mV
    best = np.inf
    for k in range(v.size - w + 1):
        seg = slice(k, k + w)
        if np.any(i[seg] <= lo) or np.any(i[seg] >= i_hi) or np.any(np.diff(li[seg]) <= 0):
            continue
        slope, icpt = np.polyfit(v[seg], li[seg], 1)
        if slope > 0 and np.std(li[seg] - (slope * v[seg] + icpt)) <= max_resid:
            best = min(best, 1e3 / slope)
    # smallest span for one decade inside [lo, i_hi]
    run = np.maximum.accumulate(li)
    dec = np.inf
    l_lo, l_hi = np.log10(lo), np.log10(i_hi)
    for k in range(v.size):
        if li[k] < l_lo or li[k] + 1.0 > l_hi or run[k] > li[k] + 1e-9:
            continue
        target = li[k] + 1.0
        j = np.flatnonzero(run[k:] >= target)
        if j.size == 0:
            break
        j = k + j[0]
        vj = v[j - 1] + (target - run[j - 1]) * (v[j] - v[j - 1]) / (run[j] - run[j - 1]) if run[j] != run[j - 1] else v[j]
        dec = min(dec, 1e3 * (vj - v[k]))
    return (best if np.isfinite(best) else np.nan), (dec if np.isfinite(dec) else np.nan), (lo, i_hi)


def analyze_sweep(sw: Sweep, pol: str, W_um: float | None, L_um: float | None, opts: dict) -> dict:
    o = {**DEFAULTS, **(opts or {})}
    v, i, s = _frame(sw, pol)
    step = float(np.median(np.diff(v))) if v.size > 1 else 0.0
    vd_abs = abs(float(sw.fixed.get("Vd", np.nan))) if "Vd" in sw.fixed else np.nan
    wl = (W_um / L_um) if (W_um and L_um) else 1.0
    icrit = o["I0"] * wl
    vth_cc = vth_constant_current(v, i, icrit)
    vth_gm, gm_max, gm_method = vth_max_gm(v, i, vd_abs if np.isfinite(vd_abs) else 0.0, o["lin_vd"], step)
    i_hi = icrit if icrit < i.max() else 0.1 * i.max()
    ss_min, ss_dec, ss_win = subthreshold_swing(v, i, i_hi, step)
    if o["onoff_mode"] == "at Vg" and o["vg_on"] is not None and o["vg_off"] is not None:
        ion = float(np.interp(s * o["vg_on"], v, i))
        ioff = float(np.interp(s * o["vg_off"], v, i))
    else:
        ion = float(i.max())
        ioff = float(np.median(np.sort(i)[:3]))
    ig_max = float(np.nanmax(np.abs(sw.df["Ig"]))) if "Ig" in sw.df else np.nan
    norm = W_um if W_um else None
    r = {
        "Vd (V)": sw.fixed.get("Vd", np.nan),
        "sweep": sw.direction,
        "Vth_gm (V)": s * vth_gm if np.isfinite(vth_gm) else np.nan,
        "Vth_cc (V)": s * vth_cc if np.isfinite(vth_cc) else np.nan,
        "SS_min (mV/dec)": ss_min,
        "SS_1dec (mV/dec)": ss_dec,
        "gm_max (uS/um)" if norm else "gm_max (S)": (gm_max / norm * 1e6) if norm else gm_max,
        "Ion (uA/um)" if norm else "Ion (A)": (ion / norm * 1e6) if norm else ion,
        "Ioff (A/um)" if norm else "Ioff (A)": (ioff / norm) if norm else ioff,
        "Ion/Ioff": ion / ioff if ioff > 0 else np.nan,
        "Ig_max (A)": ig_max,
        "_v": vth_cc, "_ion": ion, "_ioff": ioff,
        "_log": (f"Vth_gm: {gm_method}; Vth_cc: Id = {o['I0']:.0e} A x W/L = {icrit:.2e} A; "
                 f"SS window {ss_win[0]:.1e}–{ss_win[1]:.1e} A"),
    }
    return r


def analyze_device(dev: Device, W_um: float | None, L_um: float | None, opts: dict | None = None,
                   pol: str | None = None) -> tuple[list[dict], dict]:
    """Per-sweep rows (off->on segments) and a device summary (DIBL, memory window, flags)."""
    o = {**DEFAULTS, **(opts or {})}
    sweeps = [sw for sw in dev.sweeps if {"Vg", "Id"} <= set(sw.df.columns) and len(sw.df) >= 8]
    if not sweeps:
        return [], {"flags": ["no usable Id–Vg sweep"]}
    allv = np.concatenate([sw.df["Vg"].to_numpy(float) for sw in sweeps])
    alli = np.concatenate([sw.df["Id"].to_numpy(float) for sw in sweeps])
    pol = pol or polarity(allv, alli)
    s = 1.0 if pol == "n" else -1.0
    off_on = "up" if s > 0 else "down"          # direction in raw Vg that goes from off to on
    rows, by_loop = [], {}
    for sw in sweeps:
        r = analyze_sweep(sw, pol, W_um, L_um, o)
        by_loop.setdefault(sw.loop, {})[sw.direction] = (sw, r)
    for loop, d in sorted(by_loop.items()):
        main = d.get(off_on) or next(iter(d.values()))
        r = dict(main[1])
        r["sweep"] = "off→on" if main[0].direction == off_on else "on→off"
        other = [x for k, x in d.items() if x is not main]
        if other:
            v_main, v_ret = main[1]["_v"], other[0][1]["_v"]
            if main[0].direction == off_on and np.isfinite(v_main) and np.isfinite(v_ret):
                mw = v_main - v_ret
                r["MW (V)"] = mw
                r["Hysteresis"] = ("Vth lower on return: ferroelectric-like (or mobile ions)" if mw > 0.02 else
                                   "Vth higher on return: charge-trapping-like" if mw < -0.02 else "negligible")
        rows.append(r)
    summary = {"polarity": pol, "flags": [], "notes": []}
    vds = sorted({abs(r["Vd (V)"]) for r in rows if np.isfinite(r["Vd (V)"])})
    if len(vds) >= 2:
        lin = next(r for r in rows if abs(r["Vd (V)"]) == vds[0])
        sat = next(r for r in rows if abs(r["Vd (V)"]) == vds[-1])
        mw = max((abs(r.get("MW (V)", 0.0)) for r in rows if np.isfinite(r.get("MW (V)", 0.0))), default=0.0)
        if vds[0] > o["lin_vd"] or vds[-1] < o.get("dibl_min_vd", 0.5):
            summary["notes"].append(f"DIBL not reported: needs |Vd| ≤ {o['lin_vd']} V and ≥ {o.get('dibl_min_vd', 0.5)} V "
                                    f"(have {vds[0]:g} and {vds[-1]:g} V).")
        elif mw > 0.1:
            summary["notes"].append(f"DIBL not reported: hysteresis {mw:.2f} V makes Vth depend on sweep history.")
        elif np.isfinite(lin["_v"]) and np.isfinite(sat["_v"]):
            summary["DIBL (mV/V)"] = 1e3 * (lin["_v"] - sat["_v"]) / (vds[-1] - vds[0])
    # screening flags (physics checks; thresholds adjustable in the UI)
    ref = max(rows, key=lambda r: abs(r["Vd (V)"]) if np.isfinite(r["Vd (V)"]) else 0)
    icrit = o["I0"] * ((W_um / L_um) if (W_um and L_um) else 1.0)
    if not np.isfinite(ref["_v"]):
        if ref["_ioff"] > icrit:          # always above the criterion: the gate cannot switch the channel off
            summary["flags"].append("no turn-off: Id stays above the Vth criterion over the whole sweep")
        elif ref["_ion"] < icrit:
            summary["flags"].append("no turn-on: Id never reaches the Vth criterion")
        else:
            summary["flags"].append("no Vth at the criterion (curve does not cross it cleanly)")
    if np.isfinite(ref["Ion/Ioff"]) and ref["Ion/Ioff"] < o.get("min_onoff", 1e3):
        summary["flags"].append(f"poor switching (Ion/Ioff = {ref['Ion/Ioff']:.1e})")
    if np.isfinite(ref["Ig_max (A)"]) and ref["Ig_max (A)"] > 0.01 * ref["_ion"]:
        summary["flags"].append("gate leakage > 1% of Ion")
    limit = ss_limit_mv_per_dec(o["T"])
    if np.isfinite(ref["SS_min (mV/dec)"]) and ref["SS_min (mV/dec)"] < limit:
        summary["flags"].append(f"SS below {limit:.1f} mV/dec: check noise floor or hysteresis")
    low = min(rows, key=lambda r: abs(r["Vd (V)"]) if np.isfinite(r["Vd (V)"]) else 9)
    if len(rows) > 1 and icrit > 0.1 * low["_ion"]:
        summary["notes"].append(f"Vth_cc criterion ({icrit:.1e} A) is within a decade of Ion at |Vd| = "
                                f"{abs(low['Vd (V)'])} V; a lower I0 keeps it in subthreshold (affects DIBL).")
    return rows, summary
