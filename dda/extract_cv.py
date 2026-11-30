"""C–V parameter extraction for MOS capacitors (uniform doping, depletion approximation).

  Cacc:   mean of the three largest C values (accumulation); C/A in uF/cm² and fF/um².
  CET:    eps0·3.9·A / Cacc. Equals EOT only after quantum-mechanical (and poly-depletion) corrections,
          which are not applied here.
  N:      from the depletion slope, 1/C² = 1/Cox² + 2(V - VFB)/(q·eps_s·N·A²)  ->  N = 2 / (q·eps_s·A²·|d(1/C²)/dV|)
          fitted over mid-depletion: inside the longest run where 1/C² rises toward inversion, the contiguous
          span where d(1/C²)/dV is >= 70% of its peak (95th percentile).
  VFB:    bias where C equals the flat-band capacitance CFB = (1/Cacc' + L_D/eps_s)^-1 · A,
          L_D = sqrt(eps_s·kT / (q²·N)) (Debye length), taking Cacc as Cox.
          If that window is short (< 5 points) or not linear (R² < 0.98), N is taken from the HF inversion
          capacitance instead: eps_s (1/Cmin - 1/Cox) = sqrt(4 eps_s kT ln(N/ni) / (q² N)).
  V_mid:  bias where C = (Cacc + Cmin)/2 (model-free turn-on point; used for thin-film/AOS channels,
          where bulk depletion analysis does not apply and N, VFB are not reported).
  Hysteresis: V(down) - V(up) at C = (Cacc + Cmin)/2 at the same frequency.
  Dispersion: (Cacc(f_min) - Cacc(f_max)) / Cacc(f_max); ΔV_mid between the highest and lowest frequency.
Reference: Nicollian & Brews, MOS Physics and Technology (1982); Schroder (2006), ch. 6.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .model import Device
from .units import EPS0_CM, K_SIO2, Q, thermal_voltage


def _vc(sw):
    v = sw.df["V"].to_numpy(float)
    c = sw.df["C"].to_numpy(float)
    m = np.isfinite(v) & np.isfinite(c)
    o = np.argsort(v[m])
    return v[m][o], c[m][o]


def _crossing(v, c, level, from_left: bool):
    """Bias where C first crosses `level`, scanning from the accumulation side."""
    idx = range(v.size - 1) if from_left else range(v.size - 2, -1, -1)
    for k in idx:
        a, b = c[k], c[k + 1]
        if (a - level) * (b - level) <= 0 and a != b:
            return float(v[k] + (level - a) * (v[k + 1] - v[k]) / (b - a))
    return np.nan


def _largest_run_containing(mask, k):
    """Contiguous True run of `mask` that contains index k."""
    if not mask[k]:
        return slice(k, k)
    a = k
    while a > 0 and mask[a - 1]:
        a -= 1
    b = k
    while b < mask.size - 1 and mask[b + 1]:
        b += 1
    return slice(a, b + 1)


NI_300K = {11.7: 9.65e9, 16.0: 2.33e13, 12.9: 2.1e6}   # intrinsic density (cm^-3), Si/Ge/GaAs; Sze & Ng (2007)


def n_from_cmin(cmin_a, cox_a, eps_s_rel, T=300.0, ni=9.65e9):
    """Doping from the high-frequency inversion capacitance: W_max = eps_s (1/Cmin - 1/Cox) and
    W_max = sqrt(4 eps_s kT ln(N/ni) / (q^2 N)) (Schroder 2006, sec. 6.4). Returns nan if no root."""
    from scipy.optimize import brentq
    es = eps_s_rel * EPS0_CM
    w = es * (1.0 / cmin_a - 1.0 / cox_a)
    if not np.isfinite(w) or w <= 0:
        return np.nan
    f = lambda lg: np.sqrt(4 * es * thermal_voltage(T) * np.log(10 ** lg / ni) / (Q * 10 ** lg)) - w
    lo, hi = np.log10(ni) + 1.0, 21.0
    try:
        return 10 ** brentq(f, lo, hi) if f(lo) * f(hi) < 0 else np.nan
    except ValueError:
        return np.nan


def analyze_sweep(v, c, area_cm2, eps_s_rel, T, thin_film=False):
    k = max(3, v.size // 20)
    acc_left = np.mean(c[:k]) > np.mean(c[-k:])
    srt = np.sort(c)
    cacc, cmin = float(np.mean(srt[-3:])), float(np.mean(srt[:3]))
    r = {"accumulation": "−V (p-type)" if acc_left else "+V (n-type)", "Cacc (F)": cacc, "Cmin/Cacc": cmin / cacc}
    if area_cm2:
        cox_a = cacc / area_cm2
        r["C/A (uF/cm2)"] = cox_a * 1e6
        r["CET (nm)"] = EPS0_CM * K_SIO2 / cox_a * 1e7
    r["V_mid (V)"] = _crossing(v, c, 0.5 * (cacc + cmin), from_left=acc_left)
    r["_cacc"], r["_cmin"], r["_accleft"] = cacc, cmin, acc_left
    if thin_film:
        r["_log"] = "Thin-film channel: bulk depletion analysis (N, VFB) not applicable; V_mid at (Cacc+Cmin)/2."
        return r
    if not area_cm2 or cmin / cacc > 0.8:
        r["_log"] = "No depletion modulation (Cmin/Cacc > 0.8) or no area: N and VFB skipped."
        return r
    es = eps_s_rel * EPS0_CM
    ni = NI_300K.get(round(eps_s_rel, 1), 9.65e9)
    n_cmin = n_from_cmin(cmin / area_cm2, cacc / area_cm2, eps_s_rel, T, ni)
    r["N_Cmin (cm^-3)"] = n_cmin
    # depletion = where 1/C² rises linearly with the steepest slope (accumulation and HF inversion are flat in 1/C²)
    y = 1.0 / c ** 2
    w = min(9, v.size if v.size % 2 else v.size - 1)
    ys = savgol_filter(y, w, 2) if w >= 5 else y
    slope = np.gradient(ys, v) * (1 if acc_left else -1)
    inside = (c < 0.9 * cacc) & (c > 1.1 * cmin)          # stay clear of the accumulation and inversion knees
    cand = inside & (slope > 0)
    win = slice(0, 0)
    runs, k = [], 0
    while k < cand.size:                                   # contiguous runs where 1/C² rises toward inversion
        if cand[k]:
            a = k
            while k + 1 < cand.size and cand[k + 1]:
                k += 1
            runs.append(slice(a, k + 1))
        k += 1
    if runs:
        main = max(runs, key=lambda s: s.stop - s.start)    # depletion is the longest such run
        seg = slope[main]
        ref = np.percentile(seg, 95)
        kpk = main.start + int(np.argmax(seg))
        band = np.zeros(slope.size, bool)
        band[main] = slope[main] >= 0.7 * ref
        win = _largest_run_containing(band, kpk)
    N, method = np.nan, ""
    npts = win.stop - win.start
    if npts >= 4:
        y = 1.0 / c[win] ** 2
        p = np.polyfit(v[win], y, 1)
        pred = np.polyval(p, v[win])
        r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        r["R² (1/C² fit)"] = r2
        if npts >= 5 and r2 >= 0.98:
            N = 2.0 / (Q * es * area_cm2 ** 2 * abs(p[0]))
            method = f"N from 1/C² slope over V = {v[win][0]:.2f}…{v[win][-1]:.2f} V (R² = {r2:.4f})"
    if not np.isfinite(N) and np.isfinite(n_cmin):
        N = n_cmin
        method = (f"N from Cmin (HF inversion, ni = {ni:.3g} cm⁻³): 1/C² window too short or not linear "
                  f"({npts} points)")
    if np.isfinite(N):
        LD = np.sqrt(es * thermal_voltage(T) / (Q * N))
        cfb = 1.0 / (1.0 / (cacc / area_cm2) + LD / es) * area_cm2
        r["N (cm^-3)"] = N
        r["CFB (F)"] = cfb
        r["VFB (V)"] = _crossing(v, c, cfb, from_left=acc_left)
        r["_log"] = f"{method}; VFB at CFB with eps_s = {eps_s_rel}, Cox taken as Cacc"
    else:
        r["_log"] = "No usable depletion window or Cmin plateau: N and VFB skipped."
    return r


def analyze_device(dev: Device, area_cm2: float | None, eps_s_rel: float = 11.7, T: float = 300.0,
                   f_pref: float = 1e5, opts: dict | None = None, thin_film: bool = False):
    sweeps = [sw for sw in dev.sweeps if {"V", "C"} <= set(sw.df.columns) and len(sw.df) >= 8]
    if not sweeps:
        return [], {"flags": ["no usable C–V sweep"]}
    by_f = {}
    for sw in sweeps:
        by_f.setdefault(sw.fixed.get("f", np.nan), []).append(sw)
    rows = []
    for f, sws in sorted(by_f.items(), key=lambda kv: kv[0] if np.isfinite(kv[0]) else 0):
        main = next((s for s in sws if s.direction == "up"), sws[0])
        v, c = _vc(main)
        r = analyze_sweep(v, c, area_cm2, eps_s_rel, T, thin_film)
        r = {"f (Hz)": f, "sweep": main.direction, **r}
        ret = next((s for s in sws if s.direction != main.direction), None)
        if ret is not None:
            cmid = 0.5 * (r["_cacc"] + r["_cmin"])
            v2, c2 = _vc(ret)
            va = _crossing(v, c, cmid, r["_accleft"])
            vb = _crossing(v2, c2, cmid, r["_accleft"])
            r["Hysteresis ΔV (V)"] = (vb - va) if main.direction == "up" else (va - vb)
        if "D" in main.df:
            dacc = float(np.nanmedian(main.df["D"].to_numpy(float)[np.argsort(-main.df["C"].to_numpy(float))[:5]]))
            r["D (acc)"] = dacc
        elif "G" in main.df and np.isfinite(f) and f > 0:
            g = main.df["G"].to_numpy(float)
            cc = main.df["C"].to_numpy(float)
            top = np.argsort(-cc)[:5]
            r["D (acc)"] = float(np.median(g[top] / (2 * np.pi * f * cc[top])))
        rows.append(r)
    summary = {"flags": []}
    fs = [r["f (Hz)"] for r in rows if np.isfinite(r["f (Hz)"])]
    if len(fs) >= 2:
        lo = next(r for r in rows if r["f (Hz)"] == min(fs))
        hi = next(r for r in rows if r["f (Hz)"] == max(fs))
        summary["Cacc dispersion (%)"] = 100 * (lo["_cacc"] - hi["_cacc"]) / hi["_cacc"]
        if np.isfinite(lo.get("V_mid (V)", np.nan)) and np.isfinite(hi.get("V_mid (V)", np.nan)):
            summary["ΔV_mid, f_max − f_min (V)"] = hi["V_mid (V)"] - lo["V_mid (V)"]
    ref = min(rows, key=lambda r: abs(np.log10(r["f (Hz)"] / f_pref)) if np.isfinite(r["f (Hz)"]) and r["f (Hz)"] > 0 else 9)
    summary["reference f (Hz)"] = ref["f (Hz)"]
    if ref["Cmin/Cacc"] > 0.8:
        summary["flags"].append("weak C modulation (Cmin/Cacc > 0.8): leaky or shorted?")
    if ref.get("D (acc)", 0) > 0.1:
        summary["flags"].append("high dissipation in accumulation (D > 0.1): leakage or series resistance")
    return rows, summary
