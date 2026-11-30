"""Physics-based synthetic data with known answers, written in real analyzer file layouts.

Transistors: EKV long-channel model (valid from subthreshold to strong inversion) with mobility
degradation, DIBL and channel-length modulation. Subthreshold swing is exactly n·(kT/q)·ln10.
MOS capacitor: exact surface-potential solution of Poisson's equation (p- or n-type substrate),
high-frequency approximation (C pinned at Cmin beyond strong inversion).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .units import EPS0_CM, K_SIO2, LN10, Q, thermal_voltage


# ----------------------------------------------------------------- transistor model
def ekv_id(vg, vd, vth=0.4, ss_mv=70.0, beta=4e-4, theta=0.3, lam=0.05, dibl=0.0, vd_ref=0.05,
           T=300.0, pol="n"):
    """Drain current (A). For pol='p' all voltages and the current are mirrored (vth given as negative)."""
    vg, vd = np.asarray(vg, float), np.asarray(vd, float)
    s = 1.0 if pol == "n" else -1.0
    vg_, vd_, vth_ = s * vg, s * vd, s * vth
    phit = thermal_voltage(T)
    n = ss_mv * 1e-3 / (phit * LN10)
    vth_eff = vth_ - dibl * (vd_ - vd_ref)
    vp = (vg_ - vth_eff) / n
    F = lambda u: np.logaddexp(0.0, u / 2.0) ** 2
    i_s = 2.0 * n * beta * phit ** 2
    vov = n * phit * np.logaddexp(0.0, (vg_ - vth_eff) / (n * phit))
    i = i_s * (F(vp / phit) - F((vp - vd_) / phit)) / (1.0 + theta * vov) * (1.0 + lam * np.abs(vd_))
    return s * i


def noisy(i, rng, rel=0.004, floor=3e-14):
    return i * (1.0 + rel * rng.standard_normal(np.shape(i))) + floor * rng.standard_normal(np.shape(i))


def idvg_double(vg_lo, vg_hi, step, vd, rng, mw=0.0, ig_scale=1e-12, **kw):
    """One double sweep (up then down). mw > 0 lowers Vth on the return sweep (ferroelectric-like)."""
    up = np.round(np.arange(vg_lo, vg_hi + step / 2, step), 6)
    dn = up[::-1]
    vth0 = kw.pop("vth", 0.4)
    i_up = ekv_id(up, vd, vth=vth0 + mw / 2, **kw)
    i_dn = ekv_id(dn, vd, vth=vth0 - mw / 2, **kw)
    vg = np.concatenate([up, dn])
    idd = noisy(np.concatenate([i_up, i_dn]), rng)
    ig = ig_scale * np.sinh(vg / 0.6) + 2e-14 * rng.standard_normal(vg.size)
    return vg, idd, ig


# ----------------------------------------------------------------- MOS capacitor model
def moscap_cv(v, N=1e17, eot_nm=2.0, vfb=-0.6, area_cm2=1e-4, eps_s=11.7, T=300.0, ni=1e10, substrate="p"):
    """High-frequency C–V (F) of an ideal MOS capacitor. Returns total capacitance."""
    v = np.asarray(v, float)
    phit = thermal_voltage(T)
    es = eps_s * EPS0_CM
    cox = K_SIO2 * EPS0_CM / (eot_nm * 1e-7)
    LD = np.sqrt(es * phit / (Q * N))
    phiB = phit * np.log(N / ni)
    psi = np.linspace(-0.7, 2 * phiB, 6000)          # p-type convention: psi < 0 accumulation
    u = psi / phit
    r = 0.0   # HF: minority carriers do not follow the AC signal, so only majority carriers + dopants respond
    F2 = np.exp(-u) + u - 1 + r * (np.exp(u) - u - 1)
    F = np.sqrt(np.maximum(F2, 1e-300))
    Qs = -np.sign(psi) * np.sqrt(2) * es * phit / LD * F
    num = 1 - np.exp(-u) + r * (np.exp(u) - 1)
    Cs = es / (np.sqrt(2) * LD) * np.abs(num) / F
    Cs[np.abs(u) < 1e-4] = es / LD
    vg = psi - Qs / cox                                 # relative to VFB, p-type
    C = 1.0 / (1.0 / cox + 1.0 / Cs)
    wmax = np.sqrt(2 * es * 2 * phiB / (Q * N))
    cmin = 1.0 / (1.0 / cox + wmax / es)
    vt = 2 * phiB + np.sqrt(2 * es * Q * N * 2 * phiB) / cox
    if substrate == "p":
        x = v - vfb
    else:                                               # n-type: mirror the bias axis
        x = -(v - vfb)
    c = np.interp(x, vg, C)
    c = np.where(x >= vt, cmin, c)
    return c * area_cm2


def pv_loop(v_amp=3.0, step=0.05, ps=25.0, ec=1.0, delta=0.45):
    up = np.round(np.arange(-v_amp, v_amp + step / 2, step), 6)
    dn = up[::-1]
    p_up = ps * np.tanh((up - ec) / delta)
    p_dn = ps * np.tanh((dn + ec) / delta)
    return np.concatenate([up, dn]), np.concatenate([p_up, p_dn])


# ----------------------------------------------------------------- writers (analyzer layouts)
def write_b1500_csv(path, title: str, names: list[str], cols: list[np.ndarray], dim1: int, dim2: int = 1):
    lines = [f"SetupTitle, {title}", "PrimitiveTest, I/V Sweep",
             "TestParameter, Channel.Unit, SMU1:HR, SMU2:HR, SMU3:HR",
             "TestParameter, Channel.IName, Id, Ig, Is", "TestParameter, Channel.VName, Vd, Vg, Vs",
             f"Dimension1, {', '.join([str(dim1)] * len(names))}",
             f"Dimension2, {', '.join([str(dim2)] * len(names))}",
             "DataName, " + ", ".join(names)]
    for row in zip(*cols):
        lines.append("DataValue, " + ", ".join(f"{v:.6E}" for v in row))
    Path(path).write_text("\n".join(lines) + "\n")


def write_keithley_xlsx(path, data: pd.DataFrame, settings: dict | None = None):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        data.to_excel(xw, sheet_name="Run1", index=False)
        pd.DataFrame(list((settings or {"Test": "synthetic"}).items())).to_excel(
            xw, sheet_name="Settings", index=False, header=False)


# ----------------------------------------------------------------- sample set used for tests and the demo
def make_samples(out_dir: str | Path, seed: int = 7) -> dict:
    """Write the demo/test files. Returns the ground-truth parameters used."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    truth = {}

    # 1) Batch of 10 n-FETs, B1500 CSV, Vd = 0.05 V and 1.0 V double sweeps (W = 1 um, L = 0.1 um)
    batch = out / "idvg_batch_B1500"
    batch.mkdir(exist_ok=True)
    for k in range(1, 11):
        vth = 0.40 + 0.025 * rng.standard_normal()
        ss = 72 + 3 * rng.standard_normal()
        kw = dict(vth=vth, ss_mv=ss, beta=4e-4, theta=0.3, dibl=0.06)
        ig_scale = 1e-12
        note = "nominal"
        if k == 7:                                     # leaky gate
            ig_scale, note = 2e-6, "gate leakage"
        if k == 9:                                     # does not turn off
            kw.update(vth=-2.5, ss_mv=600)
            note = "non-switching"
        vg_all, id_all, ig_all, vd_all = [], [], [], []
        for vd in (0.05, 1.0):
            vg, idd, ig = idvg_double(-0.5, 1.5, 0.01, vd, rng, mw=0.0, ig_scale=ig_scale, **kw)
            vg_all.append(vg); id_all.append(idd); ig_all.append(ig); vd_all.append(np.full(vg.size, vd))
        cols = [np.concatenate(vg_all), np.concatenate(id_all), np.concatenate(ig_all), np.concatenate(vd_all)]
        write_b1500_csv(batch / f"nFET_D{k:02d}.csv", f"IdVg_D{k:02d}", ["Vg", "Id", "Ig", "Vd"], cols,
                        dim1=len(vg_all[0]), dim2=2)
        truth[f"nFET_D{k:02d}"] = {**kw, "note": note}

    # 2) FeFET-like double sweep with a 0.8 V memory window, generic CSV with units in headers
    vg, idd, ig = idvg_double(-2.0, 3.0, 0.02, 0.1, rng, mw=0.8, vth=0.6, ss_mv=95, beta=2e-5, theta=0.2)
    pd.DataFrame({"Vg (V)": vg, "Id (A)": idd, "Ig (A)": ig}).to_csv(out / "FeFET_IdVg_Vd0p1.csv", index=False)
    truth["FeFET"] = {"mw": 0.8, "vth": 0.6, "ss_mv": 95}

    # 3) p-FET transfer curve, Keithley 4200 (Clarius-style stacked columns) xlsx
    rows = []
    for vd in (-0.05, -1.0):
        vgs = np.round(np.arange(0.5, -1.5 - 0.005, -0.01), 6)
        i = noisy(ekv_id(vgs, vd, vth=-0.35, ss_mv=78, beta=2e-4, pol="p", dibl=0.05, vd_ref=0.05), rng)
        for a, b in zip(vgs, i):
            rows.append({"GateV": a, "DrainI": b, "DrainV": vd, "GateI": 1e-13 * rng.standard_normal()})
    write_keithley_xlsx(out / "pFET_IdVg_K4200.xlsx", pd.DataFrame(rows), {"Test": "pfet-vgs-id"})
    truth["pFET"] = {"vth": -0.35, "ss_mv": 78}

    # 4) n-FET output curves, Keithley KITE-style wide layout (DrainI(1), DrainV(1), GateV(1), ...)
    vds = np.round(np.arange(0, 1.2 + 0.005, 0.02), 6)
    data = {}
    for g, vgv in enumerate([0.6, 0.8, 1.0, 1.2], start=1):
        data[f"DrainV({g})"] = vds
        data[f"DrainI({g})"] = noisy(ekv_id(vgv, vds, vth=0.4, ss_mv=72, beta=4e-4, theta=0.3, lam=0.08), rng)
        data[f"GateV({g})"] = np.full(vds.size, vgv)
    write_keithley_xlsx(out / "nFET_IdVd_K4200.xlsx", pd.DataFrame(data), {"Test": "vds-id"})
    truth["IdVd"] = {"vth": 0.4, "beta": 4e-4, "theta": 0.3}

    # 5) MOSCAP C–V, multi-frequency + double sweep at 100 kHz, generic CSV (stacked)
    v = np.round(np.arange(-2.0, 1.5 + 0.005, 0.01), 6)
    area = 1e-4                                         # 100 um x 100 um
    base = dict(N=1e17, eot_nm=2.0, vfb=-0.6, area_cm2=area)
    parts = []
    for f, disp in ((1e4, 0.012), (1e5, 0.0), (1e6, -0.02)):
        c = moscap_cv(v, **base)
        c = c * (1 + disp * (c / c.max()) ** 2)
        c_meas = c * (1 + 0.001 * rng.standard_normal(c.size))
        g = 0.01 * 2 * np.pi * f * c_meas
        parts.append(pd.DataFrame({"V (V)": v, "Cp (F)": c_meas, "G (S)": g, "Freq (Hz)": f}))
        if f == 1e5:                                    # return sweep shifted by +0.1 V
            vr = v[::-1]
            cr = moscap_cv(vr - 0.1, **base) * (1 + 0.001 * rng.standard_normal(vr.size))
            parts.append(pd.DataFrame({"V (V)": vr, "Cp (F)": cr, "G (S)": 0.01 * 2 * np.pi * f * cr, "Freq (Hz)": f}))
    pd.concat(parts).to_csv(out / "MOSCAP_CV_multif.csv", index=False)
    truth["CV"] = {**base, "hysteresis": 0.1}

    # 6) Keithley CVU-style C–V (DCV_AB, Cp_AB, Gp_AB, F_AB)
    v2 = np.round(np.arange(-1.5, 2.0 + 0.005, 0.02), 6)
    c2 = moscap_cv(v2, N=3e17, eot_nm=1.2, vfb=0.3, area_cm2=2.5e-5, substrate="n")
    write_keithley_xlsx(out / "MOSCAP_CV_K4200_CVU.xlsx",
                        pd.DataFrame({"DCV_AB": v2, "Cp_AB": c2, "Gp_AB": 0.01 * 2 * np.pi * 1e5 * c2, "F_AB": 1e5}),
                        {"Test": "cvsweep"})
    truth["CV_CVU"] = {"N": 3e17, "eot_nm": 1.2, "vfb": 0.3, "area_cm2": 2.5e-5, "substrate": "n"}

    # 7) Ferroelectric P–V loop (for the "Other: describe in words" path)
    vv, pp = pv_loop()
    pd.DataFrame({"V (V)": vv, "P (uC/cm2)": pp}).to_csv(out / "FeCap_PV_loop.csv", index=False)
    truth["PV"] = {"ps": 25.0, "ec": 1.0}
    return truth
