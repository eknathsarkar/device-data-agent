"""Extraction checks against exact answers from the generating physics models.

Run:  python -m pytest -q   (or: python tests/test_extraction.py)
Each expected value is computed from the same model with the same criterion, so a pass means the
code implements the method correctly, independent of model-vs-method differences.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dda import extract_cv, extract_idvd, extract_idvg  # noqa: E402
from dda.io import devices_from_file, parse_file  # noqa: E402
from dda.synth import ekv_id, make_samples, moscap_cv  # noqa: E402
from dda.units import EPS0_CM, K_SIO2  # noqa: E402

SAMPLES = ROOT / "sample_data"
TRUTH = make_samples(SAMPLES)


def load(rel):
    p = SAMPLES / rel
    return devices_from_file(parse_file(p.name, p.read_bytes()))


def vcc(model_kw, vd, icrit, lo, hi, pol="n"):
    f = lambda vg: abs(ekv_id(vg, vd, pol=pol, **model_kw)) - icrit
    return brentq(f, lo, hi)


def test_idvg_nfet():
    dev = load("idvg_batch_B1500/nFET_D01.csv")[0]
    t = {k: v for k, v in TRUTH["nFET_D01"].items() if k != "note"}
    rows, summ = extract_idvg.analyze_device(dev, W_um=1.0, L_um=0.1)
    lin = next(r for r in rows if r["Vd (V)"] == 0.05)
    sat = next(r for r in rows if r["Vd (V)"] == 1.0)
    icrit = 1e-7 * 10
    exp_lin = vcc(t, 0.05, icrit, -0.5, 1.5)
    exp_sat = vcc(t, 1.0, icrit, -0.5, 1.5)
    assert abs(lin["Vth_cc (V)"] - exp_lin) < 0.005, (lin["Vth_cc (V)"], exp_lin)
    assert abs(sat["Vth_cc (V)"] - exp_sat) < 0.005
    assert abs(lin["SS_min (mV/dec)"] - t["ss_mv"]) / t["ss_mv"] < 0.03, lin["SS_min (mV/dec)"]
    assert abs(lin["SS_1dec (mV/dec)"] - t["ss_mv"]) / t["ss_mv"] < 0.03
    exp_dibl = 1e3 * (exp_lin - exp_sat) / 0.95
    assert abs(summ["DIBL (mV/V)"] - exp_dibl) < 3, (summ["DIBL (mV/V)"], exp_dibl)
    assert abs(lin["Vth_gm (V)"] - t["vth"]) < 0.05, (lin["Vth_gm (V)"], t["vth"])
    assert summ["polarity"] == "n" and not summ["flags"], summ["flags"]


def test_idvg_flags():
    leaky = load("idvg_batch_B1500/nFET_D07.csv")[0]
    _, s = extract_idvg.analyze_device(leaky, 1.0, 0.1)
    assert any("gate leakage" in f for f in s["flags"]), s["flags"]
    dead = load("idvg_batch_B1500/nFET_D09.csv")[0]
    _, s = extract_idvg.analyze_device(dead, 1.0, 0.1)
    assert any("switching" in f or "turn-on" in f for f in s["flags"]), s["flags"]


def test_fefet_memory_window():
    dev = load("FeFET_IdVg_Vd0p1.csv")[0]
    rows, _ = extract_idvg.analyze_device(dev, 1.0, 1.0)
    r = rows[0]
    assert abs(r["MW (V)"] - 0.8) < 0.02, r["MW (V)"]
    assert r["Hysteresis"].startswith("Vth lower on return")
    assert abs(r["SS_min (mV/dec)"] - 95) / 95 < 0.04, r["SS_min (mV/dec)"]


def test_pfet():
    dev = load("pFET_IdVg_K4200.xlsx")[0]
    rows, summ = extract_idvg.analyze_device(dev, 1.0, 0.1)
    assert summ["polarity"] == "p"
    lin = next(r for r in rows if r["Vd (V)"] == -0.05)
    kw = dict(vth=-0.35, ss_mv=78, beta=2e-4, dibl=0.05, vd_ref=0.05)
    exp = vcc(kw, -0.05, 1e-6, -1.5, 0.5, pol="p")
    assert abs(lin["Vth_cc (V)"] - exp) < 0.005, (lin["Vth_cc (V)"], exp)
    assert abs(lin["SS_min (mV/dec)"] - 78) / 78 < 0.03
    assert summ["DIBL (mV/V)"] > 0


def test_idvd_ron():
    dev = load("nFET_IdVd_K4200.xlsx")[0]
    rows, summ = extract_idvd.analyze_device(dev, W_um=1.0, L_um=0.1)
    assert len(rows) == 4 and summ["Vg for Ron (V)"] == 1.2
    h = 1e-6
    g0 = (ekv_id(1.2, h, vth=0.4, ss_mv=72, beta=4e-4, theta=0.3, lam=0.08)
          - ekv_id(1.2, 0.0, vth=0.4, ss_mv=72, beta=4e-4, theta=0.3, lam=0.08)) / h
    assert abs(summ["Ron (Ohm)"] * g0 - 1) < 0.03, (summ["Ron (Ohm)"], 1 / g0)


def cet_model(t, v):
    """CET of the model itself: the accumulation layer adds series capacitance, so CET > EOT even classically."""
    kw = {k: t[k] for k in ("N", "eot_nm", "vfb", "area_cm2")}
    kw["substrate"] = t.get("substrate", "p")
    cmax = moscap_cv(v, **kw).max()
    return EPS0_CM * K_SIO2 * t["area_cm2"] / cmax * 1e7


def test_cv_ptype():
    dev = load("MOSCAP_CV_multif.csv")[0]
    rows, summ = extract_cv.analyze_device(dev, area_cm2=1e-4)
    r = next(r for r in rows if r["f (Hz)"] == 1e5)
    t = TRUTH["CV"]
    assert r["accumulation"].endswith("(p-type)")
    exp_cet = cet_model(t, np.arange(-2.0, 1.505, 0.01))
    assert abs(r["CET (nm)"] - exp_cet) / exp_cet < 0.005, (r["CET (nm)"], exp_cet)
    assert r["CET (nm)"] > t["eot_nm"]
    assert abs(r["N (cm^-3)"] / t["N"] - 1) < 0.10, r["N (cm^-3)"]
    assert abs(r["VFB (V)"] - t["vfb"]) < 0.05, r["VFB (V)"]
    assert abs(r["Hysteresis ΔV (V)"] - 0.1) < 0.01, r["Hysteresis ΔV (V)"]
    assert abs(summ["Cacc dispersion (%)"] - 100 * (1.012 - 0.98) / 0.98) < 0.5, summ["Cacc dispersion (%)"]


def test_cv_ntype_keithley():
    dev = load("MOSCAP_CV_K4200_CVU.xlsx")[0]
    t = TRUTH["CV_CVU"]
    rows, _ = extract_cv.analyze_device(dev, area_cm2=t["area_cm2"])
    r = rows[0]
    assert r["accumulation"].endswith("(n-type)")
    assert abs(r["N (cm^-3)"] / t["N"] - 1) < 0.10, r["N (cm^-3)"]
    assert abs(r["VFB (V)"] - t["vfb"]) < 0.05, r["VFB (V)"]
    exp_cet = cet_model(t, np.arange(-1.5, 2.005, 0.02))
    assert abs(r["CET (nm)"] - exp_cet) / exp_cet < 0.005, (r["CET (nm)"], exp_cet)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL  {name}: {e}")
    sys.exit(1 if fails else 0)
