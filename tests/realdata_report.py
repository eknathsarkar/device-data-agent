"""Run the tool on a folder of real Keithley exports and print a summary per device family.
Also cross-checks against Keithley's own on-instrument VT (Formulator: VT = TANFITXINT(GATEV, DRAINI,
MAXPOS(GM)), GM = DIFF(DRAINI, GATEV)) where a file contains it.

Usage: python tests/realdata_report.py "<folder>"     (lab data is not part of the repository)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from dda import pipeline  # noqa: E402
from dda.extract_idvg import _deriv  # noqa: E402
from dda.io import devices_from_file, parse_file  # noqa: E402


def family(name: str) -> str:
    if "FinW" in name:
        return "Si FinFeFET Id–Vg"
    if name.startswith("IdVg W="):
        return "AOS MOSFET Id–Vg"
    if name.startswith("IdVd W="):
        return "AOS MOSFET Id–Vd"
    if name.startswith("vgs-id"):
        return "Si FinFET Id–Vg"
    if name.startswith("vds-id"):
        return "Si FinFET Id–Vd"
    if name.startswith("CV "):
        return "Si MOS C–V"
    if name.lower().startswith("cgg"):
        return "AOS C–V (Cgg)"
    return "other"


def keithley_vt_check(path: Path) -> list[dict]:
    """Recompute Keithley's VT from the exported GateV/DrainI/GM columns and compare with (a) Keithley's VT
    column and (b) this tool's max-gm tangent (Savitzky–Golay gm, same branch, no |Vd|/2 term)."""
    out = []
    sheets = pd.read_excel(path, sheet_name=None)
    for sn, df in sheets.items():
        if not {"GateV", "DrainI", "GM", "VT"} <= set(df.columns):
            continue
        vg, idr, gm = df["GateV"].to_numpy(float), df["DrainI"].to_numpy(float), pd.to_numeric(df["GM"], errors="coerce").to_numpy(float)
        vt_k = float(pd.to_numeric(df["VT"], errors="coerce").dropna().iloc[0])
        k = int(np.nanargmax(gm))
        vt_recomp = vg[k] - idr[k] / gm[k]
        # this tool: tangent at max gm on the same branch
        turn = int(np.argmax(vg))
        seg = slice(0, turn + 1) if k <= turn else slice(turn, len(vg))
        v, i = vg[seg], idr[seg]
        o = np.argsort(v)
        v, i = v[o], i[o]
        ism, g = _deriv(v, i, float(np.median(np.diff(v))))
        j = int(np.argmax(g))
        vt_tool = v[j] - ism[j] / g[j]
        out.append({"file": path.name, "run": sn, "branch": "forward" if k <= turn else "return",
                    "VT Keithley (V)": vt_k, "VT recomputed (V)": vt_recomp, "VT this tool (V)": vt_tool})
    return out


def main(folder: str):
    D = Path(folder)
    fe_bias = {"Data": {"Vd": 0.05}, "Append1": {"Vd": 0.05}}
    fams: dict = {}
    checks = []
    for p in sorted(D.iterdir()):
        if p.suffix.lower() not in (".xls", ".xlsx", ".csv", ".txt"):
            continue
        devs = devices_from_file(parse_file(p.name, p.read_bytes()), run_bias=fe_bias if "FinW" in p.name else None)
        fams.setdefault(family(p.name), []).extend(devs)
        if "--keithley-vt" in sys.argv and "FinW" in p.name:   # exploratory: Keithley's TANFIT is not fully specified
            checks += keithley_vt_check(p)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    summary = {}
    for fam, devs in fams.items():
        mt = devs[0].meas_type
        thin = "AOS" in fam
        geo = {d.name: {"W": d.geo.get("W_um"), "L": d.geo.get("L_um"),
                        "area": (d.geo.get("Area_um2") or 0) * 1e-8 or None, "thin_film": thin} for d in devs}
        rows, ddf, flags, logs = pipeline.analyze(devs, mt, geo, {})
        nflag = sum(1 for v in flags.values() if v)
        print("=" * 120)
        print(f"{fam}: {len(devs)} devices, type {mt}, physics flags on {nflag}")
        num = ddf.select_dtypes("number")
        med = num.median()
        print(med.to_string(float_format=lambda v: f"{v:.4g}"))
        for dname, fl in flags.items():
            if fl:
                print("   FLAG", dname, "→", "; ".join(fl))
        summary[fam] = (len(devs), med)
    if checks:
        c = pd.DataFrame(checks)
        c["Δ recomputed (mV)"] = 1e3 * (c["VT recomputed (V)"] - c["VT Keithley (V)"])
        c["Δ tool (mV)"] = 1e3 * (c["VT this tool (V)"] - c["VT Keithley (V)"])
        print("=" * 120)
        print(f"Keithley VT cross-check: {len(c)} runs")
        print(c.describe().loc[["mean", "std", "min", "max"], ["Δ recomputed (mV)", "Δ tool (mV)"]].to_string(float_format=lambda v: f"{v:.2f}"))
        print("median |Δ tool| (mV):", f"{np.median(np.abs(c['Δ tool (mV)'])):.2f}")
        c.to_csv(ROOT / "tests" / "_keithley_vt_check.csv", index=False)
    return summary


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/Test Data")
