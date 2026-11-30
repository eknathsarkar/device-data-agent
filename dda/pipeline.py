"""Glue between devices, geometry, extraction and screening. Used by the app and the tests."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import extract_cv, extract_idvd, extract_idvg, extract_other, screen

KEY_PARAMS = {
    "IdVg": ["Vth_cc", "Vth_gm", "SS_min", "SS_1dec", "gm_max", "Ion", "Ioff", "Ion/Ioff", "Ig_max", "MW", "DIBL"],
    "IdVd": ["Id,sat", "gds", "ro", "Ron", "Ron·W"],
    "CV": ["C/A", "CET", "Cmin/Cacc", "V_mid", "N", "N_Cmin", "VFB", "Hysteresis ΔV", "D (acc)", "Cacc dispersion",
           "ΔV_mid, f_max − f_min"],
}
OUTLIER_COLS = {"IdVg": ["Vth_cc", "SS_min", "Ion"], "IdVd": ["Id,sat", "Ron"], "CV": ["C/A", "VFB"]}
LOG_PARAMS = ("Ion", "Ioff", "Ion/Ioff", "Id,sat", "N", "Ron", "ro")


def w_eff_um(geo: dict) -> float | None:
    """Effective width in µm. Planar: W. FinFET: Nfin·(2·Hfin + Wfin). GAA nanosheet: Nsheet·2·(Wsh + Tsh)."""
    s = geo.get("structure", "Planar")
    try:
        if s == "Planar":
            return float(geo["W"]) or None
        if s == "FinFET":
            return geo["Nfin"] * (2 * geo["Hfin"] + geo["Wfin"]) * 1e-3
        if s == "GAA nanosheet":
            return geo["Nsheet"] * 2 * (geo["Wsh"] + geo["Tsh"]) * 1e-3
    except (KeyError, TypeError):
        return None
    return None


def area_cm2(geo: dict) -> float | None:
    if geo.get("cap_shape") == "Circle (diameter)":
        d = geo.get("D_um") or 0
        a_um2 = math.pi * (d / 2) ** 2
    else:
        a_um2 = (geo.get("Lc_um") or 0) * (geo.get("Wc_um") or 0)
    return a_um2 * 1e-8 if a_um2 > 0 else None


def base_name(col: str) -> str:
    return col.split(" (")[0].split(" @")[0].strip()


def analyze(devices, mtype: str, geo_by_dev: dict, opts: dict):
    """Returns (rows_df, device_df, flags, logs).
    rows_df: one row per device and bias condition; device_df: one row per device (wide, with @condition suffixes)."""
    rows, dev_rows, flags, logs = [], [], {}, {}
    for d in devices:
        g = geo_by_dev.get(d.name, {})
        if mtype == "IdVg":
            r, s = extract_idvg.analyze_device(d, g.get("W"), g.get("L"), opts, opts.get("polarity") or None)
            cond = "Vd (V)"
        elif mtype == "IdVd":
            r, s = extract_idvd.analyze_device(d, g.get("W"), g.get("L"), opts)
            cond = "Vg (V)"
        elif mtype == "CV":
            r, s = extract_cv.analyze_device(d, g.get("area"), g.get("eps", opts.get("eps_s", 11.7)),
                                             opts.get("T", 300.0), opts.get("f_pref", 1e5), opts,
                                             thin_film=bool(g.get("thin_film")))
            cond = "f (Hz)"
        else:
            continue
        flags[d.name] = list(s.get("flags", []))
        logs[d.name] = [x for x in [rr.get("_log") for rr in r] + [s.get("_log")] + s.get("notes", []) if x]
        seen_c: dict = {}
        for rr in r:
            c = rr.get(cond)
            seen_c[c] = seen_c.get(c, 0) + 1
            run = seen_c[c]
            rows.append({"device": d.name, **({"run": run} if mtype == "IdVg" else {}),
                         **{k: v for k, v in rr.items() if not k.startswith("_")}})
        # summary row: which per-condition rows go in
        if mtype == "IdVd" and r:
            pick = [max(r, key=lambda rr: abs(rr.get(cond, 0)) if np.isfinite(rr.get(cond, np.nan)) else -1)]
        elif mtype == "CV" and r:
            fref = s.get("reference f (Hz)", opts.get("f_pref", 1e5))
            pick = [min(r, key=lambda rr: abs(np.log10(rr[cond] / fref)) if rr[cond] and np.isfinite(rr[cond]) else 99)]
        else:
            pick = r
        wide = {"device": d.name}
        counts: dict = {}
        for rr in pick:
            counts[rr.get(cond)] = counts.get(rr.get(cond), 0) + 1
        multi = len(pick) > 1
        idx: dict = {}
        for rr in pick:
            c = rr.get(cond)
            idx[c] = idx.get(c, 0) + 1
            tag = ""
            if multi and c is not None and np.isfinite(c):
                tag = f" @{cond.split(' ')[0]}={c:g}" + (f" #{idx[c]}" if counts[c] > 1 else "")
            elif mtype in ("IdVd", "CV") and c is not None and np.isfinite(c):
                tag = f" @{cond.split(' ')[0]}={c:g}"
            for k, v in rr.items():
                if k.startswith("_") or k in (cond, "sweep", "Hysteresis", "accumulation"):
                    continue
                if isinstance(v, (int, float, np.floating)):
                    wide[k + tag] = float(v)
        if mtype == "CV" and r:
            wide["accumulation"] = r[0].get("accumulation")
        for k, v in s.items():
            if k in ("flags", "notes", "polarity") or k.startswith("_"):
                continue
            wide[k] = v
        if "polarity" in s:
            wide["polarity"] = s["polarity"]
        dev_rows.append(wide)
    rows_df = pd.DataFrame(rows)
    dev_df = pd.DataFrame(dev_rows)
    return rows_df, dev_df, flags, logs


def screen_devices(devices, mtype: str, dev_df: pd.DataFrame, flags: dict, opts: dict, W_um=None,
                   group_of: dict | None = None):
    """Adds statistical outliers and curve-shape anomalies to the physics flags.
    Statistics are computed within batches (group_of: device -> batch key, e.g. the file layout),
    so unrelated devices uploaded together are not compared with each other."""
    out = {k: list(v) for k, v in flags.items()}
    if dev_df.empty:
        return out, {}
    group_of = group_of or {d.name: "all" for d in devices}
    cols = [c for c in dev_df.columns if base_name(c) in OUTLIER_COLS.get(mtype, [])]
    log_cols = tuple(c for c in cols if base_name(c) in LOG_PARAMS)
    scores = {}
    for grp in sorted(set(group_of.values()), key=str):
        members = [d for d in devices if group_of.get(d.name) == grp]
        sub = dev_df[dev_df["device"].isin([d.name for d in members])]
        if len(sub) >= 5:
            for k, v in screen.parameter_outliers(sub, cols, opts.get("z_thr", 3.5), 5, log_cols).items():
                out.setdefault(k, []).extend(v)
        s, c_flags = screen.curve_anomaly(members, mtype, W_um, opts.get("pca_k", 2), opts.get("z_thr", 3.5))
        scores.update(s)
        for k, v in c_flags.items():
            out.setdefault(k, []).extend(v)
    return out, scores


def summary_stats(dev_df: pd.DataFrame) -> pd.DataFrame:
    num = dev_df.select_dtypes("number")
    if num.empty:
        return pd.DataFrame()
    return pd.DataFrame({"median": num.median(), "mean": num.mean(), "σ": num.std(ddof=1), "n": num.count()})


def analyze_other(dev, plan: dict, geo: dict):
    a = plan.get("analysis", "none")
    if a == "PV":
        return extract_other.analyze_pv(dev, plan.get("x", "V"), plan.get("y", "P"), plan.get("thickness_nm"))
    if a == "IV":
        return extract_other.analyze_iv(dev, plan.get("x", "V"), plan.get("y", "I"), area_cm2(geo), plan.get("at_v", 1.0))
    return {}
