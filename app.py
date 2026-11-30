"""Device Data Agent — from raw parameter-analyzer files to extracted parameters and publication figures.

Run locally:   streamlit run app.py
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dda import io as dio
from dda import llm, origin, pipeline, plots
from dda.units import SEMICONDUCTOR_EPS

ROOT = Path(__file__).parent
TEMPLATES = ROOT / "templates"
SAMPLES = ROOT / "sample_data"
TYPE_LABELS = {"IdVg": "Id–Vg (transfer)", "IdVd": "Id–Vd (output)", "CV": "C–V", "Other": "Other (describe in words)"}
SHORT = {"IdVg": "Id–Vg", "IdVd": "Id–Vd", "CV": "C–V", "Other": "Other"}
CANON_OPTIONS = ["ignore", "Vg", "Vd", "Vs", "Vb", "Id", "Ig", "Is", "Ib", "V", "I", "C", "G", "D", "f", "P", "t"]
NUM = st.column_config.NumberColumn(format="%.4g")

st.set_page_config(page_title="Device Data Agent", page_icon=":material/bolt:", layout="wide")
ss = st.session_state
for k, v in {"files": {}, "cfg": {}, "log": [], "keep": {}, "dev_geo": {}, "upl": 0}.items():
    ss.setdefault(k, v)
ss.setdefault("geo", {"structure": "Planar", "L": 0.1, "W": 1.0, "Hfin": 50.0, "Wfin": 6.0, "Nfin": 2,
                      "Wsh": 30.0, "Tsh": 5.0, "Nsheet": 3, "cap_shape": "Square / rectangle (L × W)",
                      "Lc_um": 100.0, "Wc_um": 100.0, "D_um": 100.0, "semi": "Si", "eps": 11.7, "polarity": "auto"})


ss.setdefault("log_keys", set())


def log(step: str, msg: str):
    """Append once per distinct (step, message); reruns do not duplicate entries."""
    if (step, msg) in ss.log_keys:
        return
    ss.log_keys.add((step, msg))
    ss.log.append((time.strftime("%H:%M:%S"), step, msg))


@st.cache_data(show_spinner=False)
def parse_cached(name: str, data: bytes):
    return dio.parse_file(name, data, TEMPLATES)


def default_plan(cols: list[str]) -> dict:
    if "P" in cols:
        return {"x": "V", "y": "P", "y_scale": "linear", "abs_y": False, "x_label": "V (V)",
                "y_label": "P (µC/cm²)", "analysis": "PV", "notes": "Guessed from a polarization column."}
    if {"I", "V"} <= set(cols):
        return {"x": "V", "y": "I", "y_scale": "log", "abs_y": True, "x_label": "V (V)", "y_label": "|I| (A)",
                "analysis": "IV", "notes": "Guessed: two-terminal I–V."}
    x = cols[0] if cols else ""
    y = cols[1] if len(cols) > 1 else x
    return {"x": x, "y": y, "y_scale": "linear", "abs_y": False, "x_label": x, "y_label": y,
            "analysis": "none", "notes": "No known columns; plot only."}


def init_cfg(pf):
    if pf.signature in ss.cfg:
        return
    tpl = pf.template or {}
    devs = dio.devices_from_file(pf, tpl.get("meas_type"), tpl.get("wide_mode"), tpl.get("overrides"), tpl.get("units"))
    mt = tpl.get("meas_type") or (devs[0].meas_type if devs else "Other")
    ss.cfg[pf.signature] = {"meas_type": mt, "overrides": tpl.get("overrides", {}), "units": tpl.get("units", {}),
                            "wide_mode": tpl.get("wide_mode"), "desc": tpl.get("desc", ""), "plan": tpl.get("plan"),
                            "map_ver": 0, "guess": devs[0].notes[1] if devs else "no table found"}
    if tpl:
        log("Format memory", f"{pf.name}: matched saved template {pf.signature}")
    log("Identify", f"{pf.name}: {pf.fmt}. {ss.cfg[pf.signature]['guess']}")


def build_devices() -> dict:
    out = {k: [] for k in TYPE_LABELS}
    names = set()
    for name, data in ss.files.items():
        pf = parse_cached(name, data)
        init_cfg(pf)
        c = ss.cfg[pf.signature]
        plan = c.get("plan") or {}
        x = plan.get("x") if c["meas_type"] == "Other" and plan.get("x") else None
        try:
            devs = dio.devices_from_file(pf, c["meas_type"], c.get("wide_mode"), c.get("overrides"), c.get("units"), x=x)
        except Exception as exc:                      # keep the app alive on odd files
            log("Error", f"{name}: {exc}")
            continue
        for d in devs:
            base, k = d.name, 2
            while d.name in names:
                d.name = f"{base} ({k})"
                k += 1
            names.add(d.name)
            d.sig = pf.signature
            out[c["meas_type"]].append(d)
    return out


def load_demo():
    picks = sorted((SAMPLES / "idvg_batch_B1500").glob("*.csv")) + [
        SAMPLES / n for n in ("FeFET_IdVg_Vd0p1.csv", "pFET_IdVg_K4200.xlsx", "nFET_IdVd_K4200.xlsx",
                              "MOSCAP_CV_multif.csv", "MOSCAP_CV_K4200_CVU.xlsx", "FeCap_PV_loop.csv")]
    for p in picks:
        if p.exists():
            ss.files[p.name] = p.read_bytes()
    log("Upload", f"Loaded {len(picks)} demo files (synthetic, physics-based)")


def geo_by_dev(devs) -> dict:
    g = ss.geo
    weff, area = pipeline.w_eff_um(g), pipeline.area_cm2(g)
    out = {}
    for d in devs:
        o = ss.dev_geo.get(d.name, {})
        out[d.name] = {"W": o.get("W") or weff, "L": o.get("L") or g["L"],
                       "area": (o["Area_um2"] * 1e-8) if o.get("Area_um2") else area}
    return out


def opts() -> dict:
    o = dict(ss.get("opts", {}))
    o["eps_s"] = ss.geo["eps"]
    o["polarity"] = None if ss.geo["polarity"] == "auto" else ss.geo["polarity"]
    return o


def pick_cols(df: pd.DataFrame, bases: list[str]) -> list[str]:
    """For each base parameter pick the plain column or the one at the largest |bias| suffix."""
    cols = []
    for b in bases:
        cands = [c for c in df.columns if pipeline.base_name(c) == b]
        if not cands:
            continue
        def bias(c):
            try:
                return abs(float(c.split("=")[-1]))
            except ValueError:
                return -1
        cols.append(max(cands, key=bias))
    return cols


def run_type(mt, devs):
    return pipeline.analyze(devs, mt, geo_by_dev(devs), opts())


def fmt_cols(df: pd.DataFrame, skip=("device", "substrate", "polarity")) -> dict:
    """Scientific format for columns whose typical magnitude is very small or very large."""
    cfg = {}
    for c in df.columns:
        if c in skip or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        v = np.abs(df[c].to_numpy(float))
        v = v[np.isfinite(v) & (v > 0)]
        med = np.median(v) if v.size else 1.0
        cfg[c] = st.column_config.NumberColumn(format="%.3e" if (med < 1e-3 or med >= 1e5) else "%.4g")
    return cfg


def batches(devs) -> list[tuple[str, list]]:
    """Group devices by file layout (one measurement batch per layout)."""
    groups: dict = {}
    for d in devs:
        groups.setdefault(getattr(d, "sig", "all"), []).append(d)
    out = []
    for sig, ds in groups.items():
        fmt = ds[0].fmt
        label = f"{fmt} · {len(ds)} device(s)" + (f" · e.g. {ds[0].name}" if len(ds) > 1 else f" · {ds[0].name}")
        out.append((label, ds))
    return out


def to_xlsx(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


# ======================================================================== sidebar
with st.sidebar:
    st.title("Device Data Agent")
    st.caption("Raw parameter-analyzer files → identified, screened, extracted → publication figures.")
    c1, c2 = st.columns(2)
    if c1.button("Load demo", width="stretch", type="primary", help="Synthetic, physics-based files in real analyzer layouts"):
        load_demo()
    if c2.button("Clear", width="stretch"):
        for k in ("files", "cfg", "keep", "dev_geo"):
            ss[k] = {}
        ss.log, ss.log_keys = [], set()
        ss.upl += 1
        for k in [k for k in ss.keys() if k.startswith(("mt_", "wm_", "map_", "keep_", "px_", "py_", "ps_", "pa_", "pt_", "pv_"))]:
            del ss[k]
        st.rerun()
    with st.expander("Extraction settings"):
        o = {}
        o["T"] = st.number_input("Temperature (K)", value=300.0, min_value=1.0)
        o["I0"] = st.number_input("Vth,cc criterion I0 (A); Id = I0·W/L", value=1e-7, format="%.1e", min_value=1e-15)
        o["lin_vd"] = st.number_input("Linear region if |Vd| ≤ (V)", value=0.2, min_value=0.0)
        o["onoff_mode"] = st.selectbox("Ion / Ioff definition", ["max/min", "at Vg"],
                                       help="max/min: largest and smallest |Id| in the sweep. at Vg: |Id| at the voltages below.")
        if o["onoff_mode"] == "at Vg":
            o["vg_on"] = st.number_input("Vg for Ion (V)", value=1.0)
            o["vg_off"] = st.number_input("Vg for Ioff (V)", value=0.0)
        o["min_onoff"] = st.number_input("Flag if Ion/Ioff below", value=1e3, format="%.0e", min_value=1.0)
        o["z_thr"] = st.number_input("Outlier threshold |M| (modified z)", value=3.5, min_value=1.0)
        o["f_pref"] = st.number_input("C–V reference frequency (Hz)", value=1e5, format="%.0e", min_value=1.0)
        o["lin_window"] = st.number_input("Ron fit window |Vd| ≤ (V)", value=0.1, min_value=0.01)
        ss.opts = o
    with st.expander("AI assistant (optional)"):
        typed = st.text_input("Anthropic API key", type="password", help="Kept only in this browser session.")
        ss.model = st.text_input("Model", value=ss.get("model", llm.DEFAULT_MODEL))
        ss.key = llm.get_key(typed or None)
        st.caption("Key found: AI mapping and description interpretation are on." if ss.key else
                   "No key: rule-based format detection and manual planning (everything else works).")
    st.caption("Numbers come only from deterministic, logged methods; the AI only proposes mappings and plans.")

# ======================================================================== main
tabs = st.tabs(["1 · Upload & identify", "2 · Geometry", "3 · Screen", "4 · Extract", "5 · Publish", "Agent log"])

# ---------------------------------------------------------------- tab 1
with tabs[0]:
    up = st.file_uploader("Drop raw parameter-analyzer exports (Keysight B1500 CSV, Keithley 4200 XLS/XLSX, any CSV/TXT table)",
                          accept_multiple_files=True, type=["csv", "txt", "dat", "xls", "xlsx"], key=f"up{ss.upl}")
    for f in up or []:
        if f.name not in ss.files:
            ss.files[f.name] = f.getvalue()
            log("Upload", f"{f.name} ({len(ss.files[f.name]) / 1024:.0f} kB)")
    if not ss.files:
        st.info("Upload files or press **Load demo** in the sidebar. The agent detects the file layout and "
                "measurement type; you confirm, add geometry, screen devices, pick parameters and export figures.")
    else:
        groups: dict = {}
        for name, data in ss.files.items():
            pf = parse_cached(name, data)
            init_cfg(pf)
            groups.setdefault(pf.signature, []).append(pf)
        devices = build_devices()
        counts = ", ".join(f"{len(v)} {SHORT[k]}" for k, v in devices.items() if v)
        st.success(f"{len(ss.files)} files → {sum(len(v) for v in devices.values())} devices ({counts}). "
                   f"{len(groups)} distinct file layouts. Check each layout below.")
        for sig, pfs in groups.items():
            pf0, c = pfs[0], ss.cfg[sig]
            names = ", ".join(p.name for p in pfs[:3]) + (f" … (+{len(pfs) - 3})" if len(pfs) > 3 else "")
            with st.expander(f"**{SHORT[c['meas_type']]}** · {pf0.fmt} · {len(pfs)} file(s): {names}", expanded=len(groups) <= 3):
                left, right = st.columns([1, 2], gap="large")
                with left:
                    ss.setdefault(f"mt_{sig}", c["meas_type"])
                    mt = st.radio("Measurement type", list(TYPE_LABELS), format_func=TYPE_LABELS.get, key=f"mt_{sig}")
                    st.caption(f"Agent: {c['guess']}")
                    if mt != c["meas_type"]:
                        c["meas_type"] = mt
                        log("Identify", f"User set {SHORT[mt]} for layout of {pf0.name}")
                        st.rerun()
                    maps_now = dio.map_headers(pf0.headers, c.get("overrides"), c.get("units"))
                    if any(m.group is not None for m in maps_now if m.canonical):
                        ss.setdefault(f"wm_{sig}", c.get("wide_mode") or "steps")
                        wm = st.radio("Numbered column groups are", ["steps", "devices"], key=f"wm_{sig}",
                                      format_func={"steps": "bias steps of one device", "devices": "separate devices"}.get)
                        if wm != c.get("wide_mode"):
                            c["wide_mode"] = wm
                            st.rerun()
                    if mt == "Other":
                        desc = st.text_area("Describe the measurement", value=c.get("desc", ""), key=f"desc_{sig}",
                                            placeholder="e.g. P–V hysteresis loop of a 10 nm HZO capacitor at 1 kHz")
                        c["desc"] = desc
                        if st.button("AI: interpret description", key=f"plan_{sig}", disabled=not (ss.key and desc)):
                            try:
                                cols = [m.canonical or m.header for m in maps_now if m.canonical]
                                with st.spinner("Asking the model…"):
                                    c["plan"] = llm.propose_plan(desc, cols, pf0.preview_text(), ss.key, ss.model)
                                log("AI plan", f"{pf0.name}: {c['plan'].get('analysis')} — {c['plan'].get('notes')}")
                                for k in [k for k in ss.keys() if k.startswith(("px_", "py_", "ps_", "pa_", "pt_", "pv_"))]:
                                    del ss[k]                 # plan widgets re-initialise from the new plan
                                st.rerun()
                            except Exception as exc:
                                st.error(f"AI call failed: {exc}")
                with right:
                    auto = dio.map_headers(pf0.headers)
                    sample = {}
                    t0 = pf0.tables[0] if pf0.tables else None
                    if t0 is not None and len(t0.values):
                        sample = {h: t0.values[0, k] for k, h in enumerate(t0.headers)}
                    base = pd.DataFrame({"Column": [m.header for m in maps_now],
                                         "Maps to": [m.canonical or "ignore" for m in maps_now],
                                         "Unit": [m.unit for m in maps_now],
                                         "First value": [sample.get(m.header, np.nan) for m in maps_now]})
                    edited = st.data_editor(base, key=f"map_{sig}_{c['map_ver']}", hide_index=True, width="stretch",
                                            disabled=["Column", "First value"],
                                            column_config={"Maps to": st.column_config.SelectboxColumn(options=CANON_OPTIONS, required=True),
                                                           "Unit": st.column_config.TextColumn(help="e.g. A, uA, V, mV, F, pF, Hz (blank = SI)"),
                                                           "First value": NUM})
                    ov, un = {}, {}
                    for (_, row), a in zip(edited.iterrows(), auto):
                        canon = None if row["Maps to"] == "ignore" else row["Maps to"]
                        if canon != a.canonical:
                            ov[a.header] = canon or ""
                        if (row["Unit"] or "") != a.unit:
                            un[a.header] = row["Unit"] or ""
                    if ov != c.get("overrides", {}) or un != c.get("units", {}):
                        c["overrides"], c["units"] = ov, un
                        log("Mapping", f"{pf0.name}: user edited mapping {ov or ''} {un or ''}".strip())
                        st.rerun()
                    b1, b2, b3 = st.columns(3)
                    if b1.button("AI: propose mapping", key=f"ai_{sig}", disabled=not ss.key, width="stretch"):
                        try:
                            with st.spinner("Asking the model…"):
                                res = llm.propose_mapping(pf0.name, pf0.preview_text(), ss.key, ss.model)
                            c["overrides"] = {col["header"]: ("" if col["canonical"] == "ignore" else col["canonical"])
                                              for col in res.get("columns", []) if col.get("header") in pf0.headers}
                            c["units"] = {col["header"]: col.get("unit", "") for col in res.get("columns", [])
                                          if col.get("header") in pf0.headers and col.get("unit")}
                            c["meas_type"] = res.get("measurement_type", c["meas_type"])
                            ss[f"mt_{sig}"] = c["meas_type"]           # keep the bound radio in step
                            c["map_ver"] += 1
                            log("AI mapping", f"{pf0.name}: {res.get('reasoning', '')}")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"AI call failed: {exc}")
                    tpl = {"name": pf0.name, "fmt": pf0.fmt, "headers": pf0.headers, "meas_type": c["meas_type"],
                           "overrides": c.get("overrides", {}), "units": c.get("units", {}), "wide_mode": c.get("wide_mode"),
                           "desc": c.get("desc", ""), "plan": c.get("plan")}
                    if b2.button("Save as template", key=f"tpl_{sig}", width="stretch",
                                 help="Next file with the same headers is recognised automatically."):
                        try:
                            dio.save_template(sig, tpl, TEMPLATES)
                            log("Format memory", f"Saved template {sig} from {pf0.name}")
                            st.toast("Template saved")
                        except OSError as exc:
                            st.error(f"Could not save: {exc}")
                    b3.download_button("Template JSON", json.dumps(tpl, indent=2), file_name=f"{sig}.json",
                                       key=f"tpldl_{sig}", width="stretch")
                devs_here = [d for v in devices.values() for d in v if getattr(d, "sig", None) == sig]
                if devs_here:
                    st.dataframe(pd.DataFrame({"Device": [d.name for d in devs_here],
                                               "Sweeps": [len(d.sweeps) for d in devs_here],
                                               "Conditions": ["; ".join(sorted({s.label() for s in d.sweeps}))[:120] for d in devs_here]}),
                                 hide_index=True, width="stretch", height=min(38 * (len(devs_here) + 1), 250))

devices = build_devices() if ss.files else {k: [] for k in TYPE_LABELS}
present = [k for k, v in devices.items() if v]

# ---------------------------------------------------------------- tab 2
def bound(where, widget: str, label: str, name: str, **kw):
    """Widget bound to ss.geo[name] through its own session key (no value resets on reruns)."""
    key = f"g_{name}"
    ss.setdefault(key, ss.geo[name])
    ss.geo[name] = getattr(where, widget)(label, key=key, **kw)
    return ss.geo[name]


with tabs[1]:
    g = ss.geo
    if not present:
        st.info("Load data first.")
    if any(t in present for t in ("IdVg", "IdVd")):
        st.subheader("Transistors")
        bound(st, "radio", "Structure", "structure", options=["Planar", "FinFET", "GAA nanosheet"], horizontal=True)
        cols = st.columns(4)
        bound(cols[0], "number_input", "Gate length L (µm)", "L", min_value=1e-4, format="%.4g")
        if g["structure"] == "Planar":
            bound(cols[1], "number_input", "Width W (µm)", "W", min_value=1e-4, format="%.4g")
            formula = "W_eff = W"
        elif g["structure"] == "FinFET":
            bound(cols[1], "number_input", "Fin height (nm)", "Hfin", min_value=0.1)
            bound(cols[2], "number_input", "Fin width (nm)", "Wfin", min_value=0.1)
            bound(cols[3], "number_input", "Number of fins", "Nfin", min_value=1, step=1)
            formula = "W_eff = N_fin · (2·H_fin + W_fin)"
        else:
            bound(cols[1], "number_input", "Sheet width (nm)", "Wsh", min_value=0.1)
            bound(cols[2], "number_input", "Sheet thickness (nm)", "Tsh", min_value=0.1)
            bound(cols[3], "number_input", "Number of sheets", "Nsheet", min_value=1, step=1)
            formula = "W_eff = N_sheet · 2 · (W_sheet + T_sheet)"
        weff = pipeline.w_eff_um(g)
        st.markdown(f"**W_eff = {weff:.4g} µm**  ·  W/L = {weff / g['L']:.4g}  ·  {formula}. "
                    "Currents are reported per µm of W_eff; Vth,cc uses Id = I0·W_eff/L.")
        bound(st, "radio", "Polarity", "polarity", options=["auto", "n", "p"], horizontal=True)
    if any(t in present for t in ("CV", "Other")):
        st.subheader("Capacitors")
        bound(st, "radio", "Electrode", "cap_shape", options=["Square / rectangle (L × W)", "Circle (diameter)"], horizontal=True)
        cols = st.columns(4)
        if g["cap_shape"].startswith("Circle"):
            bound(cols[0], "number_input", "Diameter (µm)", "D_um", min_value=0.01)
        else:
            bound(cols[0], "number_input", "L (µm)", "Lc_um", min_value=0.01)
            bound(cols[1], "number_input", "W (µm)", "Wc_um", min_value=0.01)
        bound(cols[2], "selectbox", "Semiconductor", "semi", options=list(SEMICONDUCTOR_EPS) + ["custom"])
        if g["semi"] == "custom":
            bound(cols[3], "number_input", "ε_s (relative)", "eps", min_value=1.0)
        else:
            g["eps"] = SEMICONDUCTOR_EPS[g["semi"]]
            cols[3].metric("ε_s", f"{g['eps']}")
        a = pipeline.area_cm2(g)
        st.markdown(f"**Area = {a * 1e8:.4g} µm² = {a:.3e} cm²** · ε_s = {g['eps']} (used for doping and V_FB).")
    if present:
        with st.expander("Per-device geometry (optional, overrides the values above)"):
            alld = [d for t in present for d in devices[t]]
            base = pd.DataFrame({"Device": [d.name for d in alld],
                                 "W": [ss.dev_geo.get(d.name, {}).get("W") for d in alld],
                                 "L": [ss.dev_geo.get(d.name, {}).get("L") for d in alld],
                                 "Area_um2": [ss.dev_geo.get(d.name, {}).get("Area_um2") for d in alld]})
            ed = st.data_editor(base, hide_index=True, disabled=["Device"], width="stretch",
                                key=f"devgeo_{abs(hash(tuple(base['Device']))) % 10**8}",
                                column_config={"W": st.column_config.NumberColumn("W_eff (µm)"),
                                               "L": st.column_config.NumberColumn("L (µm)"),
                                               "Area_um2": st.column_config.NumberColumn("Area (µm²)")})
            ss.dev_geo = {r["Device"]: {k: (None if pd.isna(r[k]) else float(r[k])) for k in ("W", "L", "Area_um2")}
                          for _, r in ed.iterrows()}

# ---------------------------------------------------------------- tab 3
screen_results = {}
with tabs[2]:
    if not present:
        st.info("Load data first.")
    for mt in present:
        devs = devices[mt]
        st.subheader(f"{SHORT[mt]} · {len(devs)} device(s)")
        if mt == "Other":
            for d in devs:
                c = ss.cfg[d.sig]
                cols_av = [col for col in d.data.columns if not col.startswith("_")]
                plan = c.get("plan") or default_plan(cols_av)
                c["plan"] = plan
                p1, p2, p3, p4, p5 = st.columns(5)
                plan["x"] = p1.selectbox("x", cols_av, index=cols_av.index(plan["x"]) if plan.get("x") in cols_av else 0, key=f"px_{d.name}")
                plan["y"] = p2.selectbox("y", cols_av, index=cols_av.index(plan["y"]) if plan.get("y") in cols_av else min(1, len(cols_av) - 1), key=f"py_{d.name}")
                plan["y_scale"] = p3.selectbox("y scale", ["linear", "log"], index=["linear", "log"].index(plan.get("y_scale", "linear")), key=f"ps_{d.name}")
                plan["analysis"] = p4.selectbox("Analysis", ["none", "PV", "IV"], index=["none", "PV", "IV"].index(plan.get("analysis", "none")),
                                                format_func={"none": "plot only", "PV": "P–V loop (Pr, Vc)", "IV": "I–V leakage (J)"}.get, key=f"pa_{d.name}")
                if plan["analysis"] == "PV":
                    plan["thickness_nm"] = p5.number_input("Thickness (nm)", value=float(plan.get("thickness_nm") or 10.0), key=f"pt_{d.name}")
                elif plan["analysis"] == "IV":
                    plan["at_v"] = p5.number_input("J at V =", value=float(plan.get("at_v") or 1.0), key=f"pv_{d.name}")
                plan["abs_y"] = plan["y_scale"] == "log" or plan.get("abs_y", False)
                if plan.get("notes"):
                    st.caption(f"Plan note: {plan['notes']}")
                ser = plots.device_series([d], "Other", x=plan["x"], y=plan["y"], abs_y=plan["abs_y"])
                st.plotly_chart(plots.plotly_figure(ser, plan.get("x_label") or plan["x"], plan.get("y_label") or plan["y"],
                                                    logy=plan["y_scale"] == "log", height=320), width="stretch", key=f"pl_{d.name}")
                res = pipeline.analyze_other(d, plan, ss.geo)
                if res:
                    st.dataframe(pd.DataFrame([res]), hide_index=True, width="stretch",
                                 column_config={k: NUM for k in res})
            continue
        keep = ss.keep.setdefault(mt, {})
        for bi, (blabel, bdevs) in enumerate(batches(devs)):
            if len(batches(devs)) > 1:
                st.markdown(f"**Batch {bi + 1}:** {blabel}")
            rows_df, dev_df, flags, logs = run_type(mt, bdevs)
            gb = geo_by_dev(bdevs)
            W_ref = next(iter(gb.values()))["W"] if gb else None
            fl, scores = pipeline.screen_devices(bdevs, mt, dev_df, flags, opts(), W_ref)
            flagged = {k for k, v in fl.items() if v}
            screen_results.setdefault(mt, {}).update(fl)
            xl, yl = plots.axis_labels(mt, W_ref, next(iter(gb.values()))["area"] if gb else None)
            ser = plots.device_series(bdevs, mt, color_mode="screen", flagged=flagged, geo_by_dev=gb, show_return=False)
            st.plotly_chart(plots.plotly_figure(ser, xl, yl, logy=(mt == "IdVg"), height=360 if len(bdevs) > 2 else 300),
                            width="stretch", key=f"scr_{mt}_{bi}")
            if len(bdevs) > 1:
                st.caption(f"Blue: passed checks · Red: flagged ({len(flagged)}). Untick **Keep** to drop a device; "
                           "flagged devices start unticked. Statistics are computed within this batch.")
            for d in bdevs:
                keep.setdefault(d.name, d.name not in flagged)
            show = pick_cols(dev_df, {"IdVg": ["Vth_cc", "SS_min", "Ion/Ioff", "DIBL", "MW"],
                                      "IdVd": ["Id,sat", "Ron·W", "Ron"], "CV": ["C/A", "CET", "VFB", "N"]}[mt])
            tbl = pd.DataFrame({"Keep": [keep[d.name] for d in bdevs], "Device": [d.name for d in bdevs]})
            tbl = tbl.merge(dev_df[["device"] + show].rename(columns={"device": "Device"}), on="Device", how="left")
            tbl["Flags"] = ["; ".join(fl.get(d.name, [])) for d in bdevs]
            ed = st.data_editor(tbl, hide_index=True, width="stretch",
                                key=f"keep_{mt}_{bi}_{abs(hash(tuple(tbl['Device']))) % 10**8}",
                                disabled=[c for c in tbl.columns if c != "Keep"],
                                column_config={**fmt_cols(tbl[show]), "Keep": st.column_config.CheckboxColumn(width="small"),
                                               "Flags": st.column_config.TextColumn(width="large")})
            for _, r in ed.iterrows():
                if keep.get(r["Device"]) != bool(r["Keep"]):
                    keep[r["Device"]] = bool(r["Keep"])
                    log("Screen", f"{r['Device']}: {'kept' if r['Keep'] else 'dropped'} by user")
            for d in flagged:
                log("Screen", f"{d}: flagged — {'; '.join(fl[d])}")

# ---------------------------------------------------------------- tab 4
results = {}
with tabs[3]:
    if not present:
        st.info("Load data first.")
    for mt in [t for t in present if t != "Other"]:
        kept_all = [d for d in devices[mt] if ss.keep.get(mt, {}).get(d.name, True)]
        st.subheader(f"{SHORT[mt]} · {len(kept_all)} of {len(devices[mt])} device(s) kept")
        if not kept_all:
            st.warning("No devices kept in screening.")
            continue
        all_dev_frames = []
        for bi, (blabel, kept) in enumerate(batches(kept_all)):
            st.markdown(f"**Batch {bi + 1}:** {blabel}")
            rows_df, dev_df, flags, logs = run_type(mt, kept)
            all_dev_frames.append(dev_df)
            avail = [b for b in pipeline.KEY_PARAMS[mt]
                     if any(pipeline.base_name(c) == b and dev_df[c].notna().any() for c in dev_df.columns if c != "device")]
            missing = [b for b in pipeline.KEY_PARAMS[mt] if b not in avail]
            sel = st.multiselect("Parameters", avail, default=avail, key=f"par_{mt}_{bi}")
            if missing:
                st.caption(f"Not available from these sweeps: {', '.join(missing)} "
                           "(DIBL needs two drain biases, MW a double sweep, dispersion two frequencies).")
            cols = ["device"] + [c for c in dev_df.columns if pipeline.base_name(c) in sel and dev_df[c].notna().any()]
            if mt == "CV" and "substrate" in dev_df:
                cols.insert(1, "substrate")
            view = dev_df[cols]
            st.dataframe(view, hide_index=True, width="stretch", column_config=fmt_cols(view))
            if len(kept) > 1:
                stats = pipeline.summary_stats(view.drop(columns=["device"]))
                st.caption("Statistics over kept devices in this batch")
                stats = stats.reset_index().rename(columns={"index": "parameter"})
                st.dataframe(stats, hide_index=True, width="stretch", column_config=fmt_cols(stats, skip=("parameter", "n")))
            with st.expander("Per-sweep values"):
                st.dataframe(rows_df, hide_index=True, width="stretch", column_config=fmt_cols(rows_df))
            with st.expander("Methods log (how each number was obtained)"):
                for dn, ls in logs.items():
                    st.markdown(f"**{dn}**")
                    for line in ls:
                        st.caption(line)
            d1, d2 = st.columns(2)
            d1.download_button("Download CSV", view.to_csv(index=False), file_name=f"{mt}_batch{bi + 1}_parameters.csv",
                               key=f"csv_{mt}_{bi}", width="stretch")
            meth = pd.DataFrame([(k, x) for k, v in logs.items() for x in v], columns=["device", "method"])
            d2.download_button("Download Excel (summary, sweeps, methods)",
                               to_xlsx({"summary": view, "per_sweep": rows_df, "methods": meth}),
                               file_name=f"{mt}_batch{bi + 1}_parameters.xlsx", key=f"xlsx_{mt}_{bi}", width="stretch")
            log("Extract", f"{SHORT[mt]} batch {bi + 1}: {len(kept)} devices, parameters: {', '.join(sel)}")
        results[mt] = (None, pd.concat(all_dev_frames, ignore_index=True), None, kept_all)
    with st.expander("Methods and references"):
        st.markdown(
            "- **Vth (max-gm)**: tangent at peak gm extrapolated to Id = 0, minus |Vd|/2 (linear region); "
            "√Id extrapolation in saturation. **Vth (cc)**: Vg at Id = I0·W/L.\n"
            "- **SS**: min dVg/dlog10Id (≥ 50 mV local fit) between 100× noise floor and the Vth current; SS_1dec = smallest Vg span per decade.\n"
            "- **DIBL** = ΔVth,cc / ΔVd. **MW** = Vth,cc(off→on) − Vth,cc(on→off).\n"
            "- **Ron**: slope at Vd → 0 from a quadratic fit (includes contact resistance).\n"
            "- **CET** = ε0·3.9·A/Cacc (EOT needs a quantum-mechanical correction). **N** from the depletion slope of 1/C²; "
            "**VFB** at the flat-band capacitance (Debye length from N).\n"
            "- **Outliers**: modified z-score |M| > 3.5 (Iglewicz & Hoaglin). **Curve shape**: leave-one-out PCA reconstruction error.\n\n"
            "References: Schroder, *Semiconductor Material and Device Characterization*, 3rd ed. (2006); "
            "Ortiz-Conde et al., *Microelectron. Reliab.* 42, 583 (2002); Nicollian & Brews, *MOS Physics and Technology* (1982).")

# ---------------------------------------------------------------- tab 5
with tabs[4]:
    if not present:
        st.info("Load data first.")
    else:
        top = st.columns([1, 1, 2])
        mt = top[0].selectbox("Data", present, format_func=SHORT.get, key="pub_mt")
        kind = top[1].radio("Figure", ["Curves", "Parameter distribution"], key="pub_kind",
                            disabled=mt == "Other", horizontal=True)
        kept = [d for d in devices[mt] if ss.keep.get(mt, {}).get(d.name, True)]
        names = [d.name for d in kept]
        sel = top[2].multiselect("Devices", names, default=names[: min(4, len(names))], key=f"pub_dev_{mt}",
                                 help="Up to 8 devices get distinct colours.")
        chosen = [d for d in kept if d.name in sel]
        gb = geo_by_dev(chosen)
        o1, o2, o3, o4, o5 = st.columns(5)
        width_in = o1.number_input("Width (in)", value=3.4, min_value=1.5, max_value=7.5, step=0.1)
        height_in = o2.number_input("Height (in)", value=2.9, min_value=1.5, max_value=6.0, step=0.1)
        fig, series, xl, yl, logy, lin_panel = None, [], "", "", False, False
        if kind == "Curves" or mt == "Other":
            color_mode = o3.selectbox("Colour by", ["device", "family"],
                                      format_func={"device": "Device", "family": "Bias step / frequency"}.get)
            show_ret = o4.checkbox("Return sweeps (dashed)", value=True)
            legend = o5.checkbox("Legend", value=True)
            sweep_filter = None
            if mt in ("IdVg", "IdVd", "CV") and chosen:
                key_ = {"IdVg": "Vd", "IdVd": "Vg", "CV": "f"}[mt]
                vals = sorted({s.fixed.get(key_) for d in chosen for s in d.sweeps if s.fixed.get(key_) is not None})
                if len(vals) > 1:
                    pick = st.multiselect(f"{key_} values", vals, default=vals, key=f"pub_bias_{mt}")
                    sweep_filter = lambda s, k=key_, p=pick: s.fixed.get(k) in p
            if mt == "Other":
                plan = (ss.cfg[chosen[0].sig].get("plan") if chosen else None) or {}
                series = plots.device_series(chosen, "Other", x=plan.get("x"), y=plan.get("y"), abs_y=plan.get("abs_y", False),
                                             color_mode=color_mode, show_return=show_ret)
                xl, yl, logy = plan.get("x_label", "x"), plan.get("y_label", "y"), plan.get("y_scale") == "log"
            else:
                series = plots.device_series(chosen, mt, color_mode=color_mode, sweep_filter=sweep_filter,
                                             show_return=show_ret, geo_by_dev=gb)
                g0 = next(iter(gb.values())) if gb else {}
                xl, yl = plots.axis_labels(mt, g0.get("W"), g0.get("area"))
                logy = mt == "IdVg"
            lin_panel, ymin = False, None
            if mt == "IdVg":
                cc = st.columns(3)
                logy = cc[0].checkbox("Log y-axis", value=True)
                lin_panel = cc[1].checkbox("Add linear panel", value=False, disabled=not logy,
                                           help="Side-by-side panels instead of a second y-axis.")
                ymin = cc[2].number_input("Log axis floor (0 = auto)", value=0.0, min_value=0.0, format="%.0e",
                                          help="e.g. 1e-13 hides the instrument noise floor") or None
            if series:
                fig = plots.publication_figure(series, xl, yl, logy=logy, linear_panel=lin_panel,
                                               width_in=width_in, height_in=height_in, legend=legend, ymin=ymin)
        else:
            res = results.get(mt)
            if res is None:
                st.info("Run extraction first (tab 4).")
            else:
                dev_df = res[1]
                numcols = [c for c in dev_df.columns if c != "device" and pd.api.types.is_numeric_dtype(dev_df[c])]
                pcol = o3.selectbox("Parameter", numcols)
                vals = dict(zip(dev_df["device"], dev_df[pcol]))
                vals = {k: v for k, v in vals.items() if k in sel or not sel}
                fig = plots.parameter_figure(vals, pcol, width_in, height_in)
                series = []
        if fig is not None:
            png = plots.export(fig, "png")
            st.image(png, width=int(width_in * (2 if lin_panel and kind == "Curves" and mt == "IdVg" else 1) * 150))
            e1, e2, e3, e4, e5 = st.columns(5)
            stem = f"{mt}_{kind.split()[0].lower()}"
            e1.download_button("PNG (600 dpi)", png, file_name=f"{stem}.png", mime="image/png", width="stretch")
            e2.download_button("SVG", plots.export(fig, "svg"), file_name=f"{stem}.svg", mime="image/svg+xml", width="stretch")
            e3.download_button("PDF", plots.export(fig, "pdf"), file_name=f"{stem}.pdf", mime="application/pdf", width="stretch")
            if series:
                e4.download_button("Origin-ready CSV", origin.origin_csv(series, xl, yl), file_name=f"{stem}_origin.csv",
                                   width="stretch", help="Import in Origin as Single ASCII: line 1 Long Name, 2 Units, 3 Comments.")
                ok, why = origin.origin_available()
                if e5.button("Send to Origin", disabled=not ok, help=why, width="stretch"):
                    try:
                        with st.spinner("Driving Origin…"):
                            out = origin.send_to_origin(series, xl, yl, logy, Path.home() / "DeviceDataAgent", stem)
                        st.success(f"Saved {out['opju']} and {out['png']}")
                        log("Publish", f"Origin project written: {out['opju']}")
                    except Exception as exc:
                        st.error(f"Origin export failed: {exc}")
            import matplotlib.pyplot as plt
            plt.close(fig)

# ---------------------------------------------------------------- log tab
with tabs[5]:
    if ss.log:
        st.dataframe(pd.DataFrame(ss.log[::-1], columns=["Time", "Step", "Detail"]), hide_index=True, width="stretch", height=480)
    else:
        st.info("The agent's decisions and your confirmations appear here.")
