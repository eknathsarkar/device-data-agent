"""Load raw parameter-analyzer exports, detect the format, map headers and split data into devices and sweeps.

Supported out of the box:
  * Keysight B1500 / EasyEXPERT CSV export (SetupTitle / DataName / DataValue rows)
  * Keithley 4200A-SCS Clarius/KITE Excel exports (DrainI, GateV, ... ; CVU *_AB names)
  * Generic CSV / TXT / XLS(X) tables with a header row (units in brackets optional)
Unknown layouts are handled by user-confirmed mappings (and optionally the LLM, see llm.py),
which are saved as templates keyed by a header signature so the next file of that kind is recognised.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .model import ColumnMap, Device, RawTable, Sweep
from .units import looks_like_unit, unit_scale

# ----------------------------------------------------------------- header vocabulary
ALIASES = {
    "Vg": {"vg", "vgs", "vgate", "gatev", "gatevoltage", "vgsweep", "vtg", "vfg", "vgg"},
    "Vd": {"vd", "vds", "vdrain", "drainv", "drainvoltage"},
    "Vs": {"vs", "vsource", "sourcev", "sourcevoltage"},
    "Vb": {"vb", "vbs", "vsub", "vbulk", "substratev", "bulkv"},
    "Id": {"id", "ids", "idrain", "draini", "draincurrent", "idd"},
    "Ig": {"ig", "igs", "igate", "gatei", "gatecurrent"},
    "Is": {"is", "isource", "sourcei", "sourcecurrent"},
    "Ib": {"ib", "isub", "ibulk", "substratei", "bulki"},
    "V": {"v", "vbias", "bias", "dcbias", "voltage", "vsweep", "va", "anodev", "vtop", "topv",
          "vapp", "vapplied", "dcv", "av", "vin", "vforce", "vgb", "vcv"},
    "I": {"i", "current", "ia", "anodei", "itop", "ai", "ileak", "ileakage", "imeas"},
    "C": {"c", "cp", "cs", "cap", "capacitance", "cmeas", "cpar", "cser"},
    "G": {"g", "gp", "conductance"},
    "D": {"d", "df", "dissipation", "tand", "tandelta", "dissipationfactor"},
    "f": {"f", "freq", "frequency"},
    "P": {"p", "pol", "polarization", "polarisation"},
    "t": {"t", "time", "timestamp", "elapsedtime"},
}
ALIAS_LOOKUP = {a: canon for canon, names in ALIASES.items() for a in names}
KEITHLEY_NAMES = {"draini", "drainv", "gatei", "gatev", "sourcei", "sourcev", "anodei", "anodev",
                  "substratei", "substratev", "dcv"}
SKIP_SHEETS = re.compile(r"^(settings|calc|calculations?|info|setup|notes?)\b", re.I)

X_OF = {"IdVg": "Vg", "IdVd": "Vd", "CV": "V"}
STEPPED_OF = {"IdVg": ["Vd", "Vb", "Vs"], "IdVd": ["Vg", "Vb"], "CV": ["f"]}

_NUM_RE = re.compile(r"^[-+]?((\d+\.?\d*)|(\.\d+))([eE][-+]?\d+)?$|^[-+]?(nan|inf)$", re.I)
_BRACKET = re.compile(r"[\(\[\{]([^\)\]\}]*)[\)\]\}]")
_COND = re.compile(r"\b(V[a-z]{0,6})\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(mV|V)?", re.I)


def normalize(name: str) -> str:
    s = str(name).strip().lower()
    s = re.sub(r"_ab$", "", s)            # Keithley CVU terminal suffix (Cp_AB, DCV_AB, F_AB)
    return re.sub(r"[^a-z0-9]", "", s)


def _isnum(s) -> bool:
    return bool(s) and bool(_NUM_RE.match(str(s).strip()))


def _tofloat(s) -> float:
    try:
        return float(str(s).strip())
    except (TypeError, ValueError):
        return np.nan


def parse_header(h: str):
    """'Id (uA)' -> ('Id','uA',None,{}); 'DrainI(2)' -> ('Id','',2,{}); 'Id @ Vd=0.05V' -> ('Id','',None,{'Vd':0.05})"""
    s = str(h).strip()
    unit, idx, cond = "", None, {}
    for m in _COND.finditer(s):
        cname = ALIAS_LOOKUP.get(normalize(m.group(1)))
        if cname:
            cond[cname] = float(m.group(2)) * (1e-3 if (m.group(3) or "").lower() == "mv" else 1.0)
    base = _COND.sub(" ", s)

    def _bracket(m):
        nonlocal unit, idx
        c = m.group(1).strip()
        if c.isdigit():
            idx = int(c)
        elif looks_like_unit(c):
            unit = c
        return " "

    base = _BRACKET.sub(_bracket, base)
    base = base.split("@")[0].strip()
    m = re.match(r"^(.*?)\s*/\s*([^/]+)$", base)          # 'Id/A' style
    if m and looks_like_unit(m.group(2)):
        base, unit = m.group(1), unit or m.group(2)
    norm = normalize(base)
    canon = ALIAS_LOOKUP.get(norm)
    if canon is None:
        m = re.match(r"^(.*?)(\d+)$", norm)              # 'Id2', 'Cp1'
        if m and m.group(1) in ALIAS_LOOKUP:
            canon = ALIAS_LOOKUP[m.group(1)]
            idx = int(m.group(2)) if idx is None else idx
    return canon, unit, idx, cond


def map_headers(headers, overrides: dict | None = None, unit_overrides: dict | None = None) -> list[ColumnMap]:
    overrides, unit_overrides = overrides or {}, unit_overrides or {}
    maps = []
    for k, h in enumerate(headers):
        canon, unit, idx, cond = parse_header(h)
        if h in overrides:
            canon = overrides[h] or None
        if h in unit_overrides:
            unit = unit_overrides[h]
        scale, _ = unit_scale(unit) if unit else (1.0, "")
        maps.append(ColumnMap(k, str(h), canon, unit, scale, idx, cond))
    # columns that share a canonical name but carry different bias conditions -> separate groups
    by_canon: dict = {}
    for cm in maps:
        if cm.canonical and cm.group is None and cm.cond:
            by_canon.setdefault(cm.canonical, []).append(cm)
    for cms in by_canon.values():
        if len(cms) > 1:
            for g, cm in enumerate(cms, start=1):
                cm.group = g
    # duplicates (e.g. Cp and Cs both -> C) keep the first
    seen = set()
    for cm in maps:
        if not cm.canonical:
            continue
        key = (cm.canonical, cm.group)
        if key in seen:
            cm.canonical = None
        else:
            seen.add(key)
    return maps


# ----------------------------------------------------------------- reading raw rows
def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def _rows_from_text(text: str) -> list[list[str]]:
    lines = text.splitlines()
    sample = "\n".join(lines[:300])
    counts = {d: sample.count(d) for d in (",", "\t", ";")}
    delim = max(counts, key=counts.get)
    if counts[delim] == 0:
        return [ln.split() for ln in lines]
    return [[c.strip() for c in row] for row in csv.reader(lines, delimiter=delim)]


def _rows_from_excel(data: bytes, name: str) -> dict:
    engine = "xlrd" if name.lower().endswith(".xls") else None
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, engine=engine, dtype=object)
    out = {}
    for sname, df in sheets.items():
        rows = []
        for row in df.itertuples(index=False):
            rows.append(["" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip() for v in row])
        out[str(sname)] = rows
    return out


def _numeric_frac(row) -> tuple[float, int]:
    cells = [c for c in row if c != ""]
    if not cells:
        return 0.0, 0
    return sum(_isnum(c) for c in cells) / len(cells), len(cells)


# ----------------------------------------------------------------- table finders
def _parse_b1500(rows, prefix: str) -> list[RawTable]:
    tables, cur = [], None

    def close():
        if cur and cur["headers"] and cur["data"]:
            ncol = len(cur["headers"])
            vals = np.array([[_tofloat(r[c]) if c < len(r) else np.nan for c in range(ncol)] for r in cur["data"]])
            label = cur["title"] or f"{prefix}block{len(tables) + 1}"
            if any(t.label == label for t in tables):
                label = f"{label}#{len(tables) + 1}"
            tables.append(RawTable(label, cur["headers"], vals, dict(cur["meta"])))

    for r in rows:
        if not r:
            continue
        key = r[0].strip()
        if key == "SetupTitle":
            close()
            cur = {"title": r[1].strip() if len(r) > 1 else "", "headers": None, "data": [], "meta": {}}
        elif key == "DataName":
            if cur is None or cur["data"]:
                close()
                cur = {"title": cur["title"] if cur else "", "headers": None, "data": [], "meta": dict(cur["meta"]) if cur else {}}
            cur["headers"] = [c.strip() for c in r[1:] if c.strip() != ""]
        elif key == "DataValue" and cur and cur["headers"]:
            cur["data"].append(r[1:1 + len(cur["headers"])])
        elif key in ("Dimension1", "Dimension2") and cur is not None:
            cur["meta"][key] = [int(_tofloat(v)) for v in r[1:] if _isnum(v)]
        elif key == "TestParameter" and cur is not None and len(r) > 2:
            cur["meta"].setdefault("TestParameter", []).append([c for c in r[1:] if c])
    close()
    return tables


def _parse_generic(rows, prefix: str) -> list[RawTable]:
    tables, meta = [], {}
    i, n = 0, len(rows)
    while i < n:
        frac, cnt = _numeric_frac(rows[i])
        if cnt >= 2 and frac <= 0.4:
            j, units = i + 1, None
            if j < n:
                f2, c2 = _numeric_frac(rows[j])
                if c2 >= 2 and f2 <= 0.4 and sum(looks_like_unit(c) for c in rows[j] if c) >= max(1, c2 // 2):
                    units, j = rows[j], j + 1
            k = j
            while k < n:
                f3, c3 = _numeric_frac(rows[k])
                if c3 >= 2 and f3 >= 0.75:
                    k += 1
                else:
                    break
            if k - j >= 3:
                ncol = max(len(rows[i]), max(len(r) for r in rows[j:k]))
                hdr = [rows[i][c] if c < len(rows[i]) else "" for c in range(ncol)]
                if units:
                    hdr = [h + (f" ({units[c]})" if c < len(units) and looks_like_unit(units[c]) else "") for c, h in enumerate(hdr)]
                hdr = [h if h else f"col{c + 1}" for c, h in enumerate(hdr)]
                vals = np.array([[_tofloat(r[c]) if c < len(r) else np.nan for c in range(ncol)] for r in rows[j:k]], float)
                keep = ~np.all(np.isnan(vals), axis=0)
                label = prefix + (f"block{len(tables) + 1}" if tables or k < n - 1 else "")
                tables.append(RawTable(label.strip(":"), [h for h, kp in zip(hdr, keep) if kp], vals[:, keep], dict(meta)))
                i = k
                continue
        if rows[i] and rows[i][0] and not _isnum(rows[i][0]):
            meta[rows[i][0]] = " ".join(c for c in rows[i][1:] if c)[:200]
        i += 1
    if not tables:                                     # header-less numeric file
        num = [r for r in rows if _numeric_frac(r)[1] >= 2 and _numeric_frac(r)[0] >= 0.99]
        if len(num) >= 3:
            ncol = max(len(r) for r in num)
            vals = np.array([[_tofloat(r[c]) if c < len(r) else np.nan for c in range(ncol)] for r in num], float)
            tables.append(RawTable(prefix.strip(":") or "data", [f"col{c + 1}" for c in range(ncol)], vals, meta))
    return tables


# ----------------------------------------------------------------- public API
@dataclass
class ParsedFile:
    name: str
    fmt: str
    tables: list[RawTable]
    signature: str
    template: dict | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def headers(self) -> list[str]:
        seen = []
        for t in self.tables:
            for h in t.headers:
                if h not in seen:
                    seen.append(h)
        return seen

    def preview_text(self, max_rows: int = 25) -> str:
        """Plain-text preview of the first table (used for the LLM fallback and the UI)."""
        if not self.tables:
            return ""
        t = self.tables[0]
        lines = [", ".join(t.headers)]
        for row in t.values[:max_rows]:
            lines.append(", ".join(f"{v:.6g}" for v in row))
        return "\n".join(lines)


def header_signature(headers) -> str:
    norm = "|".join(normalize(h) for h in headers)
    return hashlib.sha1(norm.encode()).hexdigest()[:12]


def load_template(signature: str, folder: str | Path | None):
    if not folder:
        return None
    p = Path(folder) / f"{signature}.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return None
    return None


def save_template(signature: str, template: dict, folder: str | Path) -> Path:
    p = Path(folder)
    p.mkdir(parents=True, exist_ok=True)
    f = p / f"{signature}.json"
    f.write_text(json.dumps(template, indent=2))
    return f


# ----------------------------------------------------------------- Keithley 4200 workbooks (Clarius / KITE)
def _num(s) -> float:
    """'1.5V' -> 1.5, '1M' -> 1e6, '100K' -> 1e5, '' -> nan."""
    s = str(s).strip()
    m = re.match(r"^([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([kKmMuUnNpP]?)", s)
    if not m:
        return np.nan
    mult = {"k": 1e3, "K": 1e3, "M": 1e6, "m": 1e-3, "u": 1e-6, "U": 1e-6, "n": 1e-9, "N": 1e-9,
            "p": 1e-12, "P": 1e-12, "": 1.0}[m.group(2)]
    return float(m.group(1)) * mult


def keithley_settings(rows) -> list[dict]:
    """Parse a Clarius/KITE 'Settings' sheet into run blocks, newest first.
    Each block: {'title', 'terminals', 'names', 'modes', 'start', 'stop', 'step', 'dual', 'freq', 'executed'}."""
    blocks, cur, title = [], None, ""
    n = len(rows)
    for i, r in enumerate(rows):
        key = (r[0] if r else "").strip()
        vals = [c.strip() for c in r[1:] if c and c.strip() != ""] if r else []
        if key.startswith("====="):
            if i + 2 < n and rows[i + 2] and rows[i + 2][0].strip().startswith("=====") and rows[i + 1]:
                title = " ".join(c for c in rows[i + 1] if c).strip()
            continue
        if key == "Test Name":
            cur = {"title": title, "test": vals[0] if vals else "", "terminals": [], "names": [], "modes": [],
                   "start": [], "stop": [], "step": [], "dual": None, "freq": "", "executed": ""}
            blocks.append(cur)
            title = ""
            continue
        if cur is None:
            continue
        if key == "Device Terminal":
            cur["terminals"] = vals
        elif key == "Name":
            cur["names"] = vals
        elif key in ("Forcing Function", "Operation Mode"):
            cur["modes"] = vals
        elif key in ("Start/Level", "Start/Bias"):
            cur["start"] = vals
        elif key == "Stop":
            cur["stop"] = vals
        elif key == "Step":
            cur["step"] = vals
        elif key in ("Dual Sweep Mode", "Dual Sweep"):
            cur["dual"] = bool(vals) and vals[0].lower().startswith("enab")
        elif key == "Frequency" and vals:
            cur["freq"] = vals[0]
        elif key == "Last Executed" and vals:
            cur["executed"] = vals[0]
    return blocks


def block_biases(b: dict) -> dict:
    """Constant terminal voltages of one run: {'DrainV': 0.2, 'SourceV': 0.0}."""
    terms, names, modes, start = b["terminals"], b["names"], b["modes"], b["start"]
    if not names:
        names = [f"{t}V" for t in terms]
    idx = list(range(len(terms)))
    if len(start) != len(terms):                       # Clarius lists values only for non-common terminals
        idx = [k for k in idx if k < len(modes) and "common" not in modes[k].lower()]
    out = {}
    for j, k in enumerate(idx):
        if j >= len(start) or k >= len(modes) or k >= len(names):
            continue
        if "bias" in modes[k].lower() or "level" in modes[k].lower():
            v = _num(start[j])
            if np.isfinite(v):
                out[names[k]] = v
    return out


def _run_order(sheet: str):
    s = sheet.strip()
    if s.lower() == "data":
        return (0, 0)
    m = re.match(r"(?i)append\s*(\d+)$", s)
    if m:
        return (0, int(m.group(1)))
    m = re.match(r"(?i)run\s*(\d+)$", s)
    if m:
        return (1, int(m.group(1)))
    return (2, 0)


def _assign_settings(sheet_names: list[str], blocks: list[dict]) -> dict:
    """Map Settings blocks (newest first) to data sheets: by title ('Run939', 'Append 3') or by reverse run order."""
    rev = sorted(sheet_names, key=_run_order, reverse=True)
    out, ptr = {}, 0
    for b in blocks:
        t = b["title"].split("|")[0].strip()
        target = None
        if t:
            cand = re.sub(r"\s+", "", t).lower()
            target = next((s for s in sheet_names if re.sub(r"\s+", "", s).lower() == cand), None)
        if target is None and ptr < len(rev):
            target = rev[ptr]
        if target is None:
            break
        out.setdefault(target, b)
        if target in rev:
            ptr = rev.index(target) + 1
    return out


def _merge_runs(sheet_tables: list[tuple[str, list[RawTable]]], settings: list[dict]) -> list[RawTable]:
    """Tables with identical headers on different sheets are runs of one device: concatenate them in run order."""
    groups: dict = {}
    for sname, tbls in sheet_tables:
        for t in tbls:
            key = tuple(normalize(h) for h in t.headers)
            groups.setdefault(key, []).append((sname, t))
    assigned = _assign_settings([s for s, _ in sheet_tables], settings) if settings else {}
    merged = []
    for key, items in groups.items():
        items = sorted(items, key=lambda it: _run_order(it[0]))
        vals, runs, start = [], [], 0
        for sname, t in items:
            b = assigned.get(sname)
            runs.append({"sheet": sname or "data", "rows": (start, start + len(t.values)),
                         "bias": block_biases(b) if b else {}, "dual": b.get("dual") if b else None,
                         "freq": b.get("freq", "") if b else "", "settings": b is not None})
            vals.append(t.values)
            start += len(t.values)
        base = items[0][1]
        label = "" if len(groups) == 1 else base.label
        meta = dict(base.meta)
        meta["runs"] = runs
        merged.append(RawTable(label, base.headers, np.vstack(vals), meta))
    return merged


# ----------------------------------------------------------------- geometry from file names
_GEO = {
    "W": re.compile(r"(?<![A-Za-z])W\s*=?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", re.I),
    "L": re.compile(r"(?<![A-Za-z])L\s*=?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", re.I),
    "FinW": re.compile(r"Fin\s*W\s*=?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)", re.I),
    "XY": re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)"),
}


def geometry_from_name(name: str) -> dict:
    """{'W_um', 'L_um', 'FinW_nm', 'Area_um2'} from names like 'IdVg_W=10um_L=1000nm_FinW=50nm' or 'CV 20x20um'."""
    s = Path(name).stem
    to_um = lambda v, u: float(v) * (1e-3 if u.lower() == "nm" else 1.0)
    g = {}
    m = _GEO["FinW"].search(s)
    if m:
        g["FinW_nm"] = to_um(m.group(1), m.group(2)) * 1e3
    m = _GEO["W"].search(s)
    if m:
        g["W_um"] = to_um(m.group(1), m.group(2))
    m = _GEO["L"].search(s)
    if m:
        g["L_um"] = to_um(m.group(1), m.group(2))
    m = _GEO["XY"].search(s)
    if m:
        g["Area_um2"] = to_um(m.group(1), m.group(3)) * to_um(m.group(2), m.group(3))
    elif "W_um" in g and "L_um" in g:
        g["Area_um2"] = g["W_um"] * g["L_um"]          # gate area (e.g. Cgg of a transistor)
    return g


def parse_file(name: str, data: bytes, templates_dir: str | Path | None = None) -> ParsedFile:
    ext = Path(name).suffix.lower()
    notes, tables, b1500 = [], [], False
    sheets: dict = {}
    if ext in (".xls", ".xlsx", ".xlsm"):
        try:
            sheets = _rows_from_excel(data, name)
        except Exception as exc:                      # some instruments write text files named .xls
            notes.append(f"Excel reader failed ({exc.__class__.__name__}); read as text.")
            sheets = {"": _rows_from_text(_decode(data))}
    else:
        sheets = {"": _rows_from_text(_decode(data))}
    settings = []
    sheet_tables = []
    for sname, rows in sheets.items():
        if sname and sname.strip().lower() == "settings":
            settings = keithley_settings(rows)
            continue
        if sname and SKIP_SHEETS.match(sname):
            continue
        prefix = f"{sname}:" if sname and len(sheets) > 1 else ""
        if any(r and r[0].strip() == "DataName" for r in rows[:20000]):
            b1500 = True
            sheet_tables.append((sname, _parse_b1500(rows, prefix)))
        else:
            sheet_tables.append((sname, _parse_generic(rows, prefix)))
    if b1500:
        tables = [t for _, ts in sheet_tables for t in ts]
    else:
        tables = _merge_runs(sheet_tables, settings)
        nruns = sum(len(t.meta.get("runs", [])) for t in tables)
        if nruns > len(tables):
            notes.append(f"Merged {nruns} runs (sheets) into {len(tables)} table(s).")
        if settings:
            notes.append(f"Read {len(settings)} run block(s) from the Keithley Settings sheet.")
    names = {normalize(parse_header_base(h)) for t in tables for h in t.headers}
    if b1500:
        fmt = "Keysight B1500 / EasyEXPERT CSV"
    elif names & KEITHLEY_NAMES or any(re.search(r"_ab$", str(h), re.I) for t in tables for h in t.headers):
        fmt = "Keithley 4200A-SCS (Clarius/KITE export)"
    else:
        fmt = f"Generic table ({ext or 'text'})"
    sig = header_signature(tables[0].headers) if tables else ""
    tpl = load_template(sig, templates_dir) if sig else None
    if not tables:
        notes.append("No numeric table found.")
    return ParsedFile(name, fmt, tables, sig, tpl, notes)


def parse_header_base(h: str) -> str:
    base = _BRACKET.sub(" ", _COND.sub(" ", str(h))).split("@")[0]
    return base.strip()


def _nuniq(x, tol: float = 1e-4) -> int:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return int(np.unique(np.round(x / tol)).size) if x.size else 0


def guess_type(df: pd.DataFrame) -> tuple[str, float, str]:
    cols = set(df.columns)
    if "C" in cols:
        return "CV", 0.95, "capacitance column present"
    if "Id" in cols and ("Vg" in cols or "Vd" in cols):
        ug = _nuniq(df["Vg"]) if "Vg" in cols else 0
        ud = _nuniq(df["Vd"]) if "Vd" in cols else 0
        if ug and ud:
            if ug > ud:
                return "IdVg", 0.9, f"Vg swept ({ug} levels), Vd stepped ({ud})"
            return "IdVd", 0.9, f"Vd swept ({ud} levels), Vg stepped ({ug})"
        if ug:
            return "IdVg", 0.7, "Vg swept; no Vd column"
        return "IdVd", 0.6, "Vd swept; no Vg column"
    if "P" in cols:
        return "Other", 0.6, "polarization column (P–V loop)"
    if "I" in cols and "V" in cols:
        return "Other", 0.5, "two-terminal I–V"
    return "Other", 0.2, "no recognised columns"


def _rep(s: pd.Series, key: str) -> float:
    v = float(np.nanmedian(s.to_numpy(float)))
    if key == "f":
        return float(f"{v:.4g}")
    return float(np.round(v, 4))


def _split_direction(a: int, b: int, xv: np.ndarray, step: float) -> list[tuple[int, int]]:
    seg = xv[a:b]
    dx = np.diff(seg)
    d = np.where(np.abs(dx) < 0.1 * step, 0, np.sign(dx))
    nz = np.flatnonzero(d)
    if nz.size == 0:
        return [(a, b)]
    d[: nz[0]] = d[nz[0]]
    for k in range(1, len(d)):
        if d[k] == 0:
            d[k] = d[k - 1]
    turns = np.flatnonzero(d[1:] != d[:-1]) + 1
    out, start = [], 0
    for t in turns:
        out.append((a + start, a + t + 1))
        start = t
    out.append((a + start, b))
    return [(s, e) for s, e in out if e - s >= 3]


def _same_fixed(a: dict, b: dict) -> bool:
    """Equal bias conditions, treating unknown (NaN) as equal to unknown."""
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = a[k], b[k]
        if not ((np.isnan(x) and np.isnan(y)) or x == y):
            return False
    return True


def guess_x(df: pd.DataFrame) -> str:
    volts = [c for c in df.columns if c.startswith("V")] or [c for c in df.columns if not c.startswith("_")]
    return max(volts, key=lambda c: _nuniq(df[c]))


def split_sweeps(df: pd.DataFrame, meas_type: str, x: str | None = None, dim1: int | None = None) -> list[Sweep]:
    x = x or X_OF.get(meas_type) or guess_x(df)
    if x not in df:
        raise ValueError(f"Swept variable '{x}' not found; columns: {list(df.columns)}")
    stepped = [c for c in STEPPED_OF.get(meas_type, []) if c in df and c != x]
    if meas_type not in STEPPED_OF:
        stepped = [c for c in df.columns if c != x and (c.startswith("V") or c == "f") and 1 < _nuniq(df[c]) <= 20]
    df = df.dropna(subset=[x]).reset_index(drop=True)
    xv = df[x].to_numpy(float)
    n = len(df)
    cuts = {0, n}
    if "_grp" in df:
        cuts |= set((np.flatnonzero(np.diff(df["_grp"].to_numpy()) != 0) + 1).tolist())
    for s in stepped:
        sv = df[s].to_numpy(float)
        if not np.isfinite(sv).any():
            continue
        tol = 1e-3 * np.nanmax(np.abs(sv)) if s == "f" else max(1e-4, 1e-3 * np.nanmax(np.abs(sv)))
        cuts |= set((np.flatnonzero(np.abs(np.diff(sv)) > tol) + 1).tolist())
    dx = np.diff(xv)
    nz = np.abs(dx[dx != 0])
    step = float(np.median(nz)) if nz.size else 0.0
    if step > 0:
        cuts |= set((np.flatnonzero(np.abs(dx) > 5 * step) + 1).tolist())
    if dim1 and 2 < dim1 < n and n % dim1 == 0:
        cuts |= set(range(dim1, n, dim1))
    bounds = sorted(cuts)
    segments = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a >= 3:
            segments += _split_direction(a, b, xv, step) if step > 0 else [(a, b)]
    sweeps: list[Sweep] = []
    loop, prev = -1, None
    for a, b in segments:
        seg = df.iloc[a:b]
        fixed = {s: _rep(seg[s], s) for s in stepped}
        direction = "up" if xv[b - 1] > xv[a] else "down"
        same_loop = (prev is not None and _same_fixed(prev["fixed"], fixed) and direction not in prev["dirs"]
                     and a <= prev["end"])
        if same_loop:
            prev["dirs"].add(direction)
        else:
            loop += 1
            prev = {"fixed": fixed, "dirs": {direction}}
        prev["end"] = b - 1
        sd = (seg.drop(columns=[c for c in seg.columns if c.startswith("_")]).sort_values(x, kind="stable")
              .drop_duplicates(subset=[x], keep="first").reset_index(drop=True))
        sweeps.append(Sweep(sd, x, fixed, direction, loop))
    return sweeps


def _groups_are_steps(maps: list[ColumnMap]) -> bool:
    for cm in maps:
        if cm.canonical and cm.group is not None and (cm.cond or cm.canonical.startswith("V") or cm.canonical == "f"):
            return True
    return False


def table_frames(table: RawTable, maps: list[ColumnMap], wide_mode: str | None = None):
    """Return (wide_mode, [(group, DataFrame), ...]) in canonical SI columns."""
    vals = table.values
    shared = [cm for cm in maps if cm.canonical and cm.group is None]
    groups = sorted({cm.group for cm in maps if cm.canonical and cm.group is not None})

    def frame(cols):
        return pd.DataFrame({cm.canonical: vals[:, cm.index] * cm.scale for cm in cols})

    if not groups:
        return "single", [(None, frame(shared))]
    mode = wide_mode or ("steps" if _groups_are_steps(maps) else "devices")
    out = []
    for g in groups:
        gcols = [cm for cm in maps if cm.canonical and cm.group == g]
        f = frame(shared + gcols)
        for cm in gcols:
            for k, v in cm.cond.items():
                if k not in f:
                    f[k] = v
        out.append((g, f))
    return mode, out


BIAS_CANON = ("Vd", "Vg")          # biases worth recovering from Settings (source/body are usually 0 V)


def run_table(t: RawTable, maps: list[ColumnMap], run_bias: dict | None = None) -> list[dict]:
    """Per-run bias summary: [{'sheet', 'n', 'bias': {canon: v}, 'source': {canon: 'Settings'|'user'|'measured'}}]."""
    measured = {cm.canonical for cm in maps if cm.canonical}
    out = []
    for r in t.meta.get("runs", []):
        bias, src = {}, {}
        for name, v in r.get("bias", {}).items():
            c = ALIAS_LOOKUP.get(normalize(name))
            if c in BIAS_CANON and c not in measured:
                bias[c], src[c] = v, "Settings"
        for c, v in (run_bias or {}).get(r["sheet"], {}).items():
            if c in BIAS_CANON and c not in measured and v is not None and np.isfinite(v):
                bias[c], src[c] = float(v), "user"
        out.append({"sheet": r["sheet"], "n": r["rows"][1] - r["rows"][0], "bias": bias, "source": src,
                    "dual": r.get("dual"), "settings": r.get("settings", False)})
    return out


def _apply_runs(f: pd.DataFrame, t: RawTable, runs: list[dict], group: int | None) -> pd.DataFrame:
    meta_runs = t.meta.get("runs", [])
    if not meta_runs:
        if group is not None:
            f["_grp"] = group
        return f
    n = len(f)
    grp = np.zeros(n)
    cols: dict = {}
    for k, (mr, r) in enumerate(zip(meta_runs, runs)):
        a, b = mr["rows"]
        grp[a:b] = k * 1000 + (group or 0)
        for c, v in r["bias"].items():
            cols.setdefault(c, np.full(n, np.nan))[a:b] = v
    if len(meta_runs) > 1 or group is not None:
        f["_grp"] = grp
    for c, arr in cols.items():
        if c not in f:
            f[c] = arr
    return f


def devices_from_file(pf: ParsedFile, meas_type: str | None = None, wide_mode: str | None = None,
                      overrides: dict | None = None, unit_overrides: dict | None = None,
                      x: str | None = None, run_bias: dict | None = None) -> list[Device]:
    stem = Path(pf.name).stem
    devices: list[Device] = []
    multi = len(pf.tables) > 1
    geo = geometry_from_name(pf.name)
    for t in pf.tables:
        maps = map_headers(t.headers, overrides, unit_overrides)
        mode, frames = table_frames(t, maps, wide_mode)
        runs = run_table(t, maps, run_bias)
        mapping = {cm.canonical: cm.header for cm in maps if cm.canonical}
        dim1 = (t.meta.get("Dimension1") or [None])[0]
        base = f"{stem}" + (f" [{t.label}]" if multi and t.label else "")
        if mode == "steps":
            parts = [_apply_runs(f.copy(), t, runs, g) for g, f in frames]
            jobs = [(base, pd.concat(parts, ignore_index=True), None)]
        elif mode == "devices":
            jobs = [(f"{base} #{g}", _apply_runs(f.copy(), t, runs, None), dim1) for g, f in frames]
        else:
            jobs = [(base, _apply_runs(frames[0][1].copy(), t, runs, None), dim1)]
        for name, df, d1 in jobs:
            df = df.dropna(how="all", subset=[c for c in df.columns if not c.startswith("_")])
            if df.empty:
                continue
            mt, conf, why = (meas_type, 1.0, "set by user") if meas_type else guess_type(df)
            notes = [f"Format: {pf.fmt}", f"Type: {mt} ({why}, confidence {conf:.0%})"]
            if mt == "CV" and "V" not in df:
                for alt in ("Vg", "Vd"):
                    if alt in df:
                        df = df.rename(columns={alt: "V"})
                        notes.append(f"Using {alt} as the C–V bias.")
                        break
            if any("/" in cm.unit for cm in maps if cm.canonical in ("Id", "I")):
                notes.append("Currents look pre-normalised per width; set W = 1 µm to avoid double normalisation.")
            try:
                sweeps = split_sweeps(df, mt, x=x, dim1=d1)
            except ValueError as exc:
                notes.append(str(exc))
                sweeps = []
            missing = [r["sheet"] for r in runs if mt in ("IdVg", "IdVd") and "Vd" not in mapping
                       and "Vd" not in r["bias"]]
            if missing:
                notes.append(f"Vd not recorded for run(s) {', '.join(missing)}: enter it in step 1.")
            dev = Device(name, f"{pf.name}" + (f" [{t.label}]" if t.label else ""), sweeps, mt,
                         pf.fmt, mapping, notes, df)
            dev.runs, dev.geo = runs, dict(geo)
            devices.append(dev)
    return devices
