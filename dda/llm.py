"""Optional LLM layer (Claude API). The app runs fully without it.

The LLM only *proposes*: a column mapping for an unknown file layout, or an analysis plan for a
measurement described in words. Its output is constrained to a JSON schema (structured outputs), shown to the
user for confirmation, and executed by the deterministic code in this package. It never produces
numerical results.

Key lookup order: explicit argument -> Streamlit secrets -> environment variable ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import json
import os

DEFAULT_MODEL = "claude-sonnet-5-5"
CANONICAL_ENUM = ["Vg", "Vd", "Vs", "Vb", "Id", "Ig", "Is", "Ib", "V", "I", "C", "G", "D", "f", "P", "t", "ignore"]

MAPPING_TOOL = {
    "name": "report_mapping",
    "description": "Report how each column of a parameter-analyzer export maps to canonical quantities.",
    "input_schema": {
        "type": "object",
        "properties": {
            "columns": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "header": {"type": "string", "description": "column header exactly as in the file"},
                        "canonical": {"type": "string", "enum": CANONICAL_ENUM},
                        "unit": {"type": "string", "description": "unit of the raw numbers (A, uA, nA, V, mV, F, pF, nF, Hz, kHz, S); empty if SI"},
                    },
                    "required": ["header", "canonical"],
                },
            },
            "measurement_type": {"type": "string", "enum": ["IdVg", "IdVd", "CV", "Other"]},
            "reasoning": {"type": "string", "description": "one or two sentences on the evidence used"},
        },
        "required": ["columns", "measurement_type", "reasoning"],
    },
}

PLAN_TOOL = {
    "name": "analysis_plan",
    "description": "Turn a free-text description of an electrical measurement into a plotting/extraction plan.",
    "input_schema": {
        "type": "object",
        "properties": {
            "x": {"type": "string", "description": "column to use as x (canonical name or header)"},
            "y": {"type": "string", "description": "column to use as y (canonical name or header)"},
            "y_scale": {"type": "string", "enum": ["linear", "log"]},
            "abs_y": {"type": "boolean", "description": "plot |y| (true for currents on a log axis)"},
            "x_label": {"type": "string", "description": "axis label with unit, e.g. 'V (V)'"},
            "y_label": {"type": "string", "description": "axis label with unit, e.g. 'P (µC/cm²)'"},
            "analysis": {"type": "string", "enum": ["PV", "IV", "none"],
                         "description": "PV: ferroelectric P–V loop (Pr, Vc); IV: two-terminal leakage (J at a bias); none: plot only"},
            "thickness_nm": {"type": "number", "description": "film thickness if stated (for Ec = Vc / t)"},
            "area_um2": {"type": "number", "description": "device area if stated"},
            "notes": {"type": "string", "description": "one or two sentences: assumptions and caveats"},
        },
        "required": ["x", "y", "y_scale", "abs_y", "x_label", "y_label", "analysis", "notes"],
    },
}

SYSTEM = ("You assist a semiconductor device-research group. You map parameter-analyzer exports "
          "(Keysight B1500, Keithley 4200, custom scripts) to canonical quantities and plan analyses. "
          "Use only evidence in the headers, units and numbers shown. If unsure, say so in the reasoning "
          "or notes rather than guessing. Never invent numerical results.")


def get_secret(name: str) -> str | None:
    """Streamlit secret (hosted app: Settings > Secrets; local: .streamlit/secrets.toml) or environment variable."""
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name)


def get_key(explicit: str | None = None) -> str | None:
    return explicit or get_secret("ANTHROPIC_API_KEY")


def _strict(schema):
    """Copy of a JSON schema with additionalProperties: false on every object (required by structured outputs
    and strict tools)."""
    if isinstance(schema, dict):
        out = {k: _strict(v) for k, v in schema.items()}
        if out.get("type") == "object":
            out["additionalProperties"] = False
        return out
    if isinstance(schema, list):
        return [_strict(v) for v in schema]
    return schema


def _call(tool: dict, prompt: str, key: str, model: str) -> dict:
    """Schema-constrained answer. First choice: structured outputs (output_config.format, JSON schema).
    Fallback: a strict tool with tool_choice auto. Forced tool_choice ("tool"/"any") is not used because
    Claude Sonnet 5.5 rejects it."""
    import anthropic
    client = anthropic.Anthropic(api_key=key)
    schema = _strict(tool["input_schema"])
    bad_request = getattr(anthropic, "BadRequestError", Exception)
    try:
        resp = client.messages.create(
            model=model, max_tokens=4000, system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            extra_body={"output_config": {"format": {"type": "json_schema", "schema": schema}}},
        )
        text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
        if text.strip():
            return json.loads(text)
    except bad_request:
        pass                                          # model or API without structured outputs: use a strict tool
    resp = client.messages.create(
        model=model, max_tokens=4000, system=SYSTEM,
        tools=[{**tool, "input_schema": schema, "strict": True}], tool_choice={"type": "auto"},
        messages=[{"role": "user", "content": f"{prompt}\n\nAnswer by calling the {tool['name']} tool."}],
    )
    for block in resp.content:
        if getattr(block, "type", "") == "tool_use":
            return dict(block.input)
    raise RuntimeError("The model returned no structured answer.")


def _enum(value, allowed: list[str]):
    """Structured outputs do not guarantee the capitalization of enum strings: match case-insensitively."""
    if not isinstance(value, str):
        return value
    return {a.lower(): a for a in allowed}.get(value.strip().lower(), value)


def propose_mapping(filename: str, preview: str, key: str, model: str = DEFAULT_MODEL) -> dict:
    prompt = (f"File: {filename}\nFirst rows (header first):\n```\n{preview}\n```\n"
              "Map every column. Use 'ignore' for derived quantities (gm, SS, log, sqrt) and bookkeeping columns.")
    out = _call(MAPPING_TOOL, prompt, key, model)
    out["measurement_type"] = _enum(out.get("measurement_type"), ["IdVg", "IdVd", "CV", "Other"])
    for col in out.get("columns", []):
        col["canonical"] = _enum(col.get("canonical"), CANONICAL_ENUM)
    return out


def propose_plan(description: str, columns: list[str], preview: str, key: str, model: str = DEFAULT_MODEL) -> dict:
    prompt = (f"Measurement description from the researcher:\n\"{description}\"\n\n"
              f"Available columns: {json.dumps(columns)}\nFirst rows:\n```\n{preview}\n```\n"
              "Choose x and y from the available columns and the analysis that matches the description.")
    out = _call(PLAN_TOOL, prompt, key, model)
    out["y_scale"] = _enum(out.get("y_scale"), ["linear", "log"])
    out["analysis"] = _enum(out.get("analysis"), ["PV", "IV", "none"])
    return out
