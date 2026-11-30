"""LLM layer: the schema-constrained answer is requested and parsed correctly. Uses a fake client, no network.
Covers both paths: structured outputs (output_config.format) and the strict-tool fallback."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dda import llm  # noqa: E402


class _BadRequest(Exception):
    pass


def _fake_anthropic(answer, calls, structured_ok=True):
    class Messages:
        def create(self, **kw):
            calls.append(kw)
            if "extra_body" in kw:
                if not structured_ok:
                    raise _BadRequest("output_config not supported")
                return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(answer))])
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="ok"),
                                                  types.SimpleNamespace(type="tool_use", input=answer)])

    class Client:
        def __init__(self, api_key=None):
            self.messages = Messages()

    return types.SimpleNamespace(Anthropic=Client, BadRequestError=_BadRequest)


def _all_objects_closed(schema) -> bool:
    if isinstance(schema, dict):
        if schema.get("type") == "object" and schema.get("additionalProperties") is not False:
            return False
        return all(_all_objects_closed(v) for v in schema.values())
    if isinstance(schema, list):
        return all(_all_objects_closed(v) for v in schema)
    return True


def test_mapping_and_plan():
    calls = []
    ans = {"columns": [{"header": "Bias", "canonical": "V", "unit": "V"}, {"header": "Cap", "canonical": "C", "unit": "pF"}],
           "measurement_type": "CV", "reasoning": "capacitance in pF vs bias"}
    sys.modules["anthropic"] = _fake_anthropic(ans, calls)
    out = llm.propose_mapping("x.csv", "Bias, Cap\n-1, 12.3", key="k")
    assert out["measurement_type"] == "CV" and out["columns"][1]["unit"] == "pF"
    kw = calls[-1]
    fmt = kw["extra_body"]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and _all_objects_closed(fmt["schema"])
    assert "tool_choice" not in kw and kw["model"] == llm.DEFAULT_MODEL
    plan = {"x": "V", "y": "P", "y_scale": "linear", "abs_y": False, "x_label": "V (V)", "y_label": "P (µC/cm²)",
            "analysis": "PV", "thickness_nm": 10, "notes": "HZO loop"}
    sys.modules["anthropic"] = _fake_anthropic(plan, calls)
    out = llm.propose_plan("P-V loop of 10 nm HZO", ["V", "P"], "V, P\n-3, -25", key="k")
    assert out["analysis"] == "PV" and out["thickness_nm"] == 10


def test_strict_tool_fallback():
    calls = []
    ans = {"columns": [{"header": "GateV", "canonical": "Vg", "unit": ""}], "measurement_type": "IdVg", "reasoning": "r"}
    sys.modules["anthropic"] = _fake_anthropic(ans, calls, structured_ok=False)
    out = llm.propose_mapping("y.xlsx", "GateV\n-2", key="k")
    assert out["measurement_type"] == "IdVg"
    kw = calls[-1]
    assert kw["tool_choice"] == {"type": "auto"} and kw["tools"][0]["strict"] is True
    assert _all_objects_closed(kw["tools"][0]["input_schema"])


if __name__ == "__main__":
    test_mapping_and_plan()
    print("PASS test_mapping_and_plan")
    test_strict_tool_fallback()
    print("PASS test_strict_tool_fallback")
