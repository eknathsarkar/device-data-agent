"""LLM layer: the structured (tool-use) answer is parsed correctly. Uses a fake client, no network."""
from __future__ import annotations

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dda import llm  # noqa: E402


class _Block:
    def __init__(self, data):
        self.type, self.input = "tool_use", data


def _fake_anthropic(answer, seen):
    class Messages:
        def create(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="ok"), _Block(answer)])

    class Client:
        def __init__(self, api_key=None):
            self.messages = Messages()

    return types.SimpleNamespace(Anthropic=Client)


def test_mapping_and_plan():
    seen = {}
    ans = {"columns": [{"header": "Bias", "canonical": "V", "unit": "V"}, {"header": "Cap", "canonical": "C", "unit": "pF"}],
           "measurement_type": "CV", "reasoning": "capacitance in pF vs bias"}
    sys.modules["anthropic"] = _fake_anthropic(ans, seen)
    out = llm.propose_mapping("x.csv", "Bias, Cap\n-1, 12.3", key="k")
    assert out["measurement_type"] == "CV" and out["columns"][1]["unit"] == "pF"
    assert seen["tool_choice"] == {"type": "tool", "name": "report_mapping"} and seen["model"] == llm.DEFAULT_MODEL
    plan = {"x": "V", "y": "P", "y_scale": "linear", "abs_y": False, "x_label": "V (V)", "y_label": "P (µC/cm²)",
            "analysis": "PV", "thickness_nm": 10, "notes": "HZO loop"}
    sys.modules["anthropic"] = _fake_anthropic(plan, seen)
    out = llm.propose_plan("P-V loop of 10 nm HZO", ["V", "P"], "V, P\n-3, -25", key="k")
    assert out["analysis"] == "PV" and out["thickness_nm"] == 10


if __name__ == "__main__":
    test_mapping_and_plan()
    print("PASS test_mapping_and_plan")
