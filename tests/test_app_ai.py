"""Headless UI check of the 'AI: propose mapping' button with a fake Anthropic client (no network, no key).
The fake answers in lower case, as structured outputs may: the app must normalize it and update the type radio."""
from __future__ import annotations

import json
import sys
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CALLS: list = []


class _BadRequest(Exception):
    pass


class _Messages:
    def create(self, **kw):
        CALLS.append(kw)
        ans = {"columns": [{"header": "V", "canonical": "vg", "unit": ""}], "measurement_type": "idvg",
               "reasoning": "fake answer for the test"}
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(ans))])


class _Client:
    def __init__(self, api_key=None):
        self.messages = _Messages()


def test_ai_mapping_button():
    sys.modules["anthropic"] = types.SimpleNamespace(Anthropic=_Client, BadRequestError=_BadRequest)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    next(b for b in at.button if b.label == "Load demo").click().run()
    next(t for t in at.text_input if t.label == "Anthropic API key").set_value("sk-test").run()
    cfg = at.session_state["cfg"]
    sigs = [b.key.replace("ai_", "") for b in at.button if b.label == "AI: propose mapping"]
    target = next(s for s in sigs if cfg[s]["meas_type"] == "CV")
    next(b for b in at.button if b.key == f"ai_{target}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert len(CALLS) == 1 and "output_config" in CALLS[0]["extra_body"]
    assert at.session_state["cfg"][target]["meas_type"] == "IdVg"
    assert at.session_state[f"mt_{target}"] == "IdVg"


if __name__ == "__main__":
    test_ai_mapping_button()
    print("PASS test_ai_mapping_button")
