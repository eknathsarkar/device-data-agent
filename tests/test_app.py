"""Headless UI test: load demo data and render every tab without exceptions.
Run: python tests/test_app.py   (or python -m pytest -q)"""
from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_demo_flow():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    demo = next(b for b in at.sidebar.button if b.label == "Load demo")
    demo.click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(s.value for s in at.success)
    assert "devices" in text, text
    # screening flagged the leaky and dead devices
    keep_tables = [d for d in at.get("arrow_data_frame")]
    assert at.session_state["keep"]["IdVg"]["nFET_D07"] is False
    assert at.session_state["keep"]["IdVg"]["nFET_D09"] is False
    assert at.session_state["keep"]["IdVg"]["nFET_D01"] is True
    # switch geometry to GAA and re-run
    at.radio(key="g_structure").set_value("GAA nanosheet").run()
    assert not at.exception, [e.value for e in at.exception]
    # publish: parameter distribution
    at.radio(key="pub_kind").set_value("Parameter distribution").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


if __name__ == "__main__":
    at = test_demo_flow()
    print("PASS test_demo_flow")
    print("success:", [s.value for s in at.success])
    print("log entries:", len(at.session_state["log"]))
    for row in at.session_state["log"][:12]:
        print("  ", row)
    sys.exit(0)
