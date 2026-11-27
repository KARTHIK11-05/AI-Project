"""Task 5.6: explanations and the number check (TRD 13, rule 10, D78)."""
from __future__ import annotations

import numpy as np
import pytest
import requests

from agents import reasoning as rs

pytestmark = pytest.mark.phase5

RECORD = {"ticker": "INFY.NS", "signal_date": "2026-11-20", "entry": 1523.4, "stop": 1462.464,
          "target": 1706.208, "risk_pct": 4.0, "rr": 3.0, "p_raw": 0.38, "p_cal": 0.4321,
          "p_adj": 0.4512, "smc_status": "confirm", "predicted_roi_pct": 1.84, "expected_days": 9.0,
          "quadrant": "less time, high ROI", "active_alerts": [], "trigger_level": 1500.0,
          "drivers": {"zone_touches": 3}}


def fixed(text):
    return lambda prompt: text


@pytest.mark.gate
def test_explanation_number_check():
    text = "INFY.NS bounced off support. It could rise 25% in 12 days."
    out = rs.explain(RECORD, llm=fixed(text))
    assert out.source == "template" and out.text == rs.template(RECORD)
    assert set(out.rejected) == {"25", "12"}


def test_explanation_with_only_input_numbers_passes():
    text = ("INFY.NS bounced off support at 1500 on 2026-11-20. Entry 1523.4, stop 1462.46, "
            "target 1706.21, a reward of 3 times the 4% risk; the calibrated chance is 43.2%, "
            "45.1% after the SMC check, with 3 touches of the zone.")
    out = rs.explain(RECORD, llm=fixed(text))
    assert out.source == "llm" and out.text == text and out.rejected == ()


def test_number_formats_handled():
    record = {"price": 1250.0, "share": 0.4321, "move_pct": -3.456, "count": 12}
    assert rs.number_check("price 1,250 and 1250.00", record) == ()        # separators, trailing zeros
    assert rs.number_check("0.43 and 0.4", record) == ()                    # rounded to what is shown
    assert rs.number_check("a fall of 3.46%", record) == ()                 # percent sign, magnitude
    assert rs.number_check("0.44", record) == ("0.44",)                     # wrong rounding
    assert rs.number_check("13 days", record) == ("13",)
    assert rs.number_check("in Q2, v1 of TCS.NS", record) == ()             # not figures
    assert rs.number_check("12,000", record) == ("12,000",)


def test_ollama_down_falls_back_to_template():
    def down(prompt):
        raise requests.ConnectionError("connection refused")
    out = rs.explain(RECORD, llm=down)
    assert out.source == "template" and "ConnectionError" in out.error


def test_template_contains_only_input_numbers():
    rng = np.random.default_rng(42)
    for _ in range(50):
        entry = float(rng.uniform(10, 5000))
        record = {**RECORD, "entry": entry, "stop": entry * 0.96, "target": entry * 1.12,
                  "p_cal": float(rng.uniform(0, 1)), "p_adj": float(rng.uniform(0, 1)),
                  "predicted_roi_pct": float(rng.normal(1, 3)), "expected_days": float(rng.integers(1, 60))}
        text = rs.template(record)
        assert rs.number_check(text, rs.explain_input(record)) == (), text


def test_alert_template_passes_the_check():
    alert = {"ticker": "ACME.NS", "category": "regulatory or legal", "state": "confirmed",
             "confidence": "low", "impact": {"direction": "down", "band": "2-5%"}}
    text = rs.template(alert)
    assert "ACME.NS" in text and rs.number_check(text, alert) == ()


@pytest.mark.network
def test_real_local_model_explains_a_candidate():
    out = rs.explain(RECORD)
    assert out.text
    assert rs.number_check(out.text, rs.explain_input(RECORD)) == ()
