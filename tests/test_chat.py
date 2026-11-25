"""Task 5.9: the chat box (TRD 13, D79)."""
from __future__ import annotations

import pytest

from agents import reasoning
from test_app_scan import record
from ui import chat

pytestmark = pytest.mark.phase5


def test_chat_filters_candidates_by_quadrant():
    records = [record("A.NS") | {"quadrant": "less time, high ROI"},
               record("B.NS") | {"quadrant": "more time, low ROI"},
               record("C.NS") | {"quadrant": "less time, high ROI"}]
    assert [r["ticker"] for r in chat.filter_by_quadrant(records, "less time, high ROI")] == ["A.NS", "C.NS"]
    assert len(chat.filter_by_quadrant(records, None)) == 3


def test_chat_answer_passes_number_check_or_falls_back():
    r = record("A.NS")
    good = chat.answer("What is the stop?", r, llm=lambda p: "The stop is 96.00, below the entry of 100.")
    assert good.source == "llm" and "96.00" in good.text
    bad = chat.answer("What is the stop?", r, llm=lambda p: "The stop is 95, and it may gain 30%.")
    assert bad.source == "template" and set(bad.rejected) == {"95", "30"}
    assert bad.text.startswith(chat.FALLBACK) and reasoning.number_check(bad.text, reasoning.explain_input(r)) == ()


def test_chat_refuses_cross_scan_comparison():
    calls = []
    for q in ("How does this compare with the previous scan?", "Was it in yesterday's scan?",
              "Compare A.NS across scans"):
        out = chat.answer(q, record("A.NS"), llm=lambda p: calls.append(p) or "x")
        assert out.source == "refused" and out.text == chat.REFUSAL
    assert calls == []


def test_chat_box_answers_about_an_alert(env):  # noqa: F811
    from streamlit.testing.v1 import AppTest
    from test_app_pages import alert
    from test_app_scan import APP
    alert(env.store, "n1")
    env.monkeypatch.setattr(reasoning, "ollama_text", lambda prompt: "A confirmed regulatory story.")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.selectbox(key="chat_subject").set_value("Alert ACME.NS n1").run()
    at.sidebar.text_input(key="chat_question").input("What happened?").run()
    at.sidebar.button(key="chat_ask").click().run()
    assert not at.exception
    assert any("A confirmed regulatory story." in m.value for m in at.sidebar.markdown)


from test_app_scan import env  # noqa: E402,F401  (fixture)
