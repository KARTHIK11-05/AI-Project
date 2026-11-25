"""The chat box (Task 5.9, TRD 13, D79).

It filters the current scan's candidates by quadrant and answers a question about one
candidate or one alert from that record's JSON, with the number check: an answer holding
a number the record lacks is replaced by the record's template. It does not compare
across scans in v2.
"""
from __future__ import annotations

import json
import re
from typing import Callable, Mapping, Sequence

import streamlit as st

from agents import news_agent, reasoning

CROSS_SCAN = re.compile(r"\b(previous|earlier|last|older|past|other|yesterday'?s?)\s+scans?\b"
                        r"|\bcompare\b.*\bscans?\b|\bacross\s+scans\b|\bscans?\s+ago\b", re.I)
REFUSAL = ("I answer about one candidate or one alert from the current scan only; "
           "comparing across scans is not part of v2.")
FALLBACK = "I can only answer from the record without adding figures. What it says: "
PROMPT = ("Answer the question about this {kind} in two or three sentences, using only the JSON "
          "below. Use only numbers that appear in the JSON. If the JSON does not answer it, say "
          "so.\n\nQuestion: {question}\n\nJSON:\n{payload}\n")


def filter_by_quadrant(records: Sequence[Mapping], quadrant: str | None) -> list[Mapping]:
    return [r for r in records if not quadrant or r.get("quadrant") == quadrant]


def answer(question: str, record: Mapping, *, llm: Callable[[str], str] | None = None,
           kind: str = "trade candidate") -> reasoning.Explanation:
    if CROSS_SCAN.search(question):
        return reasoning.Explanation(REFUSAL, "refused")
    payload = reasoning.explain_input(record)
    llm = llm or reasoning.ollama_text
    try:
        text = llm(PROMPT.format(kind=kind, question=question,
                                 payload=json.dumps(payload, sort_keys=True, default=str))).strip()
    except Exception as exc:
        return reasoning.Explanation(FALLBACK + reasoning.template(record), "template",
                                     error=f"{type(exc).__name__}: {exc}")
    bad = reasoning.number_check(text, payload)
    if bad or not text:
        return reasoning.Explanation(FALLBACK + reasoning.template(record), "template", rejected=bad)
    return reasoning.Explanation(text, "llm")


def _current_records(store) -> list[dict]:
    result = st.session_state.get("scan")
    if result is not None:
        return [c.to_record() for c in result.immediate]
    latest = store.query("SELECT scan_id FROM scans ORDER BY created_at DESC LIMIT 1")
    if not latest:
        return []
    return [store.get_json("candidates", "record", scan_id=latest[0]["scan_id"], ticker=r["ticker"])
            for r in store.query("SELECT ticker FROM candidates WHERE scan_id = ? AND bucket = 'immediate' "
                                 "ORDER BY ticker", (latest[0]["scan_id"],))]


def chat_box(store) -> None:
    st.subheader("Ask")
    records = _current_records(store)
    quadrants = sorted({r.get("quadrant") for r in records if r.get("quadrant")})
    quadrant = st.selectbox("Quadrant", ["All"] + quadrants, key="chat_quadrant")
    shown = filter_by_quadrant(records, None if quadrant == "All" else quadrant)
    st.caption("Candidates: " + (", ".join(r["ticker"] for r in shown) if shown else "none"))
    subjects = {f"Candidate {r['ticker']}": ("trade candidate", r) for r in shown}
    for a in news_agent.alerts(store, unseen_only=False)[-20:]:
        subjects[f"Alert {a.ticker} {a.id}"] = ("news alert", a.to_record())
    if not subjects:
        return
    choice = st.selectbox("About", list(subjects), key="chat_subject")
    question = st.text_input("Question", key="chat_question")
    if st.button("Ask", key="chat_ask") and question.strip():
        kind, record = subjects[choice]
        st.session_state["chat_answer"] = answer(question, record, kind=kind)
    if "chat_answer" in st.session_state:
        st.write(st.session_state["chat_answer"].text)
