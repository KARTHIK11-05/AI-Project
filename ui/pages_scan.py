"""Status and Scan pages, and the candidate card (Task 5.7, TRD 13, D79).

The card shows the candidate record as the scan scored it, the live overlays (sentiment,
fundamentals, active alerts) with the statement that they carry no backtest claim, an
optional chart, an explanation on request (number-checked, `agents.reasoning`) and a
Take paper trade button. It shows no position size: the system never sizes a trade
(rule 3, D17).
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

import config
from agents import maintenance, position_monitor, reasoning
from agents.sentiment import card_sentiment
from core.calendar import IST
from decision import scanner
from models import registry

FIELDS = (("Entry", "entry", "{:,.2f}"), ("Stop", "stop", "{:,.2f}"), ("Target", "target", "{:,.2f}"),
          ("Reward to risk", "rr", "{:.2f}"), ("Risk %", "risk_pct", "{:.2f}%"),
          ("Calibrated probability", "p_cal", "{:.1%}"), ("After SMC", "p_adj", "{:.1%}"),
          ("Predicted ROI %", "predicted_roi_pct", "{:.2f}%"), ("Expected days", "expected_days", "{:.0f}"),
          ("SMC status", "smc_status", "{}"), ("Quadrant", "quadrant", "{}"))


def _fmt(value, pattern: str) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    try:
        return pattern.format(value)
    except (TypeError, ValueError):
        return str(value)


def _beat(store, thread: str) -> dict | None:
    rows = store.query("SELECT * FROM heartbeats WHERE thread = ?", (thread,))
    return rows[0] if rows else None


def status_page(store) -> None:
    st.title("Status")
    status = store.get_system_status()
    st.metric("System status", status["status"] if status else "not started")
    selftest = _beat(store, "selftest")
    st.write("Self-test: " + (f"last passed {selftest['last_beat']}" if selftest and not selftest["last_error"]
                              else f"failed: {selftest['last_error']}" if selftest else "not run yet"))
    try:
        c = registry.read_champion()
        st.write(f"Champion: **{c.model_name} {c.version}**, trained through {c.trained_through}, "
                 f"threshold {c.threshold}")
    except registry.RegistryError as exc:
        st.error(f"No champion: {exc}")
    prices_panel(store, status)
    scans = store.query("SELECT scan_id, asof, created_at FROM scans ORDER BY created_at DESC LIMIT 1")
    st.write("Last scan: " + (f"{scans[0]['scan_id']} at {scans[0]['created_at']}" if scans else "none"))
    st.subheader("Thread heartbeats")
    beats = store.query("SELECT thread, last_beat, last_error FROM heartbeats ORDER BY thread")
    if beats:
        st.dataframe(pd.DataFrame(beats), hide_index=True)
    else:
        st.info("No heartbeats yet.")


def prices_panel(store, status) -> None:
    """How far the prices go, the last downloads, and the Update prices button (D86)."""
    try:
        upto = scanner.last_trading_day().isoformat()
    except Exception as exc:                        # no lake yet: say so rather than fail
        upto = f"unknown ({type(exc).__name__})"
    full = _beat(store, maintenance.job_thread("lake_refresh"))
    top_up = _beat(store, maintenance.job_thread("price_top_up"))
    st.write(f"Prices to {upto}. Last full download: {full['last_beat'] if full else 'none recorded'}; "
             f"last top-up: {top_up['last_beat'] if top_up else 'none recorded'}.")
    busy = bool(status) and status["status"] in position_monitor.PAUSED
    if st.button("Update prices now", key="update_prices", disabled=busy,
                 help="Adds the latest days for every stock (about three minutes). "
                      "A day's bar is taken from " + config.PRICE_TOP_UP_AFTER + " IST."):
        with st.spinner("Updating prices..."):
            error = maintenance.run_now(store, "price_top_up")
        if error:
            st.error(f"Price update failed: {error}")
        else:
            st.success("Prices updated.")


def run_scan(store):
    """The scan the button runs: the latest trading day in the lake, on the whole universe."""
    return scanner.scan(scanner.last_trading_day(), store=store)


def scan_page(store) -> None:
    st.title("Scan")
    if st.button("Run scan", key="run_scan"):
        with st.spinner("Scanning the universe (about two minutes)..."):
            st.session_state["scan"] = run_scan(store)
    result = st.session_state.get("scan")
    if result is None:
        st.info("Press Run scan to scan the latest trading day.")
        return
    st.caption(f"Scan {result.scan_id}" + (" (served from today's saved scan)" if result.cached else ""))
    st.caption(result.note)
    if result.wait:
        st.warning("Wait: no candidate passed every stage today.")
        counts = pd.DataFrame({"stage": list(result.stage_counts), "count": list(result.stage_counts.values())})
        st.dataframe(counts, hide_index=True)
    for candidate in result.immediate[:config.MAX_CANDIDATES]:
        card(store, result, candidate.to_record())
    if result.watchlist:
        st.subheader("Added to the watchlist")
        st.dataframe(pd.DataFrame([{"ticker": c.ticker, "trigger level": c.trigger_level}
                                   for c in result.watchlist]), hide_index=True)


def card(store, result, record: dict) -> None:
    ticker = record["ticker"]
    with st.container(border=True):
        st.subheader(f"{ticker}  ·  signal {record['signal_date']}")
        cols = st.columns(4)
        for i, (label, key, pattern) in enumerate(FIELDS):
            cols[i % 4].metric(label, _fmt(record.get(key), pattern))
        alerts = record.get("active_alerts") or []
        st.write("Active alerts: " + (", ".join(alerts) if alerts else "none"))
        s = card_sentiment(ticker, store=store, now=datetime.now(IST))
        st.write(f"Sentiment: {s.label}" + (f" ({s.score:+.2f} over {s.n} headlines)" if s.available else ""))
        fundamentals = record.get("fundamentals") or {}
        st.write("Fundamentals: " + (", ".join(f"{k} {v}" for k, v in sorted(fundamentals.items()))
                                     if fundamentals else "none stored"))
        st.caption(scanner.OVERLAY_NOTE)
        if st.toggle("Show chart", key=f"chart:{result.scan_id}:{ticker}"):
            try:
                from charts.component import card_html
                st.components.v1.html(card_html(ticker, record["signal_date"]), height=config.CHART_HEIGHT + 40)
            except Exception as exc:
                st.info(f"Chart unavailable: {exc}")
        key = f"explain:{result.scan_id}:{ticker}"
        if st.button("Explain", key=f"btn-{key}"):
            st.session_state[key] = reasoning.explain(record, llm=reasoning.ollama_text)
        if key in st.session_state:
            exp = st.session_state[key]
            st.write(exp.text)
            st.caption("Explanation: " + ("local model, every number checked against the record"
                                          if exp.source == "llm" else "fixed template"))
        if st.button("Take paper trade", key=f"take:{result.scan_id}:{ticker}"):
            try:
                tid = position_monitor.take_paper_trade(
                    record, store=store, model_version=f"{result.model_name}/{result.model_version}",
                    scan_id=result.scan_id)
                st.success(f"Paper trade {tid} recorded. No order is placed.")
            except ValueError as exc:
                st.info(str(exc))
