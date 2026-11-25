"""Task 5.8: Watchlist, Positions, Alerts and Learning pages (TRD 13, D79)."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from test_app_scan import APP, env, text  # noqa: F401  (env is a fixture)

pytestmark = pytest.mark.phase5


def run(page):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.radio(key="page").set_value(page).run()
    return at


def watch(store, ticker, status="watching", changed_at=None, reason=None):
    store.write_watchlist({"ticker": ticker, "trigger_level": 100.0, "stop": 95.0, "status": status,
                           "added_at": "2026-11-20T16:00:00+05:30", "changed_at": changed_at,
                           "reason": reason})


def test_watchlist_page_shows_promotions_since_last_visit(env):
    store = env.store
    watch(store, "OLD.NS", "promoted", "2026-11-21T11:00:00+05:30", "near the trigger")
    store.write_heartbeat("dashboard.watchlist_visit", at="2026-11-22T09:00:00+05:30")
    watch(store, "NEW.NS", "promoted", "2026-11-24T11:00:00+05:30", "ranked Immediate by scan x")
    watch(store, "WAIT.NS")
    at = run("Watchlist")
    assert not at.exception
    since, waiting = at.dataframe[0].value, at.dataframe[1].value
    assert list(since["ticker"]) == ["NEW.NS"]
    assert list(waiting["ticker"]) == ["WAIT.NS"]
    beat = store.query("SELECT last_beat FROM heartbeats WHERE thread = 'dashboard.watchlist_visit'")
    assert beat[0]["last_beat"] > "2026-11-22T09:00:00+05:30"            # this visit is recorded


def position(store, tid, status, outcome="open", r=None):
    store.write_position({"trade_id": tid, "ticker": tid.split("@")[0], "entry_date": "2026-11-21",
                          "entry": 100.0, "stop": 96.0, "target": 112.0, "status": status,
                          "outcome": outcome, "r_multiple": r, "model_version": "xgb/v1",
                          "signal_date": "2026-11-20", "exit_date": "2026-11-24" if r is not None else None,
                          "days_held": 2 if r is not None else None})


def test_positions_page_shows_open_and_closed_with_r(env):
    position(env.store, "A.NS@2026-11-20", "open")
    position(env.store, "B.NS@2026-11-20", "closed", "target", 2.8)
    position(env.store, "C.NS@2026-11-20", "closed", "stop", -1.05)
    at = run("Positions")
    open_, closed = at.dataframe[0].value, at.dataframe[1].value
    assert list(open_["ticker"]) == ["A.NS"]
    assert dict(zip(closed["ticker"], closed["r_multiple"])) == {"B.NS": 2.8, "C.NS": -1.05}
    assert "Win rate 50.0%" in text(at)


def alert(store, eid, acknowledged=0):
    store.write_news_event({"id": eid, "timestamp": "2026-11-24T10:00:00+05:30", "ticker": "ACME.NS",
                            "category": "regulatory or legal", "state": "confirmed", "confidence": "low",
                            "sources": [{"name": "NSE", "tier": 0}],
                            "summary": "Confirmed story on ACME.NS, rated high. NSE: \"SEBI order\"",
                            "impact": {"severity": "high", "direction": "down", "band": "2-5%"},
                            "acknowledged": acknowledged, "alerted_at": "2026-11-24T10:05:00+05:30"})


def test_alert_requires_acknowledgement(env):
    alert(env.store, "n1")
    at = run("Alerts")
    assert "band 2-5%" in text(at)
    at.button(key="ack:n1").click().run()
    assert env.store.query("SELECT acknowledged FROM news_events")[0]["acknowledged"] == 1
    assert not [b for b in at.button if b.key == "ack:n1"]
    assert "Acknowledged" in text(at)


def test_learning_page_shows_drift_status_and_retrain_history_with_before_after_metrics(env, monkeypatch):
    from agents import learning
    monkeypatch.setattr(learning, "champion_oos", lambda **kw: ("xgb/v1", 0.4))
    store = env.store
    for i in range(30):
        store.write_learning({"trade_id": f"X{i}", "candidate_record": {}, "outcome": "stop",
                              "r_multiple": -1.0, "days_held": 3, "model_version": "xgb/v1"})
    learning.check_drift(store=store, champion_version="xgb/v1", oos_win_rate=0.4)
    store.write_retrain({"run_id": "r1", "trigger": "drift", "champion_version": "xgb/v1",
                         "challenger_version": "xgb/v2", "champion_metric": 0.25,
                         "challenger_metric": 0.31, "promoted": 1, "timestamp": "2026-11-25T20:00:00+05:30"})
    at = run("Learning")
    assert not at.exception
    body = text(at)
    assert "40.0%" in body and "30" in body
    assert "DRIFT" in body and "A retrain is queued" in body
    runs = at.dataframe[0].value
    row = runs.iloc[0]
    assert (row["champion_metric"], row["challenger_metric"], row["promoted"]) == (0.25, 0.31, "yes")
