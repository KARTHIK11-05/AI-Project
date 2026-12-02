"""Task 4.10: the one-week live run's cycle command and alert-volume review (D71).

The store is a fresh SQLite file per test; news_events rows are written directly, as a
week of cycles would leave them.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

import config
from agents import alert_volume as av, news_agent as na
from core.calendar import IST
from core.state import StateStore

pytestmark = pytest.mark.phase4

START = datetime(2026, 11, 26, 0, 0, tzinfo=IST)


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def _event(store, eid, ticker, *, at, alerted_hours=None, state="confirmed", severity="high"):
    """A stored story first seen at `at`; alerted `alerted_hours` after the start if given."""
    impact = None if state == "unconfirmed" else {"severity": severity, "direction": "down"}
    store.write_news_event({
        "id": eid, "timestamp": at.isoformat(), "ticker": ticker, "category": "regulatory",
        "state": state, "confidence": "low", "sources": [{"name": "Economic Times", "tier": 1}],
        "summary": f"{state.capitalize()} regulatory story on {ticker}, rated {severity}. "
                   f"Economic Times: \"{ticker} headline {eid}\"",
        "impact": impact, "acknowledged": 0,
        "alerted_at": (START + timedelta(hours=alerted_hours)).isoformat()
        if alerted_hours is not None else None})


def _week(store):
    # day 1: two on ACME, one on BOLT; day 2: one on ACME; day 3: none
    _event(store, "e1", "ACME.NS", at=START + timedelta(hours=9), alerted_hours=9.5)
    _event(store, "e2", "ACME.NS", at=START + timedelta(hours=11), alerted_hours=11.5)
    _event(store, "e3", "BOLT.NS", at=START + timedelta(hours=12), alerted_hours=12.5)
    _event(store, "e4", "ACME.NS", at=START + timedelta(hours=33), alerted_hours=33.5)
    # stored, never alerted: low severity, and unconfirmed
    _event(store, "e5", "BOLT.NS", at=START + timedelta(hours=40), severity="low")
    _event(store, "e6", "ACME.NS", at=START + timedelta(hours=50), state="unconfirmed")
    # published before the run began, stored by its first cycle, not alerted
    _event(store, "e7", "BOLT.NS", at=START - timedelta(hours=10), severity="low")
    # alerted before the run began: outside the window
    _event(store, "e0", "BOLT.NS", at=START - timedelta(hours=30), alerted_hours=-29)


def test_alert_volume_summary_from_news_events(store):
    _week(store)
    s = av.alert_volume_summary(store, start=START, days=3)
    assert s.alert_ids == ("e1", "e2", "e3", "e4")
    assert s.per_day == {"2026-11-26": 3, "2026-11-27": 1, "2026-11-28": 0}
    assert s.per_ticker == {"ACME.NS": 3, "BOLT.NS": 1}
    assert s.per_day_ticker[("2026-11-26", "ACME.NS")] == 2
    # rolling 24 h windows, as _send_alerts counts them: e1-e3 in one, and e2-e4 in the one
    # ending at e4 (e1, sent exactly 24 h before, has left it)
    assert s.max_window_total == 3
    assert s.max_window_per_ticker == {"ACME.NS": 2, "BOLT.NS": 1}
    assert s.within_limits
    assert [(r["id"], r["why"]) for r in s.not_alerted] == [("e7", "severity low"),
                                                            ("e5", "severity low"),
                                                            ("e6", "unconfirmed")]


def test_alert_volume_flags_a_window_over_the_limit(store):
    for i in range(config.NEWS_ALERT_MAX_PER_TICKER + 1):
        _event(store, f"x{i}", "ACME.NS", at=START + timedelta(hours=i), alerted_hours=i + 0.5)
    s = av.alert_volume_summary(store, start=START, days=1)
    assert s.max_window_per_ticker["ACME.NS"] == config.NEWS_ALERT_MAX_PER_TICKER + 1
    assert not s.within_limits


def _cycles(path):
    rows = [{"at": (START + timedelta(minutes=30 * i)).isoformat(), "tickers": 2, "written": 0,
             "alerted": 0, "held_back": 0, "errors": 0, "failures": ["Mint"] if i == 1 else [],
             "seconds": 4.0} for i in range(3)]
    rows.append({"at": (START + timedelta(hours=5)).isoformat(), "tickers": 2, "written": 1,
                 "alerted": 1, "held_back": 0, "errors": 0, "failures": [], "seconds": 6.0})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_alert_review_report(store, tmp_path):
    _week(store)
    review = {"false": {"e2": "an old story re-reported"},
              "missed": [{"date": "2026-11-27", "ticker": "BOLT.NS",
                          "headline": "Bolt Industries wins a large order",
                          "why": "headline used a short name"}]}
    s = av.alert_volume_summary(store, start=START, days=3)
    cycles = av.read_cycles(_cycles(tmp_path / "cycles.jsonl"), start=START, days=3)
    text = av.render_alert_review(s, cycles=cycles, review=review)
    assert text == av.render_alert_review(s, cycles=cycles, review=review)      # deterministic
    assert f"at most {config.NEWS_ALERT_MAX_PER_TICKER} per ticker" in text
    assert f"{config.NEWS_ALERT_MAX_TOTAL} in all" in text
    assert "| 2026-11-26 | 3 |" in text
    assert "| ACME.NS | 3 | 2 |" in text                    # alerts, busiest 24 h
    assert "Within the limits" in text
    assert "an old story re-reported" in text              # a false alert, with the reason
    assert "Bolt Industries wins a large order" in text    # a missed story
    assert "| e5 | BOLT.NS |" in text and "severity low" in text
    assert "Cycles run: 4" in text and "Mint" in text
    assert "longest gap between cycles: 4.0 h" in text


def test_cycles_that_stop_early_leave_the_window_uncovered(store, tmp_path):
    """The computer was off for the window's last hours: the review says so; the gap
    between cycles is still measured between cycles."""
    log = _cycles(tmp_path / "cycles.jsonl")                    # cycles end 5 h after START
    after = START + timedelta(days=4)
    cycles = av.read_cycles(log, start=START, days=1, now=after)
    assert cycles.tail_gap_hours == 19.0 and cycles.head_gap_hours == 0.0
    assert cycles.longest_gap_hours == 4.0
    text = av.render_alert_review(av.alert_volume_summary(store, start=START, days=1), cycles=cycles)
    assert "No cycle ran in the window's last 19.0 h" in text
    # read while the window is still open: only the time up to now is counted
    early = av.read_cycles(log, start=START, days=1, now=START + timedelta(hours=6))
    assert early.tail_gap_hours == 1.0 and early.longest_gap_hours == 4.0
    # a late first cycle leaves the start uncovered
    late = av.read_cycles(log, start=START - timedelta(hours=2), days=1, now=after)
    assert late.head_gap_hours == 2.0
    assert "No cycle ran in the window's first 2.0 h" in av.render_alert_review(
        av.alert_volume_summary(store, start=START - timedelta(hours=2), days=1), cycles=late)


def test_stories_kept_from_alerting_say_why(store):
    """D90: a story due an alert that the rules keep back names the rule in the review."""
    _event(store, "m1", "ACME.NS", at=START + timedelta(hours=2))         # high, confirmed, never sent
    names = {"ACME.NS": ("zeta works",)}                   # a name the headline does not use
    s = av.alert_volume_summary(store, start=START, days=1, names=names)
    assert [(r["id"], r["why"]) for r in s.not_alerted] == [("m1", "named only in the description")]
    plain = av.alert_volume_summary(store, start=START, days=1)            # no names: no headline check
    assert plain.not_alerted[0]["why"] == "held back by the limits"


def test_alert_review_says_when_not_yet_reviewed(store):
    _week(store)
    text = av.render_alert_review(av.alert_volume_summary(store, start=START, days=3))
    assert "Not reviewed yet" in text


def test_run_cycle_on_given_tickers_without_a_watchlist(store):
    """The live run names its tickers; the store has no positions or watchlist rows."""
    from test_news_ingest import fake_fetch, rss
    from test_news_pipeline import ET, flat_reader
    now = START + timedelta(hours=10)
    stamp = (now - timedelta(hours=1)).strftime("%a, %d %b %Y %H:%M:%S +0530")
    item = ("Acme Corp gets SEBI show-cause notice over disclosure lapses", "",
            "https://et.example/a1", stamp)
    result = na.run_cycle(store=store, now=now, feeds=(ET,), fetch=fake_fetch({ET.url: rss(item)}),
                          names={"ACME.NS": ("acme corp",)}, llm=None, reader=flat_reader,
                          labelled=[], tickers=["ACME.NS"])
    assert result.tickers == ("ACME.NS",)
    assert len(result.written) == 1
    assert na.tracked_tickers(store) == []


def test_cycle_command_logs_each_cycle(tmp_path, monkeypatch):
    seen = {}

    def fake_cycle(*, store, tickers, **kw):
        seen["tickers"] = tickers
        return na.CycleResult(tuple(tickers), ("s1",), ("s1",), (), (), (),
                              (na.FeedFailure("Mint", "https://mint.example", "timeout"),))

    monkeypatch.setattr(na, "run_cycle", fake_cycle)
    db, log = tmp_path / "trial.sqlite", tmp_path / "cycles.jsonl"
    assert na.main(["cycle", "--db", str(db), "--tickers", "INFY.NS,TCS.NS", "--log", str(log)]) == 0
    assert na.main(["cycle", "--db", str(db), "--tickers", "INFY.NS,TCS.NS", "--log", str(log)]) == 0
    assert seen["tickers"] == ["INFY.NS", "TCS.NS"]
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["alerted"] == 1 and rows[0]["failures"] == ["Mint"]
    store = StateStore(db)
    try:
        beat = store.query("SELECT * FROM heartbeats WHERE thread = 'news_agent'")
        assert beat and "Mint" in beat[0]["last_error"]
    finally:
        store.close()


def test_trial_command_uses_its_own_store(monkeypatch, tmp_path):
    seen = {}

    def fake_cycle(*, store, tickers, **kw):
        seen["path"], seen["tickers"] = store.path, tickers
        return na.CycleResult(tuple(tickers), (), (), (), (), (), ())

    monkeypatch.setattr(na, "run_cycle", fake_cycle)
    monkeypatch.setattr(config, "NEWS_TRIAL_DIR", tmp_path / "trial")
    assert na.main(["cycle", "--trial"]) == 0
    assert seen["tickers"] == list(config.NEWS_TRIAL_TICKERS)
    assert seen["path"] == tmp_path / "trial" / "state.sqlite"
    assert (tmp_path / "trial" / "cycles.jsonl").exists()
