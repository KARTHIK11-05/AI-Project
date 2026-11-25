"""Task 5.2: the watchlist monitor (TRD 12.2, D74).

A watchlist name passed the gate but closed more than WATCHLIST_TRIGGER_PCT above its
trigger level (D53). It is promoted when price comes back within that distance, or when a
newer scan ranks it Immediate, and dropped when price closes at or below its stored stop.
"""
from __future__ import annotations

from datetime import datetime, time

import pandas as pd
import pytest

import config
from agents import watchlist_monitor as wm
from core.calendar import IST, NSECalendar
from core.state import StateStore, SystemStatus

pytestmark = pytest.mark.phase5

DAYS = pd.bdate_range("2026-11-02", periods=20, name="date")
CALENDAR = NSECalendar(DAYS)
NOW = datetime.combine(DAYS[10].date(), time(11, 0), IST)
TRIGGER, STOP = 100.0, 95.0


def frame(last_close: float) -> pd.DataFrame:
    closes = [110.0] * 10 + [last_close]
    return pd.DataFrame({"open": closes, "high": [c + 1 for c in closes], "low": [c - 1 for c in closes],
                         "close": closes, "volume": 1000}, index=DAYS[:11])


def reader_for(frames):
    def reader(ticker, start, end, asof):
        if pd.Timestamp(end) > pd.Timestamp(asof):
            raise AssertionError("read past the as-of date")
        return frames[ticker].loc[: pd.Timestamp(end)]
    return reader


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def watch(store, ticker, added=DAYS[5]):
    store.write_watchlist({"ticker": ticker, "trigger_level": TRIGGER, "stop": STOP,
                           "status": wm.WATCHING,
                           "added_at": datetime.combine(added.date(), time(16, 0), IST).isoformat()})


def rows(store):
    return {r["ticker"]: r for r in store.query("SELECT * FROM watchlist")}


def test_promotes_when_price_reaches_trigger(store):
    near = TRIGGER * (1 + config.WATCHLIST_TRIGGER_PCT / 100)
    watch(store, "NEAR.NS")
    watch(store, "FAR.NS")
    result = wm.check_watchlist(store=store, now=NOW,
                                reader=reader_for({"NEAR.NS": frame(near), "FAR.NS": frame(near + 1)}))
    r = rows(store)
    assert r["NEAR.NS"]["status"] == wm.PROMOTED and "trigger" in r["NEAR.NS"]["reason"]
    assert r["NEAR.NS"]["changed_at"] == NOW.isoformat()
    assert r["FAR.NS"]["status"] == wm.WATCHING
    assert result.promoted == ("NEAR.NS",)


def test_promotes_when_score_rises_above_threshold(store):
    watch(store, "ACME.NS")
    scan_id = f"{DAYS[9].date()}:xgb/v1"
    store.write_scan({"scan_id": scan_id, "asof": DAYS[9].date().isoformat(), "model_version": "xgb/v1",
                      "stage_counts": {}, "wait": 0})
    store.write_candidates(scan_id, [("ACME.NS", "immediate", {"ticker": "ACME.NS", "p_adj": 0.5})])
    wm.check_watchlist(store=store, now=NOW, reader=reader_for({"ACME.NS": frame(108.0)}))
    r = rows(store)["ACME.NS"]
    assert r["status"] == wm.PROMOTED and scan_id in r["reason"]


def test_older_scan_does_not_promote(store):
    watch(store, "ACME.NS", added=DAYS[8])
    scan_id = f"{DAYS[7].date()}:xgb/v1"                       # before the name was added
    store.write_scan({"scan_id": scan_id, "asof": DAYS[7].date().isoformat(), "model_version": "xgb/v1",
                      "stage_counts": {}, "wait": 0})
    store.write_candidates(scan_id, [("ACME.NS", "immediate", {"ticker": "ACME.NS"})])
    wm.check_watchlist(store=store, now=NOW, reader=reader_for({"ACME.NS": frame(108.0)}))
    assert rows(store)["ACME.NS"]["status"] == wm.WATCHING


def test_drops_when_price_hits_stored_stop(store):
    watch(store, "SINK.NS")
    result = wm.check_watchlist(store=store, now=NOW, reader=reader_for({"SINK.NS": frame(STOP)}))
    r = rows(store)["SINK.NS"]
    assert r["status"] == wm.DROPPED and "stop" in r["reason"]
    assert result.dropped == ("SINK.NS",)
    # a dropped or promoted name is not looked at again
    again = wm.check_watchlist(store=store, now=NOW, reader=reader_for({}))
    assert again.checked == () and again.errors == ()


def test_promotion_never_opens_a_position(store):
    watch(store, "NEAR.NS")
    wm.check_watchlist(store=store, now=NOW, reader=reader_for({"NEAR.NS": frame(TRIGGER)}))
    assert rows(store)["NEAR.NS"]["status"] == wm.PROMOTED
    assert store.query("SELECT * FROM positions") == []


def test_watchlist_pauses_on_status(store):
    watch(store, "NEAR.NS")
    reader = reader_for({"NEAR.NS": frame(TRIGGER)})
    for status in (SystemStatus.DOWNLOADING, SystemStatus.MAINTENANCE):
        store.set_system_status(status)
        assert wm.run_once(store=store, now=NOW, reader=reader, calendar=CALENDAR) is None
        assert rows(store)["NEAR.NS"]["status"] == wm.WATCHING
    store.set_system_status(SystemStatus.RUNNING)
    evening = datetime.combine(DAYS[10].date(), time(18, 0), IST)
    assert wm.run_once(store=store, now=evening, reader=reader, calendar=CALENDAR) is None   # hours only
    assert wm.run_once(store=store, now=NOW, reader=reader, calendar=CALENDAR).promoted == ("NEAR.NS",)
    beat = store.query("SELECT * FROM heartbeats WHERE thread = ?", (wm.HEARTBEAT,))
    assert beat and beat[0]["last_beat"] == NOW.isoformat()
