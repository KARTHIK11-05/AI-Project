"""Task 4.7: the news pipeline's event veto and alerts, wired into the scanner (TRD 10, 11.2, D66).

The news cycle runs on fake feeds and writes `news_events`; the scan then runs with the
injected funnel, detector, fundamentals and champion of the Task 3.6 tests.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta

import pytest

from agents import news_agent as na
from core.calendar import IST
from core.state import StateStore
from decision.vetoes import active_alerts, event_veto
from test_news_pipeline import FEEDS, NAMES, flat_reader, pages, story
from test_news_ingest import fake_fetch
from test_scanner import Setup, _event, _kit
from decision.scanner import scan

pytestmark = pytest.mark.phase4

NOW = datetime(2026, 11, 20, 15, 0, tzinfo=IST)
HIT, CLEAN = "ACME.NS", "BOLT.NS"
LICENCE = "regulator cancels licence of main business"   # tier 0 alone: Confirmed, critical
RESIGNS = "CEO resigns with immediate effect"             # one tier 1 outlet: Developing, high
DIVIDEND = "board meeting on dividend"                    # routine (low): stored, never alerted


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    for ticker in (HIT, CLEAN):
        s.write_watchlist({"ticker": ticker, "trigger_level": 50.0, "stop": 45.0,
                           "status": na.WATCHING})
    yield s
    s.close()


def _cycle(store, page_map, now=NOW):
    return na.run_cycle(store=store, now=now, feeds=FEEDS, fetch=fake_fetch(page_map),
                        names=NAMES, llm=None, reader=flat_reader, labelled=[])


def _scan(store, now, version="v1"):
    setup = Setup({HIT: _event(HIT), CLEAN: _event(CLEAN)})
    kit = dataclasses.replace(_kit({HIT: 0.60, CLEAN: 0.55}), version=version)
    return scan(now.date(), reader=setup.reader, store=store, fetch=setup.fetch, now=now, kit=kit,
                funnel=setup.funnel, detect=setup.detect, status_fn=setup.status_fn)


def _row(store, ticker):
    (row,) = [r for r in na._rows(store) if r["ticker"] == ticker]
    return row


def test_scan_rejects_ticker_with_confirmed_critical_event_end_to_end(store):
    result = _cycle(store, pages(nse=[story(HIT, LICENCE, 1)]))
    row = _row(store, HIT)
    assert row["id"] in result.written
    assert row["state"] == "confirmed" and row["impact"]["severity"] == "critical"

    scanned = _scan(store, NOW + timedelta(hours=1))
    names = [c.ticker for c in scanned.immediate + scanned.watchlist]
    assert HIT not in names and CLEAN in names
    assert scanned.stage_counts["events"] == 2 and scanned.stage_counts["stage5"] == 1
    assert scanned.stage_counts["scored"] == 1
    saved = store.query("SELECT ticker FROM candidates")
    assert HIT not in {r["ticker"] for r in saved}


def test_active_alerts_attached_to_candidate(store):
    _cycle(store, pages(et=[story(CLEAN, RESIGNS, 1), story(CLEAN, DIVIDEND, 2),
                            story(HIT, RESIGNS, 3)]))
    rows = {r["summary"].split('"')[1]: r for r in na._rows(store)}
    resigns = rows[f"Bolt Industries {RESIGNS}"]
    dividend = rows[f"Bolt Industries {DIVIDEND}"]
    assert resigns["state"] == "developing" and resigns["alerted_at"]
    assert dividend["alerted_at"] is None                 # stored, never sent
    hit_alert = rows[f"Acme Corp {RESIGNS}"]
    na.acknowledge(store, hit_alert["id"])                # seen on the dashboard

    assert active_alerts(CLEAN, store=store) == [resigns["id"]]
    assert active_alerts(HIT, store=store) == []

    scanned = _scan(store, NOW + timedelta(hours=1))
    cards = {c.ticker: c for c in scanned.immediate + scanned.watchlist}
    assert set(cards) == {HIT, CLEAN}                     # Developing does not veto
    assert cards[CLEAN].active_alerts == [resigns["id"]]
    assert cards[HIT].active_alerts == []
    (saved,) = [r for r in store.query("SELECT ticker, record FROM candidates")
                if r["ticker"] == CLEAN]
    assert resigns["id"] in str(saved["record"])


def test_veto_expires_after_72_hours(store):
    _cycle(store, pages(nse=[story(HIT, LICENCE, 1, hours_ago=0.0)]))
    event_id = _row(store, HIT)["id"]
    assert event_veto(HIT, store=store, now=NOW + timedelta(hours=72)) == [event_id]
    assert event_veto(HIT, store=store, now=NOW + timedelta(hours=72, minutes=1)) == []

    inside = _scan(store, NOW + timedelta(hours=71))
    assert inside.stage_counts["stage5"] == 1
    assert HIT not in {c.ticker for c in inside.immediate + inside.watchlist}

    # the same date: another champion version, so the scan is run, not served from `scans`
    after = _scan(store, NOW + timedelta(hours=73), version="v2")
    assert not inside.cached and not after.cached
    assert after.stage_counts["stage5"] == 0
    assert HIT in {c.ticker for c in after.immediate + after.watchlist}


def test_cached_scan_rechecks_news(store):
    """A same-day rescan is served from `scans`, but news since the scan still counts (D67):
    a stock vetoed since is dropped and counted, and alerts sent since are on the cards."""
    first = _scan(store, NOW)
    assert {c.ticker for c in first.immediate} == {HIT, CLEAN} and not first.cached
    assert first.stage_counts["vetoed_since_scan"] == 0
    _cycle(store, pages(nse=[story(HIT, LICENCE, 1, hours_ago=0.0)],
                        et=[story(CLEAN, RESIGNS, 2, hours_ago=0.0)]), now=NOW + timedelta(hours=1))
    alert = _row(store, CLEAN)["id"]

    again = _scan(store, NOW + timedelta(hours=2))
    assert again.cached and again.scan_id == first.scan_id
    assert [c.ticker for c in again.immediate] == [CLEAN]
    assert again.immediate[0].active_alerts == [alert]
    assert again.stage_counts["vetoed_since_scan"] == 1
    assert again.stage_counts["immediate"] == 1
    assert again.stage_counts["stage5"] == first.stage_counts["stage5"]
    # the saved scan is the record of what the scan found; it is not rewritten
    saved = {r["ticker"] for r in store.query("SELECT ticker FROM candidates")}
    assert saved == {HIT, CLEAN}

    na.acknowledge(store, alert)
    assert _scan(store, NOW + timedelta(hours=3)).immediate[0].active_alerts == []
