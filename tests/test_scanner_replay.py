"""Task 3.8: historical replay of the scanner and the scan timing report (TRD 10, D55)."""
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

import config
from core.calendar import IST
from core.state import StateStore
from decision.scanner import SCAN_STAGES, ScanResult, render_scan_timing, scan

pytestmark = pytest.mark.phase3

INFO = {"industry": "Specialty Chemicals", "debtToEquity": 40.0, "trailingPE": 20.0}


def _replay_plan(n_dates=50, n_extra=20):
    """50 past dates with the most events in the event table, each scanned over that day's
    event tickers plus 20 others; seeded."""
    from features.events import load_event_table
    events, _ = load_event_table()
    busiest = events.groupby("signal_date").size().sort_values(ascending=False, kind="stable")
    rng = np.random.default_rng(config.SEED)
    days = sorted(busiest.index[:200][rng.permutation(200)[:n_dates]])
    pool = sorted(events["ticker"].unique())
    plan = []
    for day in days:
        own = sorted(events.loc[events.signal_date == day, "ticker"])
        extra = [pool[i] for i in rng.permutation(len(pool))[:n_extra]]
        plan.append((day.date(), sorted(set(own) | set(extra))))
    return plan


@pytest.mark.slow
@pytest.mark.integration
def test_historical_scans_never_exceed_five(tmp_path):
    store = StateStore(tmp_path / "state.sqlite")
    seen_events = 0
    try:
        for day, tickers in _replay_plan():
            result = scan(day, tickers=tickers, store=store, fetch=lambda t: dict(INFO),
                          now=datetime(2026, 11, 17, 12, 0, tzinfo=IST))
            assert len(result.immediate) <= config.MAX_CANDIDATES
            assert result.wait == (len(result.immediate) == 0)
            assert result.stage_counts["events"] >= 1          # the busiest days do have events
            seen_events += result.stage_counts["events"]
    finally:
        store.close()
    assert seen_events >= 50


@pytest.mark.integration
def test_scan_at_past_date_reads_nothing_after_it(tmp_path):
    """Every read the scan makes is capped at the scan date; inside simulated_asof any later
    read would raise."""
    from data.db import get_ohlcv, simulated_asof
    day = date(2019, 6, 10)
    reads = []

    def reader(ticker, start, end, asof):
        reads.append((ticker, pd.Timestamp(end), pd.Timestamp(asof)))
        return get_ohlcv(ticker, start, end, asof)

    store = StateStore(tmp_path / "state.sqlite")
    try:
        with simulated_asof(day):
            result = scan(day, tickers=["GSFC.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"],
                          reader=reader, store=store, now=datetime(2026, 11, 17, 12, 0, tzinfo=IST))
    finally:
        store.close()
    assert reads and all(end <= pd.Timestamp(day) and asof <= pd.Timestamp(day)
                         for _, end, asof in reads)
    assert result.asof == "2019-06-10"


def test_timing_report_lists_every_stage():
    result = ScanResult(scan_id="2026-11-13:xgb/v1", asof="2026-11-13", immediate=[], watchlist=[],
                        wait=True, stage_counts={"input": 4339, "passed": 120, "events": 7},
                        model_name="xgb", model_version="v1",
                        seconds={"funnel": 80.0, "trigger": 15.0, "stage5": 3.0, "score": 1.5, "save": 0.5})
    text = render_scan_timing(result, n_tickers=4339, total_seconds=100.0,
                              universe_date="2026-11-13", fundamentals_live=True)
    assert "**Total: 100.0 s (1.7 min).**" in text
    for stage in SCAN_STAGES:
        assert f"| {stage} |" in text
    assert "| funnel | stages 1-4 on every ticker | 80.0 | 80% |" in text
    assert "| input | 4,339 |" in text and "Wait." in text
    assert "Universe as of 2026-11-13" in text and config.config_hash() in text
