"""Task 5.1: paper trades and the position monitor (TRD 12.2, D73).

Prices are made-up frames replayed day by day through a reader that refuses to read past
its as-of date; the trade rule itself is the oracle for every outcome.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

import config
from agents import position_monitor as pm
from core.calendar import IST, NSECalendar
from core.state import StateStore, SystemStatus
from core.trade_rule import simulate_trade

pytestmark = pytest.mark.phase5

BASE_DAYS = 40                     # flat history before the signal, so the ATR is defined
DAYS = pd.bdate_range("2026-01-01", periods=BASE_DAYS + 90, name="date")
SIGNAL = DAYS[BASE_DAYS - 1]
CALENDAR = NSECalendar(DAYS)


def _frame(after: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Flat at 100 (high 101, low 99) up to the signal, then the given (o, h, l, c) bars,
    then flat at the last close."""
    bars = [(100.0, 101.0, 99.0, 100.0)] * BASE_DAYS + list(after)
    last = bars[-1][3]
    bars += [(last, last + 1, last - 1, last)] * (len(DAYS) - len(bars))
    o, h, lo, c = map(np.array, zip(*bars))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1000}, index=DAYS)


TARGET = _frame([(100.0, 101.0, 99.0, 100.0), (100.0, 115.0, 99.0, 112.0)])
STOP = _frame([(100.0, 101.0, 99.0, 100.0), (100.0, 100.5, 90.0, 91.0), (90.0, 91.0, 89.0, 90.0)])
TIMEOUT = _frame([])


def reader_for(frames: dict[str, pd.DataFrame]):
    def reader(ticker, start, end, asof):
        if pd.Timestamp(end) > pd.Timestamp(asof):
            raise AssertionError("read past the as-of date")
        f = frames[ticker]
        return f.loc[: pd.Timestamp(end)] if start is None else f.loc[pd.Timestamp(start): pd.Timestamp(end)]
    return reader


def at(day, hh=16, mm=0) -> datetime:
    return datetime.combine(pd.Timestamp(day).date(), time(hh, mm), IST)


def candidate(ticker: str, signal=SIGNAL) -> dict:
    return {"ticker": ticker, "signal_date": pd.Timestamp(signal).date().isoformat(), "entry": 100.0,
            "stop": 96.0, "target": 112.0, "risk_pct": 4.0, "rr": 3.0, "p_cal": 0.4,
            "p_adj": 0.4, "quadrant": "less time, high ROI"}


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def _positions(store):
    return {r["trade_id"]: r for r in store.query("SELECT * FROM positions")}


def test_take_paper_trade_writes_position_with_model_version(store):
    tid = pm.take_paper_trade(candidate("ACME.NS"), store=store, model_version="xgb/v1",
                              scan_id="scan-1", calendar=CALENDAR)
    row = _positions(store)[tid]
    assert row["ticker"] == "ACME.NS" and row["status"] == "open"
    assert row["model_version"] == "xgb/v1" and row["scan_id"] == "scan-1"
    assert row["signal_date"] == SIGNAL.date().isoformat()
    assert row["entry_date"] == DAYS[BASE_DAYS].date().isoformat()     # the next trading day
    assert store.get_json("positions", "candidate_record", trade_id=tid)["p_adj"] == 0.4
    with pytest.raises(ValueError, match="already"):
        pm.take_paper_trade(candidate("ACME.NS"), store=store, model_version="xgb/v1",
                            calendar=CALENDAR)


def _take_all(store, frames):
    return {t: pm.take_paper_trade(candidate(t), store=store, model_version="xgb/v1",
                                   calendar=CALENDAR) for t in frames}


def test_monitor_closes_on_target_stop_and_timeout(store):
    frames = {"T.NS": TARGET, "S.NS": STOP, "O.NS": TIMEOUT}
    ids = _take_all(store, frames)
    reader = reader_for(frames)
    seen = {}
    for day in DAYS[BASE_DAYS - 1:]:
        result = pm.check_positions(store=store, now=at(day), reader=reader)
        for tid in result.closed:
            seen.setdefault(tid, day)
    rows = _positions(store)
    assert {t: rows[ids[t]]["outcome"] for t in frames} == {"T.NS": "target", "S.NS": "stop",
                                                            "O.NS": "timeout"}
    assert all(rows[i]["status"] == "closed" for i in ids.values())
    # each closes on the day its exit bar is first seen, not later
    assert seen[ids["T.NS"]] == DAYS[BASE_DAYS + 1]
    assert seen[ids["S.NS"]] == DAYS[BASE_DAYS + 2]


def test_monitor_outcome_equals_simulate_trade(store):
    rng = np.random.default_rng(config.SEED)
    frames = {}
    for i in range(12):
        steps = rng.normal(0, 1.5, len(DAYS) - BASE_DAYS)
        closes = 100 * np.exp(np.cumsum(steps) / 100)
        bars = [(c * (1 + rng.normal(0, 0.003)), c * 1.012, c * 0.988, c) for c in closes]
        frames[f"R{i}.NS"] = _frame(bars)
    ids = _take_all(store, frames)
    reader = reader_for(frames)
    for day in DAYS[BASE_DAYS - 1:]:
        pm.check_positions(store=store, now=at(day), reader=reader)
    rows = _positions(store)
    for t, frame in frames.items():
        want = simulate_trade(frame, SIGNAL)
        row = rows[ids[t]]
        assert row["outcome"] == want.outcome, t
        if want.outcome != "open":
            assert row["exit_date"] == want.exit_date.date().isoformat()
            assert row["exit_price"] == pytest.approx(want.exit_price)
            assert row["r_multiple"] == pytest.approx(want.r_multiple)
            assert row["days_held"] == want.days_held
        assert row["entry"] == pytest.approx(want.entry)
        assert row["stop"] == pytest.approx(want.stop)
        assert row["target"] == pytest.approx(want.target)


def test_open_position_takes_the_trade_rule_levels_once_entered(store):
    tid = pm.take_paper_trade(candidate("T.NS"), store=store, model_version="xgb/v1",
                              calendar=CALENDAR)
    reader = reader_for({"T.NS": TARGET})
    pm.check_positions(store=store, now=at(SIGNAL), reader=reader)
    assert _positions(store)[tid]["entry"] == 100.0               # planned, not yet entered
    pm.check_positions(store=store, now=at(DAYS[BASE_DAYS]), reader=reader)
    row, want = _positions(store)[tid], simulate_trade(TARGET, SIGNAL)
    assert row["status"] == "open" and row["outcome"] == "open"
    assert row["stop"] == pytest.approx(want.stop) and row["target"] == pytest.approx(want.target)


@pytest.mark.gate
def test_monitor_handles_200_open_positions(store):
    frames = {f"P{i:03d}.NS": (TARGET if i % 3 == 0 else STOP if i % 3 == 1 else TIMEOUT)
              for i in range(200)}
    _take_all(store, frames)
    result = pm.check_positions(store=store, now=at(DAYS[BASE_DAYS + 5]), reader=reader_for(frames))
    assert len(result.checked) == 200 and not result.errors
    rows = _positions(store).values()
    assert sum(r["status"] == "closed" for r in rows) == 134       # targets and stops
    assert sum(r["status"] == "open" for r in rows) == 66          # timeouts still running


def test_monitor_runs_only_in_market_hours_and_once_after_close():
    day = DAYS[BASE_DAYS + 3]
    saturday = next(d for d in pd.date_range(day, periods=7) if d.weekday() == 5)
    assert not pm.due(at(day, 8, 0), last_run=None, calendar=CALENDAR)          # before the open
    assert pm.due(at(day, 9, 15), last_run=None, calendar=CALENDAR)
    assert pm.due(at(day, 15, 30), last_run=at(day, 15, 25), calendar=CALENDAR)
    assert pm.due(at(day, 18, 0), last_run=at(day, 15, 30), calendar=CALENDAR)  # once after the close
    assert not pm.due(at(day, 19, 0), last_run=at(day, 18, 0), calendar=CALENDAR)
    assert not pm.due(at(saturday, 11, 0), last_run=None, calendar=CALENDAR)


def test_monitor_pauses_during_downloading_and_maintenance(store):
    tid = pm.take_paper_trade(candidate("T.NS"), store=store, model_version="xgb/v1",
                              calendar=CALENDAR)
    reader = reader_for({"T.NS": TARGET})
    now = at(DAYS[BASE_DAYS + 5], 11, 0)
    for status in (SystemStatus.DOWNLOADING, SystemStatus.MAINTENANCE):
        store.set_system_status(status)
        assert pm.run_once(store=store, now=now, reader=reader, calendar=CALENDAR) is None
        assert _positions(store)[tid]["status"] == "open"
    store.set_system_status(SystemStatus.RUNNING)
    result = pm.run_once(store=store, now=now, reader=reader, calendar=CALENDAR)
    assert result is not None and result.closed == (tid,)


def test_monitor_writes_heartbeat(store):
    pm.take_paper_trade(candidate("T.NS"), store=store, model_version="xgb/v1", calendar=CALENDAR)
    now = at(DAYS[BASE_DAYS + 5], 11, 0)
    pm.run_once(store=store, now=now, reader=reader_for({}), calendar=CALENDAR)   # T.NS unreadable
    beat = store.query("SELECT * FROM heartbeats WHERE thread = ?", (pm.HEARTBEAT,))[0]
    assert beat["last_beat"] == now.isoformat()
    assert "T.NS" in beat["last_error"]
    pm.run_once(store=store, now=now + timedelta(minutes=5), reader=reader_for({"T.NS": TARGET}),
                calendar=CALENDAR)
    beat = store.query("SELECT * FROM heartbeats WHERE thread = ?", (pm.HEARTBEAT,))[0]
    assert beat["last_error"] is None


def test_monitor_has_no_exit_logic_of_its_own():
    """Acceptance: exits come from replay_trade; the module never compares prices to levels."""
    import inspect
    source = inspect.getsource(pm)
    assert "replay_trade" in source
    for banned in ('["high"]', '["close"]', "highs", ">= target", "<= stop"):
        assert banned not in source, banned
