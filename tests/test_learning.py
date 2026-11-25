"""Task 5.3: the learning log and the drift check (TRD 12.3, D75)."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

import config
from agents import learning, position_monitor as pm
from core.calendar import IST
from core.state import StateStore
from test_position_monitor import (BASE_DAYS, CALENDAR, DAYS, STOP, TARGET, TIMEOUT, at,
                                   candidate, reader_for)

pytestmark = pytest.mark.phase5

NOW = datetime(2026, 11, 25, 16, 0, tzinfo=IST)
V1, V0 = "xgb/v1", "xgb/v0"


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def test_every_closure_writes_learning_log_row(store):
    frames = {f"T{i}.NS": TARGET for i in range(3)} | {f"S{i}.NS": STOP for i in range(2)}
    frames["O.NS"] = TIMEOUT                                  # still open: no row
    for t in frames:
        pm.take_paper_trade(candidate(t), store=store, model_version=V1, calendar=CALENDAR)
    reader = reader_for(frames)
    for day in DAYS[BASE_DAYS - 1: BASE_DAYS + 6]:
        pm.check_positions(store=store, now=at(day), reader=reader)
    rows = store.query("SELECT * FROM learning_log ORDER BY trade_id")
    assert len(rows) == 5
    closed = {r["trade_id"]: r for r in store.query("SELECT * FROM positions WHERE status = 'closed'")}
    assert {r["trade_id"] for r in rows} == set(closed)
    for r in rows:
        p = closed[r["trade_id"]]
        assert r["outcome"] == p["outcome"] and r["r_multiple"] == pytest.approx(p["r_multiple"])
        assert r["days_held"] == p["days_held"] and r["model_version"] == V1
        logged = store.get_json("learning_log", "candidate_record", trade_id=r["trade_id"])
        assert logged == candidate(p["ticker"])                   # the candidate as scored
    # a later cycle does not log the same closure twice
    pm.check_positions(store=store, now=at(DAYS[BASE_DAYS + 7]), reader=reader)
    assert len(store.query("SELECT * FROM learning_log")) == 5


def log_trades(store, n, *, wins, version=V1, start=0):
    for i in range(start, start + n):
        store.write_learning({"trade_id": f"X{i}@2026-01-01", "candidate_record": {"ticker": f"X{i}"},
                              "outcome": "target" if i - start < wins else "stop",
                              "r_multiple": 3.0 if i - start < wins else -1.0, "days_held": 5,
                              "model_version": version})


def test_no_drift_check_below_30_trades(store):
    log_trades(store, config.DRIFT_MIN_TRADES - 1, wins=0)
    assert learning.check_drift(store=store, now=NOW, champion_version=V1, oos_win_rate=0.4) is None
    assert store.query("SELECT * FROM drift_checks") == []


def test_drift_flagged_when_win_rate_below_interval(store):
    log_trades(store, config.DRIFT_MIN_TRADES, wins=4)
    check = learning.check_drift(store=store, now=NOW, champion_version=V1, oos_win_rate=0.4)
    assert check.n == 30 and check.wins == 4
    assert check.low > 4 and check.drifted


def test_no_drift_when_inside_interval(store):
    log_trades(store, config.DRIFT_MIN_TRADES, wins=11)
    check = learning.check_drift(store=store, now=NOW, champion_version=V1, oos_win_rate=0.4)
    assert check.low <= 11 <= check.high and not check.drifted
    assert not check.retrain_queued
    assert learning.pending_retrain(store) is None


def test_drift_interval_is_the_binomial_for_the_sample_size():
    low, high = learning.win_interval(30, 0.4)
    assert (low, high) == (7, 17)                 # central 95% of Binomial(30, 0.4)
    low100, high100 = learning.win_interval(100, 0.4)
    assert (high100 - low100) / 100 < (high - low) / 30           # narrower with more trades


def test_drift_counts_only_trades_under_current_champion(store):
    log_trades(store, config.DRIFT_MIN_TRADES, wins=0, version=V0)
    log_trades(store, 10, wins=0, version=V1, start=100)
    assert learning.check_drift(store=store, now=NOW, champion_version=V1, oos_win_rate=0.4) is None
    log_trades(store, 20, wins=12, version=V1, start=200)
    check = learning.check_drift(store=store, now=NOW, champion_version=V1, oos_win_rate=0.4)
    assert check.n == 30 and check.wins == 12 and not check.drifted


def test_drift_queues_retrain(store):
    log_trades(store, config.DRIFT_MIN_TRADES, wins=2)
    check = learning.check_drift(store=store, now=NOW, champion_version=V1, oos_win_rate=0.4)
    assert check.drifted and check.retrain_queued
    row = store.query("SELECT * FROM drift_checks")[0]
    assert row["drifted"] == 1 and row["retrain_queued"] == 1 and row["retrain_run_id"] is None
    pending = learning.pending_retrain(store)
    assert pending["model_version"] == V1
    # a second drifted check while one is queued does not queue another
    later = learning.check_drift(store=store, now=NOW + timedelta(hours=1), champion_version=V1,
                                 oos_win_rate=0.4)
    assert later.drifted and not later.retrain_queued
    learning.mark_retrain_done(store, pending, run_id="r1")
    assert learning.pending_retrain(store) is None


def test_champion_oos_win_rate_from_the_analog_pool():
    import pandas as pd
    pool = pd.DataFrame({"p_adj": [0.2, 0.45, 0.5, 0.6, 0.39], "label": [1, 1, 0, 1, 1]})
    assert learning.oos_win_rate(pool, threshold=0.4) == pytest.approx(2 / 3)
