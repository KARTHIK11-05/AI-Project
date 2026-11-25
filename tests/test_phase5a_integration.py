"""Checkpoint 5A: five paper trades from take to close, through the monitor and the log."""
from __future__ import annotations

import numpy as np
import pytest

from agents import position_monitor as pm
from core.state import StateStore
from core.trade_rule import simulate_trade
from test_position_monitor import (BASE_DAYS, CALENDAR, DAYS, SIGNAL, STOP, TARGET, TIMEOUT, at,
                                   candidate, reader_for)

pytestmark = [pytest.mark.phase5, pytest.mark.integration]


def test_five_paper_trades_close_and_match_the_trade_rule(tmp_path):
    store = StateStore(tmp_path / "state.sqlite")
    frames = {"A.NS": TARGET, "B.NS": TARGET, "C.NS": STOP, "D.NS": STOP, "E.NS": TIMEOUT}
    for t in frames:
        pm.take_paper_trade(candidate(t), store=store, model_version="xgb/v1", calendar=CALENDAR)
    reader = reader_for(frames)
    for day in DAYS[BASE_DAYS - 1:]:
        pm.run_once(store=store, now=at(day, 15, 0), reader=reader, calendar=CALENDAR)
        if not store.query("SELECT 1 FROM positions WHERE status = 'open'"):
            break
    positions = store.query("SELECT * FROM positions ORDER BY ticker")
    assert [p["status"] for p in positions] == ["closed"] * 5
    log = {r["trade_id"]: r for r in store.query("SELECT * FROM learning_log")}
    assert len(log) == 5
    want = {t: simulate_trade(f, SIGNAL) for t, f in frames.items()}
    for p in positions:
        w, r = want[p["ticker"]], log[p["trade_id"]]
        assert (p["outcome"], r["outcome"]) == (w.outcome, w.outcome)
        assert r["r_multiple"] == pytest.approx(w.r_multiple) and r["days_held"] == w.days_held
    # the statistics the learning page shows equal the trade rule's
    rs = [r["r_multiple"] for r in log.values()]
    assert np.mean(rs) == pytest.approx(np.mean([w.r_multiple for w in want.values()]))
    assert sum(r["outcome"] == "target" for r in log.values()) == 2
    beat = store.query("SELECT * FROM heartbeats WHERE thread = ?", (pm.HEARTBEAT,))[0]
    assert beat["last_error"] is None
    store.close()
