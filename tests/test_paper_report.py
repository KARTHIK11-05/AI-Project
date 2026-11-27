"""Task 5.14: paper trades against the backtest (PRD 8, D80)."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

import config
from agents import learning
from core.state import StateStore
from research import paper_report as pr

pytestmark = pytest.mark.phase5

CHAMPION, P0, P0_EVENTS = "xgb/v2", 0.40, 7620
START = date(2027, 2, 1)


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def trade(store, i, outcome, *, entry=None, days=5, version=CHAMPION, scan="2027-02-01:xgb/v2",
          status="closed"):
    entry = entry or START + timedelta(days=3 * i)
    closed = status == "closed"
    r = {"target": 2.9, "stop": -1.05, "timeout": 0.4}.get(outcome)
    store.write_position({
        "trade_id": f"T{i:03d}.NS@{entry}", "ticker": f"T{i:03d}.NS", "signal_date": str(entry),
        "entry_date": str(entry), "entry": 100.0, "stop": 96.0, "target": 112.0, "status": status,
        "outcome": outcome if closed else "open", "r_multiple": r if closed else None,
        "exit_date": str(entry + timedelta(days=days)) if closed else None,
        "days_held": days if closed else None, "model_version": version, "scan_id": scan})


def summary(store):
    return pr.summarise(store, champion=CHAMPION, p0=P0, p0_events=P0_EVENTS)


def fill(store, wins, n, *, span_days=120):
    """n closed trades, `wins` of them on target, entries spread over span_days."""
    for i in range(n):
        entry = START + timedelta(days=round(i * (span_days - 10) / max(n - 1, 1)))
        trade(store, i, "target" if i < wins else ("stop" if i % 2 else "timeout"), entry=entry)


def test_paper_report_needs_30_closed_trades_and_3_months(store):
    assert (config.PAPER_MIN_TRADES, config.PAPER_MIN_MONTHS) == (30, 3)          # PRD 8
    fill(store, 12, config.PAPER_MIN_TRADES - 1)
    s = summary(store)
    assert s.verdict == "too small" and not s.enough
    text = pr.render_paper_report(s, event_table_hash="e" * 64, universe_date="2026-11-12")
    assert "too small to judge" in text and "29 closed" in text
    trade(store, 99, "target", entry=START + timedelta(days=100))                    # the 30th
    assert summary(store).enough


def test_three_months_run_from_first_entry_to_last_exit(tmp_path):
    for span, enough in ((80, False), (100, True)):
        s = StateStore(tmp_path / f"{span}.sqlite")
        fill(s, 12, 30, span_days=span)
        assert summary(s).enough is enough, span
        s.close()


def test_paper_win_rate_checked_against_backtest_interval_for_sample_size(tmp_path):
    n = 40
    low, high = pr.win_interval(n, P0)
    assert low < P0 * n < high
    for wins, verdict in ((low, "inside"), (high, "inside"), (low - 1, "below"), (high + 1, "above")):
        s = StateStore(tmp_path / f"{wins}.sqlite")
        fill(s, wins, n)
        got = summary(s)
        assert (got.n, got.wins, got.low, got.high, got.verdict) == (n, wins, low, high, verdict)
        s.close()


def test_the_interval_and_win_rate_are_the_drift_checks(tmp_path):
    """The layer rule keeps research from importing agents: the report has its own copies,
    and they must agree with the learning loop's (D75)."""
    for n, p in ((30, 0.4), (57, 0.31), (200, 0.45)):
        assert pr.win_interval(n, p) == learning.win_interval(n, p, level=config.PAPER_INTERVAL_LEVEL)
    pool = pd.DataFrame({"p_adj": [0.3, 0.4, 0.5, 0.6, 0.39], "label": [1, 0, 1, 1, 1]})
    assert pr.pool_win_rate(pool, threshold=0.4) == (learning.oos_win_rate(pool, threshold=0.4), 3)


def test_paper_report_excludes_trades_not_from_v2_scans(store):
    fill(store, 2, 4)
    trade(store, 50, "target", scan=None)                    # not taken from a scan
    trade(store, 51, "target", version="xgb/v1")             # another champion's trade
    trade(store, 52, "target", version="xgb/v1")
    trade(store, 53, None, status="open")                    # still open
    s = summary(store)
    assert s.n == 4 and s.wins == 2
    assert (s.excluded_no_scan, s.excluded_other_version, s.open_trades) == (1, {"xgb/v1": 2}, 1)
    text = pr.render_paper_report(s, event_table_hash="e" * 64, universe_date="2026-11-12")
    assert "T050.NS" not in text and "T051.NS" not in text
    assert "not from a scan: 1" in text and "xgb/v1: 2" in text


def test_paper_report_deterministic(store, tmp_path):
    fill(store, 13, 31)
    trade(store, 60, "stop", entry=START)                       # closes the same day as T000
    kw = dict(event_table_hash="e" * 64, universe_date="2026-11-12")
    one = pr.render_paper_report(summary(store), **kw)
    assert one == pr.render_paper_report(summary(store), **kw)
    other = StateStore(tmp_path / "reversed.sqlite")             # same trades, written in reverse
    rows = store.query("SELECT * FROM positions")
    for row in reversed(rows):
        other.write_position(row)
    assert pr.render_paper_report(summary(other), **kw) == one
    other.close()
    for stamp in ("created", "generated", "Generated"):
        assert stamp not in one
    assert config.config_hash() in one and "e" * 64 in one and "2026-11-12" in one


def test_report_never_reads_as_a_track_record(store):
    """D80: paper trades are simulated; the backtest figure is out of sample, not live."""
    fill(store, 13, 31)
    text = pr.render_paper_report(summary(store), event_table_hash="e" * 64, universe_date="2026-11-12")
    assert "not a live track record" in text and "out-of-sample backtest" in text
    assert f"{P0:.1%}" in text and f"{P0_EVENTS}" in text


def test_write_paper_report_reads_the_champion(tmp_path, store, monkeypatch):
    monkeypatch.setattr(pr, "backtest_win_rate", lambda registry_root=None: (CHAMPION, P0, P0_EVENTS))
    monkeypatch.setattr(pr, "_event_table_hash", lambda registry_root=None: "e" * 64)
    path = pr.write_paper_report(store=store, path=tmp_path / "paper.md", universe_date="2026-11-12")
    assert "too small to judge" in path.read_text(encoding="utf-8")
