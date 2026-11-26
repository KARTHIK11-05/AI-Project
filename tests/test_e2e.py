"""Task 5.13: the end-to-end smoke test (TRD 12.1-12.3).

One run of the whole system with only the network stood in for: the controller's `main`
takes a real lock and boots (the real self-test, with the news feeds and Ollama faked), the
four real threads run, a real scan on a past date finds a candidate with the committed
champion, a paper trade is taken the way the dashboard takes one, and the days after the
signal are replayed through the running position monitor until the trade closes. The
closure must match the trade rule's own verdict and appear in the learning log; then the
system shuts down from `system_status` and the lock is released.

Prices come from the frozen research snapshot (D81), so the candidate and its outcome do
not move when the live lake is refreshed. The event, ORICONENT.NS on 2025-03-24, is in the
holdout period, where the champion scores it out of sample; it reached its target.
"""
from __future__ import annotations

import threading
import time
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

import config
from agents import maintenance, news_agent, position_monitor, watchlist_monitor
from agents.news_agent import Feed
from core.calendar import IST
from core.state import StateStore, SystemStatus
from core.trade_rule import simulate_trade
from data.db import get_ohlcv
from decision.scanner import scan
from ops import system_controller as sc
from ops.selftest import run_selftest

pytestmark = [pytest.mark.phase5, pytest.mark.slow, pytest.mark.integration]

TICKER, SIGNAL = "ORICONENT.NS", date(2025, 3, 24)
WAIT = 120                                  # seconds any one wait may take
INFO = {"industry": "Specialty Chemicals", "debtToEquity": 40.0, "trailingPE": 20.0}
RSS = (b"<?xml version='1.0'?><rss version='2.0'><channel><title>t</title>"
       b"<item><title>Markets end flat</title><link>https://example.com/a</link>"
       b"<pubDate>Mon, 24 Mar 2025 10:00:00 GMT</pubDate></item></channel></rss>")
FEEDS = (Feed("Outlet A", 1, "https://a.example/rss"),)


class _Tags:
    def raise_for_status(self):
        pass

    def json(self):
        return {"models": [{"name": config.NEWS_LLM_MODEL}]}


def _after_close(day) -> datetime:
    return datetime.combine(pd.Timestamp(day).date(), datetime.min.time(), IST).replace(hour=16)


def _until(condition, what):
    deadline = time.monotonic() + WAIT
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


def _beat(store, thread):
    rows = store.query("SELECT * FROM heartbeats WHERE thread = ?", (thread,))
    return rows[0] if rows else None


@pytest.mark.usefixtures("research_lake")
def test_e2e_boot_scan_trade_close_learn(tmp_path):
    store = StateStore(tmp_path / "state.sqlite")
    lock_path = tmp_path / "trading.lock"
    clock = {"now": _after_close(SIGNAL)}          # the simulated day the threads see
    jobs_run = []

    # the four real threads, on the simulated clock; network and maintenance jobs stood in for
    jobs = {job: (lambda job=job: jobs_run.append(job)) for job in maintenance.JOBS}
    workers = []
    for w in sc.default_workers(store, jobs=jobs):
        task = w.task
        if w.name == news_agent.HEARTBEAT:
            def task(now):
                sc.news_cycle(store, now=now, feeds=FEEDS, fetch=lambda feed: RSS,
                              llm=lambda prompt: '{"category": "other", "severity": "low"}')
        workers.append(sc.Worker(w.name, 0.01, lambda now, task=task: task(clock["now"])))
    assert [w.name for w in workers] == [position_monitor.HEARTBEAT, watchlist_monitor.HEARTBEAT,
                                         news_agent.HEARTBEAT, maintenance.HEARTBEAT]

    def selftest(s):
        return run_selftest(store=s, feeds=FEEDS, fetch=lambda feed: RSS,
                            get=lambda url, timeout: _Tags())

    def boot(lock):
        return sc.boot(lock, store=store, dashboard=None, selftest=selftest, workers=workers,
                       signals=False, poll=0.01)

    result = {}
    controller = threading.Thread(target=lambda: result.setdefault(
        "code", sc.main(["--lock", str(lock_path)], boot=boot)), daemon=True)
    controller.start()
    try:
        # boot: self-test passed, RUNNING, the lock held against a second copy
        _until(lambda: (store.get_system_status() or {}).get("status") == "RUNNING", "RUNNING")
        selftest_beat = _beat(store, "selftest")
        assert selftest_beat and selftest_beat["last_error"] is None
        with pytest.raises(sc.LockHeldError):
            sc.InstanceLock(lock_path).acquire()

        # scan the signal date and take the paper trade, as the dashboard does
        scanned = scan(SIGNAL, tickers=[TICKER], store=store, fetch=lambda t: dict(INFO),
                       now=_after_close(SIGNAL))
        assert [c.ticker for c in scanned.immediate] == [TICKER], scanned.stage_counts
        record = scanned.immediate[0].to_record()
        trade_id = position_monitor.take_paper_trade(
            record, store=store, model_version=f"{scanned.model_name}/{scanned.model_version}",
            scan_id=scanned.scan_id)

        # replay the days after the signal through the running position monitor
        days = get_ohlcv(config.BENCHMARK_TICKER, None, SIGNAL + timedelta(days=150),
                         SIGNAL + timedelta(days=150)).index
        days = [d for d in days if d.date() > SIGNAL][: config.LABEL_WINDOW_DAYS + 5]
        position = None
        for day in days:
            clock["now"] = _after_close(day)
            stamp = clock["now"].isoformat()
            _until(lambda: (_beat(store, position_monitor.HEARTBEAT) or {}).get("last_beat") == stamp,
                   f"the position monitor's cycle on {day.date()}")
            position = store.query("SELECT * FROM positions WHERE trade_id = ?", (trade_id,))[0]
            if position["status"] == "closed":
                break
        assert position is not None and position["status"] == "closed"

        # the closure is the trade rule's own verdict (rule 6), and it is in the learning log
        ohlcv = get_ohlcv(TICKER, None, pd.Timestamp(position["exit_date"]).date(),
                          pd.Timestamp(position["exit_date"]).date())
        rule = simulate_trade(ohlcv, pd.Timestamp(SIGNAL))
        assert position["outcome"] == rule.outcome == "target"
        assert position["r_multiple"] == pytest.approx(rule.r_multiple)
        assert pd.Timestamp(position["exit_date"]) == pd.Timestamp(rule.exit_date)
        learned = store.query("SELECT * FROM learning_log WHERE trade_id = ?", (trade_id,))
        assert len(learned) == 1 and learned[0]["outcome"] == "target"
        assert learned[0]["model_version"] == f"{scanned.model_name}/{scanned.model_version}"

        # every thread is alive and well
        for name in (w.name for w in workers):
            beat = _beat(store, name)
            assert beat and beat["last_error"] is None, beat
        assert "retrain" not in jobs_run                   # D85: held until after the paper
    finally:
        store.set_system_status(SystemStatus.SHUTDOWN, detail="e2e")       # the dashboard's way
        controller.join(WAIT)

    # a clean shutdown: exit code 0, SHUTDOWN, the lock free again
    assert not controller.is_alive() and result["code"] == sc.EXIT_OK
    names = {w.name for w in workers}
    assert not [t.name for t in threading.enumerate() if t.name in names and t.is_alive()]
    assert store.get_system_status()["status"] == "SHUTDOWN"
    assert not sc.holder_path(lock_path).exists()
    sc.InstanceLock(lock_path).acquire().release()
    store.close()
