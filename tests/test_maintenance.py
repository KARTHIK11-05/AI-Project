"""Task 5.5: garbage collection and the maintenance schedule (TRD 12.2, 12.4, D77)."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

import config
from agents import garbage_collector as gc, maintenance as mt
from core.calendar import IST
from core.state import StateStore, SystemStatus

pytestmark = pytest.mark.phase5

NOW = datetime(2026, 11, 25, 20, 0, tzinfo=IST)


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def news(store, eid, *, ticker="ACME.NS", days_ago=1.0, state="unconfirmed", alerted=False,
         headline=None):
    at = NOW - timedelta(days=days_ago)
    store.write_news_event({
        "id": eid, "timestamp": at.isoformat(), "ticker": ticker, "category": "other", "state": state,
        "confidence": None, "sources": [{"name": "Mint", "tier": 2}],
        "summary": f"{state.capitalize()} other story on {ticker}, rated low. Mint: \"{headline or eid}\"",
        "impact": None, "acknowledged": 0, "alerted_at": at.isoformat() if alerted else None})


def ids(store, table="news_events", key="id"):
    return sorted(r[key] for r in store.query(f"SELECT {key} FROM {table}"))


def test_gc_drops_duplicate_and_expired_news(store):
    old = config.GC_NEWS_EXPIRE_DAYS + 1
    news(store, "old-unconfirmed", days_ago=old)                         # expired: dropped
    news(store, "old-developing", days_ago=old, state="developing")      # an analog: kept
    news(store, "fresh", days_ago=2)
    news(store, "dup-a", days_ago=3, headline="Acme wins order")
    news(store, "dup-b", days_ago=2.9, headline="Acme wins order")       # same story again: dropped
    news(store, "dup-c", days_ago=3, ticker="BOLT.NS", headline="Acme wins order")   # other ticker
    result = gc.collect(store=store, now=NOW)
    assert ids(store) == ["dup-a", "dup-c", "fresh", "old-developing"]
    assert sorted(result.news_dropped) == ["dup-b", "old-unconfirmed"]


def test_gc_keeps_the_alerted_copy_of_a_duplicate(store):
    news(store, "dup-a", days_ago=3, headline="Acme wins order")
    news(store, "dup-b", days_ago=2.9, headline="Acme wins order", state="developing", alerted=True)
    gc.collect(store=store, now=NOW)
    assert ids(store) == ["dup-b"]


def scan(store, scan_id, days_ago):
    created = (NOW - timedelta(days=days_ago)).isoformat()
    store.write_scan({"scan_id": scan_id, "asof": created[:10], "model_version": "xgb/v1",
                      "stage_counts": {}, "wait": 1, "created_at": created})
    store.write_candidates(scan_id, [("ACME.NS", "immediate", {"ticker": "ACME.NS"})])


def test_gc_prunes_scan_cache_older_than_90_days(store):
    scan(store, "old", config.GC_SCAN_CACHE_DAYS + 1)
    scan(store, "edge", config.GC_SCAN_CACHE_DAYS - 0.5)
    scan(store, "new", 1)
    result = gc.collect(store=store, now=NOW)
    assert ids(store, "scans", "scan_id") == ["edge", "new"]
    assert ids(store, "candidates", "scan_id") == ["edge", "new"]
    assert result.scans_dropped == ("old",)


def test_gc_never_deletes_closed_trades_alerts_or_retrain_rows(store):
    years = 3650
    news(store, "old-alert", days_ago=years, alerted=True)               # an alert, however old
    store.write_position({"trade_id": "T1", "ticker": "ACME.NS", "entry_date": "2016-01-04",
                          "entry": 100.0, "stop": 96.0, "target": 112.0, "status": "closed",
                          "outcome": "target", "r_multiple": 2.8, "model_version": "xgb/v1",
                          "scan_id": "old"})
    store.write_learning({"trade_id": "T1", "candidate_record": {}, "outcome": "target",
                          "r_multiple": 2.8, "days_held": 4, "model_version": "xgb/v1"})
    store.write_retrain({"run_id": "r1", "trigger": "quarterly", "promoted": 0,
                         "timestamp": (NOW - timedelta(days=years)).isoformat()})
    scan(store, "old", years)
    gc.collect(store=store, now=NOW)
    assert ids(store) == ["old-alert"]
    assert ids(store, "positions", "trade_id") == ["T1"]
    assert ids(store, "learning_log", "trade_id") == ["T1"]
    assert ids(store, "retrain_log", "run_id") == ["r1"]
    with pytest.raises(ValueError, match="alert"):
        store.prune_news_events(["old-alert"])


def last(store, job, days_ago):
    store.write_heartbeat(mt.job_thread(job), at=(NOW - timedelta(days=days_ago)).isoformat())


@pytest.fixture
def no_hold(monkeypatch):
    """The schedule as TRD 12.2 sets it, without the D85 hold on automatic retraining."""
    monkeypatch.setattr(config, "AUTO_RETRAIN_HOLD_UNTIL", None)


def test_maintenance_schedule_weekly_monthly_quarterly(store, no_hold):
    assert mt.due_jobs(store, now=NOW) == [j for j in mt.JOBS if j != "price_top_up"]   # never run: all due; the refresh covers the top-up
    last(store, "lake_refresh", 2)
    last(store, "price_top_up", 0)
    last(store, "garbage_collection", 2)
    last(store, "retrain", 2)
    assert mt.due_jobs(store, now=NOW) == []
    last(store, "lake_refresh", config.MAINTENANCE_LAKE_REFRESH_DAYS)
    assert mt.due_jobs(store, now=NOW) == ["lake_refresh"]
    last(store, "lake_refresh", 1)
    last(store, "garbage_collection", 26)                                 # 30 Oct: last month
    assert mt.due_jobs(store, now=NOW) == ["garbage_collection"]
    last(store, "garbage_collection", 1)
    last(store, "retrain", 60)                                            # 26 Sep: last quarter
    assert mt.due_jobs(store, now=NOW) == ["retrain"]
    last(store, "retrain", 40)                                            # 16 Oct: this quarter
    assert mt.due_jobs(store, now=NOW) == []


def test_maintenance_waits_for_the_market_to_close(store):
    morning = NOW.replace(hour=11)
    assert mt.run_due(store=store, now=morning, jobs={j: lambda: None for j in mt.JOBS}) == []


def test_maintenance_sets_and_restores_status(store, no_hold):
    store.set_system_status(SystemStatus.RUNNING)
    seen = {}

    def job(name):
        def run():
            seen[name] = store.get_system_status()["status"]
            if name == "retrain":
                raise RuntimeError("boom")
        return run

    ran = mt.run_due(store=store, now=NOW, jobs={j: job(j) for j in mt.JOBS})
    assert ran == [j for j in mt.JOBS if j != "price_top_up"]
    assert seen == {"lake_refresh": "DOWNLOADING", "garbage_collection": "MAINTENANCE",
                    "retrain": "MAINTENANCE"}
    assert store.get_system_status()["status"] == "RUNNING"              # restored, even after a failure
    beat = store.query("SELECT * FROM heartbeats WHERE thread = ?", (mt.job_thread("retrain"),))[0]
    assert "boom" in beat["last_error"]
    ok = store.query("SELECT * FROM heartbeats WHERE thread = ?", (mt.job_thread("lake_refresh"),))[0]
    assert ok["last_error"] is None and ok["last_beat"] == NOW.isoformat()


def test_maintenance_runs_a_queued_drift_retrain(store, no_hold):
    calls = []
    for j in mt.JOBS:
        last(store, j, 1)
    last(store, "price_top_up", 0)
    ran = mt.run_due(store=store, now=NOW, jobs={j: lambda: None for j in mt.JOBS},
                     pending_retrain=lambda: calls.append("drift") or True)
    assert ran == ["drift_retrain"] and calls == ["drift"]


def test_retrain_held_until_after_the_paper(store):
    """D85: before AUTO_RETRAIN_HOLD_UNTIL no retrain is due, quarterly or drift-queued;
    the download and the clean-up still run. From that date both are back."""
    assert config.AUTO_RETRAIN_HOLD_UNTIL is not None and NOW.date() < config.AUTO_RETRAIN_HOLD_UNTIL
    assert mt.due_jobs(store, now=NOW) == ["lake_refresh", "garbage_collection"]   # never run
    drift = []
    ran = mt.run_due(store=store, now=NOW, jobs={j: lambda: None for j in mt.JOBS},
                     pending_retrain=lambda: drift.append("drift") or True)
    assert ran == ["lake_refresh", "garbage_collection"] and drift == []
    assert mt.last_run(store, "retrain") is None
    hold = datetime.combine(config.AUTO_RETRAIN_HOLD_UNTIL, datetime.min.time(), IST)
    assert "retrain" not in mt.due_jobs(store, now=hold - timedelta(minutes=1))
    assert "retrain" in mt.due_jobs(store, now=hold.replace(hour=20))
    ran = mt.run_due(store=store, now=hold.replace(hour=20), jobs={j: lambda: None for j in mt.JOBS},
                     pending_retrain=lambda: drift.append("drift") or True)
    assert ran[-2:] == ["retrain", "drift_retrain"] and drift == ["drift"]


def at(day, hhmm):
    return datetime(2026, 11, day, *map(int, hhmm.split(":")), tzinfo=IST)


def test_price_top_up_due_once_after_each_settled_close(store):
    """D86: due from PRICE_TOP_UP_AFTER on a weekday, once; a weekend or early morning catches
    up the last weekday; a full refresh since that close covers it."""
    store.write_heartbeat(mt.job_thread("lake_refresh"), at=at(23, "21:00").isoformat())
    store.write_heartbeat(mt.job_thread("garbage_collection"), at=at(23, "21:00").isoformat())
    top_up = lambda now: "price_top_up" in mt.due_jobs(store, now=now)       # noqa: E731
    assert not top_up(at(24, "16:29")) and top_up(at(24, "16:30")) and top_up(at(25, "16:30"))
    store.write_heartbeat(mt.job_thread("price_top_up"), at=at(25, "16:40").isoformat())
    assert not top_up(at(25, "23:00")) and not top_up(at(26, "08:00"))     # done for the 25th
    assert top_up(at(26, "16:30"))
    store.write_heartbeat(mt.job_thread("price_top_up"), at=at(27, "17:00").isoformat())   # Friday
    assert not top_up(at(28, "10:00")) and not top_up(at(30, "09:00"))     # weekend, Monday morning
    store.write_heartbeat(mt.job_thread("price_top_up"), at=at(26, "17:00").isoformat())
    assert top_up(at(28, "10:00"))                                          # missed Friday: caught up
    store.write_heartbeat(mt.job_thread("lake_refresh"), at=at(28, "10:05").isoformat())
    assert not top_up(at(28, "11:00"))                                      # the full refresh covers it


def test_price_top_up_waits_while_a_full_refresh_is_due(store):
    assert "lake_refresh" in mt.due_jobs(store, now=NOW)
    assert "price_top_up" not in mt.due_jobs(store, now=NOW)


def test_price_top_up_job_tops_up_then_runs_the_quality_gate(store, monkeypatch):
    import data.downloader as dl
    import data.quality_checker as qc
    calls = []
    monkeypatch.setattr(dl, "top_up_universe_data", lambda **kw: calls.append(("top_up", kw)))
    monkeypatch.setattr(qc, "run_quality_gate", lambda **kw: calls.append(("gate", kw)))
    mt.default_jobs(store, NOW)["price_top_up"]()
    assert calls == [("top_up", {"now": NOW, "store": store}),
                     ("gate", {"report_path": config.LIVE_QUALITY_REPORT_PATH})]


def test_run_now_runs_one_job_at_once_and_records_it(store):
    """The dashboard's Update prices button (D86): the job's status, heartbeat and error, as
    when the schedule runs it, so the evening run does not repeat it."""
    store.set_system_status(SystemStatus.RUNNING, detail="threads")
    seen = []
    jobs = {"price_top_up": lambda: seen.append(store.get_system_status()["status"])}
    assert mt.run_now(store, "price_top_up", now=NOW, jobs=jobs) is None
    assert seen == ["DOWNLOADING"] and store.get_system_status()["status"] == "RUNNING"
    assert mt.last_run(store, "price_top_up") == NOW
    jobs = {"price_top_up": lambda: 1 / 0}
    assert "ZeroDivisionError" in mt.run_now(store, "price_top_up", now=NOW, jobs=jobs)


def test_lake_refresh_downloads_in_full(store, monkeypatch):
    """Without full, the downloader skips every ticker that has a file (it resumes a first
    download), so a refresh would fetch nothing and the quality gate would then find the
    whole lake stale."""
    import data.downloader as dl
    import data.quality_checker as qc
    calls = []
    monkeypatch.setattr(dl, "sync_universe_data", lambda **kw: calls.append(("sync", kw)))
    monkeypatch.setattr(qc, "run_quality_gate", lambda **kw: calls.append(("gate", kw)))
    mt.default_jobs(store, NOW)["lake_refresh"]()
    assert calls == [("sync", {"full": True}), ("gate", {"report_path": config.LIVE_QUALITY_REPORT_PATH})]


def test_the_running_system_writes_its_quality_report_outside_the_repo():
    """The committed reports/data_quality.txt is Gate 0's evidence; the weekly refresh and the
    daily top-up (D86) write theirs to an ignored file instead of rewriting it."""
    path = config.LIVE_QUALITY_REPORT_PATH
    assert path != config.REPORTS_DIR / "data_quality.txt"
    ignored = (config.ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert path.relative_to(config.ROOT).as_posix() in ignored
