"""Task 5.15 (D92): the stability log, `python -m ops.stability`.

The controller writes one `runs` row per start (pid, start, the dead holder its lock found,
when the threads started, last seen, end and reason). `ops/stability.py` reads them: a run
that ended in an error, or that a later start found dead, is a crash; a start while an
earlier run had not stopped, and was not found dead, is a lock violation. A power cut counts
as a crash (owner, D92). Only NSE trading days count toward the 30 days, and the system must
have run in each one's session; weekends and holidays are skipped, an incident on one is
charged to the next trading day.
"""
from __future__ import annotations

import threading
import time
from datetime import date, datetime

import pandas as pd
import pytest

import config
from core.calendar import IST, NSECalendar
from core.state import StateStore, SystemStatus
from ops import stability as st
from ops import system_controller as sc
from ops.selftest import CHECKS, Check, SelfTestResult

pytestmark = pytest.mark.phase5

WAIT = 30
POLL = 0.01
PASSED = SelfTestResult(tuple(Check(name, True, "ok") for name in CHECKS))
FAILED = SelfTestResult((Check("config", True, "ok"), Check("lake", False, "no prices")))
# Weekdays from Monday 4 Jan 2027; Tuesday 26 Jan 2027 (Republic Day) is a holiday.
HOLIDAY = date(2027, 1, 26)
CAL = NSECalendar([d.date() for d in pd.bdate_range("2027-01-04", "2027-03-31")
                   if d.date() != HOLIDAY])


def t(day: str, hhmm: str = "09:00") -> str:
    return datetime.fromisoformat(f"{day}T{hhmm}:00").replace(tzinfo=IST).isoformat()


def at(day: str, hhmm: str = "09:00") -> datetime:
    return datetime.fromisoformat(t(day, hhmm))


@pytest.fixture
def store(tmp_path):
    return StateStore(tmp_path / "state.sqlite")


def run(store, pid, start, *, end=None, reason=None, recovered=None, running=True, seen=None):
    """One `runs` row as the controller writes it; `running=False` is a boot that stopped at
    the self-test."""
    store.write_run({"run_id": f"{pid}@{start}", "pid": pid, "started_at": start,
                     "recovered_pid": recovered, "running_at": start if running else None,
                     "last_seen": seen or end or start, "ended_at": end, "end_reason": reason})


def outcomes(store):
    verdicts, incidents = st.classify_runs(store.query("SELECT * FROM runs"))
    return ({v.pid: v.ending for v in verdicts},
            [(i.kind, i.run_id.split("@")[0]) for i in incidents])


# --- classifying runs ------------------------------------------------------------------

def test_stability_log_detects_crash_or_lock_violation(store, tmp_path):
    """The query behind the stability figure: a clean stop is not an incident; a run a later
    start found dead is a crash; a start while a run had not stopped, its lock not found dead,
    is a lock violation; the log says so and the 30-day count restarts after each."""
    run(store, 101, t("2027-01-04"), end=t("2027-01-05", "20:00"), reason="shutdown: SIGINT")
    run(store, 102, t("2027-01-06"), seen=t("2027-01-07", "13:00"))           # died
    run(store, 103, t("2027-01-08"), recovered=102, seen=t("2027-01-11", "16:00"))   # no end
    run(store, 104, t("2027-01-12"), seen=t("2027-01-13", "17:00"))            # 103 not found dead
    ends, incidents = outcomes(store)
    assert ends == {101: "clean", 102: "crash", 103: "unexplained", 104: "open"}
    assert incidents == [("crash", "102"), ("lock_violation", "104")]

    path = st.write_stability_log(store=store, now=at("2027-01-13", "18:00"), calendar=CAL,
                                  path=tmp_path / "stability_log.md")
    text = path.read_text(encoding="utf-8")
    assert "Crashes: 1" in text and "Lock violations: 1" in text
    assert "| 2027-01-07 | yes | 1 | 0 | no |" in text       # the crash, charged to its last sighting
    assert "| 2027-01-12 | yes | 0 | 1 | no |" in text       # the second copy started
    assert "Current run of clean trading days: 1" in text   # 13 Jan only


def test_an_error_end_is_a_crash(store):
    run(store, 1, t("2027-01-04"), end=t("2027-01-04", "11:00"), reason="error: OSError: disk")
    assert outcomes(store) == ({1: "crash"}, [("crash", "1")])


def test_two_copies_running_at_once_is_a_lock_violation(store):
    """Both stopped cleanly, but the second started before the first stopped."""
    run(store, 1, t("2027-01-04"), end=t("2027-01-04", "15:00"), reason="shutdown: SIGINT")
    run(store, 2, t("2027-01-04", "12:00"), end=t("2027-01-04", "16:00"), reason="shutdown: SIGINT")
    assert outcomes(store) == ({1: "clean", 2: "clean"}, [("lock_violation", "2")])


def test_the_last_run_still_open_is_no_incident(store):
    run(store, 1, t("2027-01-04"), seen=t("2027-01-05", "10:00"))
    assert outcomes(store) == ({1: "open"}, [])


def test_a_selftest_failure_is_no_crash_and_no_run(store):
    run(store, 1, t("2027-01-04"), end=t("2027-01-04", "09:01"),
        reason="self-test failed at ollama: refused", running=False)
    verdicts, incidents = st.classify_runs(store.query("SELECT * FROM runs"))
    assert verdicts[0].ending == "clean" and verdicts[0].running_from is None
    assert incidents == []
    days = st.day_table(verdicts, incidents, CAL, now=at("2027-01-04", "18:00"))
    assert not days["ran"].any()                             # the threads never started


# --- counting trading days ---------------------------------------------------------------

def _clean_days(store, start, end, *, now):
    run(store, 1, t(start, "08:00"), end=t(end, "18:00"), reason="shutdown: SIGINT")
    verdicts, incidents = st.classify_runs(store.query("SELECT * FROM runs"))
    return st.day_table(verdicts, incidents, CAL, now=now)


def test_only_trading_days_count(store):
    """Weekends and the holiday are skipped, neither counted nor breaking the streak."""
    days = _clean_days(store, "2027-01-04", "2027-02-15", now=at("2027-02-15", "18:00"))
    assert HOLIDAY not in set(days["date"])
    assert all(d.weekday() < 5 for d in days["date"])
    assert len(days) == 30 and days["clean"].all()
    current, longest = st.streaks(days)
    assert current == longest == 30


def test_a_trading_day_without_the_system_breaks_the_streak(store):
    run(store, 1, t("2027-01-04", "08:00"), end=t("2027-01-06", "18:00"), reason="shutdown: SIGINT")
    run(store, 2, t("2027-01-08", "08:00"), end=t("2027-01-12", "18:00"), reason="shutdown: SIGINT")
    verdicts, incidents = st.classify_runs(store.query("SELECT * FROM runs"))
    days = st.day_table(verdicts, incidents, CAL, now=at("2027-01-12", "18:00"))
    assert days.set_index("date").loc[date(2027, 1, 7), "ran"] == False   # noqa: E712
    assert st.streaks(days) == (3, 3)                       # 8, 11, 12 Jan; before it 4-6 Jan


def test_a_run_counts_for_a_day_it_covered_any_part_of_the_session(store):
    run(store, 1, t("2027-01-04", "14:00"), end=t("2027-01-04", "15:00"), reason="shutdown: SIGINT")
    run(store, 2, t("2027-01-05", "16:00"), end=t("2027-01-05", "20:00"), reason="shutdown: SIGINT")
    verdicts, incidents = st.classify_runs(store.query("SELECT * FROM runs"))
    days = st.day_table(verdicts, incidents, CAL, now=at("2027-01-05", "21:00")).set_index("date")
    assert days.loc[date(2027, 1, 4), "ran"] and not days.loc[date(2027, 1, 5), "ran"]


def test_a_weekend_crash_breaks_the_next_trading_day(store):
    run(store, 1, t("2027-01-04", "08:00"), seen=t("2027-01-09", "12:00"))      # died Saturday
    run(store, 2, t("2027-01-10", "10:00"), recovered=1, end=t("2027-01-12", "18:00"),
        reason="shutdown: SIGINT")
    verdicts, incidents = st.classify_runs(store.query("SELECT * FROM runs"))
    days = st.day_table(verdicts, incidents, CAL, now=at("2027-01-12", "18:00")).set_index("date")
    assert days.loc[date(2027, 1, 8), "clean"]
    assert days.loc[date(2027, 1, 11), "crashes"] == 1 and not days.loc[date(2027, 1, 11), "clean"]


def test_today_waits_for_the_close(store):
    days = _clean_days(store, "2027-01-04", "2027-01-05", now=at("2027-01-05", "12:00"))
    assert list(days["date"]) == [date(2027, 1, 4)]          # 5 Jan's session has not ended


def test_days_before_the_first_run_are_not_counted(store):
    days = _clean_days(store, "2027-01-06", "2027-01-07", now=at("2027-01-07", "18:00"))
    assert list(days["date"]) == [date(2027, 1, 6), date(2027, 1, 7)]


def test_target_met_after_stability_days(store, tmp_path):
    run(store, 1, t("2027-01-04", "08:00"), end=t("2027-02-15", "18:00"), reason="shutdown: SIGINT")
    text = st.render_stability_log(store=store, now=at("2027-02-15", "18:00"), calendar=CAL)
    assert f"Longest run of clean trading days: 30 (target {config.STABILITY_DAYS}): met" in text


# --- the report --------------------------------------------------------------------------

def test_weekly_section_counts_alerts_and_paper_trades(store):
    run(store, 1, t("2027-01-04", "08:00"), end=t("2027-01-15", "18:00"), reason="shutdown: SIGINT")
    store.write_news_event({"id": "n1", "timestamp": t("2027-01-05"), "ticker": "AAA.NS",
                            "category": "results", "state": "Confirmed", "sources": [],
                            "summary": "x", "alerted_at": t("2027-01-05", "10:00")})
    store.write_position({"trade_id": "AAA.NS@2027-01-06", "ticker": "AAA.NS",
                          "entry_date": "2027-01-07", "entry": 100.0, "stop": 95.0,
                          "target": 110.0, "status": "closed", "exit_date": "2027-01-12",
                          "outcome": "target", "model_version": "xgb/v2"})
    weeks = st.weekly_table(st.day_table(*st.classify_runs(store.query("SELECT * FROM runs")),
                                         CAL, now=at("2027-01-15", "18:00")), store=store)
    assert list(weeks["week"]) == [date(2027, 1, 4), date(2027, 1, 11)]
    assert list(weeks["alerts"]) == [1, 0]
    assert list(weeks["trades_opened"]) == [1, 0] and list(weeks["trades_closed"]) == [0, 1]
    assert list(weeks["clean"]) == [5, 5]


def test_report_is_deterministic_and_says_it_is_no_track_record(store):
    run(store, 1, t("2027-01-04", "08:00"), end=t("2027-01-08", "18:00"), reason="shutdown: SIGINT")
    store.write_heartbeat("news_agent", at=t("2027-01-08", "17:55"))
    kwargs = dict(store=store, now=at("2027-01-08", "18:00"), calendar=CAL)
    text = st.render_stability_log(**kwargs)
    assert text == st.render_stability_log(**kwargs)
    assert "not a track record" in text and config.config_hash() in text
    assert "| news_agent | 2027-01-08 17:55 |" in text


def test_report_with_no_runs(store):
    text = st.render_stability_log(store=store, now=at("2027-01-08", "18:00"), calendar=CAL)
    assert "No controller run recorded yet" in text


# --- the controller writes the runs ------------------------------------------------------

class FakeLock:
    def __init__(self, recovered=None):
        self.recovered = recovered


def _runs(store):
    return store.query("SELECT * FROM runs ORDER BY started_at")


def _boot_until_running(store, *, lock=None, **kwargs):
    result = {}
    beat = threading.Event()

    def task(now):
        store.write_heartbeat("w", at=now.isoformat())
        beat.set()

    thread = threading.Thread(target=lambda: result.setdefault("code", sc.boot(
        lock, store=store, dashboard=None, selftest=lambda s: PASSED,
        workers=[sc.Worker("w", 0.01, task)], signals=False, poll=POLL, **kwargs)), daemon=True)
    thread.start()
    assert beat.wait(WAIT)
    return thread, result


def test_boot_records_a_clean_run(store):
    thread, result = _boot_until_running(store, lock=FakeLock({"pid": 4242}))
    (row,) = _runs(store)
    assert row["running_at"] and row["ended_at"] is None and row["recovered_pid"] == 4242
    store.set_system_status(SystemStatus.SHUTDOWN, detail="dashboard")
    thread.join(WAIT)
    assert result["code"] == sc.EXIT_OK
    (row,) = _runs(store)
    assert row["ended_at"] and row["end_reason"].startswith("shutdown: system_status")
    assert st.classify_runs(_runs(store))[0][0].ending == "clean"


def test_last_seen_moves_while_running(store, monkeypatch):
    monkeypatch.setattr(config, "RUN_SEEN_SECONDS", 0.01)
    thread, _ = _boot_until_running(store)
    first = _runs(store)[0]["last_seen"]
    deadline = time.monotonic() + WAIT
    while _runs(store)[0]["last_seen"] == first:
        assert time.monotonic() < deadline, "last_seen never moved"
        time.sleep(POLL)
    store.set_system_status(SystemStatus.SHUTDOWN, detail="dashboard")
    thread.join(WAIT)


def test_selftest_failure_records_an_ended_run_that_never_ran(store):
    code = sc.boot(None, store=store, dashboard=None, selftest=lambda s: FAILED,
                   workers=[], signals=False, poll=POLL, hold_on_failure=False)
    assert code == sc.EXIT_SELFTEST_FAILED
    (row,) = _runs(store)
    assert row["running_at"] is None and row["end_reason"] == "self-test failed at lake: no prices"


def test_an_exception_out_of_boot_records_an_error_end(store):
    def broken(s):
        raise OSError("disk gone")

    with pytest.raises(OSError):
        sc.boot(None, store=store, dashboard=None, selftest=broken, workers=[], signals=False,
                poll=POLL)
    (row,) = _runs(store)
    assert row["end_reason"] == "error: OSError: disk gone"
    assert st.classify_runs(_runs(store))[0][0].ending == "crash"


def test_a_failing_run_write_never_stops_the_controller(store, monkeypatch):
    """The record is evidence, not a reason to stop trading: a write that fails is logged."""
    def refuse(row):
        raise OSError("locked")

    monkeypatch.setattr(store, "write_run", refuse)
    thread, result = _boot_until_running(store)
    store.set_system_status(SystemStatus.SHUTDOWN, detail="dashboard")
    thread.join(WAIT)
    assert result["code"] == sc.EXIT_OK


def test_main_writes_the_log(store, tmp_path, monkeypatch):
    monkeypatch.setattr(st, "market_calendar", lambda **kw: CAL)
    run(store, 1, t("2027-01-04", "08:00"), end=t("2027-01-05", "18:00"), reason="shutdown: SIGINT")
    out = tmp_path / "log.md"
    assert st.main(["--db", str(store.path), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Stability log")
