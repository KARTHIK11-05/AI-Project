"""The maintenance schedule (Task 5.5, TRD 12.2, D77).

The maintenance thread checks hourly which jobs are due:

| Job | Due when | Status while it runs |
| --- | --- | --- |
| `lake_refresh` | `MAINTENANCE_LAKE_REFRESH_DAYS` since the last run | DOWNLOADING |
| `price_top_up` | once a weekday from `PRICE_TOP_UP_AFTER` (D86), unless a refresh ran since | DOWNLOADING |
| `garbage_collection` | a new calendar month since the last run | MAINTENANCE |
| `retrain` | a new calendar quarter since the last run | MAINTENANCE |

and then runs a retrain a drift check queued (TRD 12.3), also under MAINTENANCE. Jobs wait
until the market is closed, because the monitors pause while they run. Before
`config.AUTO_RETRAIN_HOLD_UNTIL` (D85) neither retrain is due: a queued drift retrain stays
queued and runs once the hold ends. Each job's last run
is its heartbeat (`maintenance.<job>`), with the error if it failed; a failed job waits for
its next turn. The status before the job is restored afterwards, whatever happened.
"""
from __future__ import annotations

import logging
from datetime import datetime, time, timedelta
from typing import Callable, Mapping

import config
from core.calendar import IST
from core.state import SystemStatus

log = logging.getLogger(__name__)

HEARTBEAT = "maintenance"
JOBS = ("lake_refresh", "price_top_up", "garbage_collection", "retrain")
STATUS = {"lake_refresh": SystemStatus.DOWNLOADING, "price_top_up": SystemStatus.DOWNLOADING,
          "garbage_collection": SystemStatus.MAINTENANCE,
          "retrain": SystemStatus.MAINTENANCE, "drift_retrain": SystemStatus.MAINTENANCE}


def job_thread(job: str) -> str:
    return f"{HEARTBEAT}.{job}"


def last_run(store, job: str) -> datetime | None:
    rows = store.query("SELECT last_beat FROM heartbeats WHERE thread = ?", (job_thread(job),))
    return datetime.fromisoformat(rows[0]["last_beat"]).astimezone(IST) if rows else None


def _quarter(d: datetime) -> tuple[int, int]:
    return d.year, (d.month - 1) // 3


def retrain_held(now: datetime) -> bool:
    """True before `AUTO_RETRAIN_HOLD_UNTIL` (D85): no automatic retrain runs."""
    hold = config.AUTO_RETRAIN_HOLD_UNTIL
    return hold is not None and now.astimezone(IST).date() < hold


def last_settled_close(now: datetime) -> datetime:
    """The latest weekday `PRICE_TOP_UP_AFTER` at or before `now`: the last day whose bar is final."""
    local = now.astimezone(IST)
    moment = datetime.combine(local.date(), time(*map(int, config.PRICE_TOP_UP_AFTER.split(":"))), IST)
    while moment > local or moment.weekday() >= 5:
        moment -= timedelta(days=1)
    return moment


def due_jobs(store, *, now: datetime) -> list[str]:
    now = now.astimezone(IST)
    out = []
    for job in JOBS:
        last = last_run(store, job)
        if job == "retrain" and retrain_held(now):
            continue
        if job == "price_top_up":                   # D86; a due or later full refresh covers it
            refreshed = last_run(store, "lake_refresh")
            latest = max((d for d in (last, refreshed) if d is not None), default=None)
            if "lake_refresh" not in out and (latest is None or latest < last_settled_close(now)):
                out.append(job)
            continue
        if last is None:
            out.append(job)
        elif job == "lake_refresh":
            if now - last >= timedelta(days=config.MAINTENANCE_LAKE_REFRESH_DAYS):
                out.append(job)
        elif job == "garbage_collection":
            if (now.year, now.month) != (last.year, last.month):
                out.append(job)
        elif _quarter(now) != _quarter(last):
            out.append(job)
    return out


def _market_hours(now: datetime) -> bool:
    local = now.astimezone(IST)
    open_, close = (time(*map(int, t.split(":"))) for t in (config.MARKET_OPEN, config.MARKET_CLOSE))
    return local.weekday() < 5 and open_ <= local.time().replace(second=0, microsecond=0) <= close


def default_jobs(store, now: datetime) -> dict[str, Callable[[], object]]:
    def lake_refresh():
        from data.downloader import sync_universe_data
        from data.quality_checker import run_quality_gate
        sync_universe_data(full=True)       # a refresh is in full: adjusted prices change (TRD 6)
        run_quality_gate(report_path=config.LIVE_QUALITY_REPORT_PATH)

    def price_top_up():
        from data.downloader import top_up_universe_data
        from data.quality_checker import run_quality_gate
        top_up_universe_data(now=now, store=store)
        run_quality_gate(report_path=config.LIVE_QUALITY_REPORT_PATH)

    def garbage_collection():
        from agents.garbage_collector import collect
        return collect(store=store, now=now)

    def retrain():
        from agents.learning import retrain as run
        return run(store=store, trigger="quarterly", now=now)

    return {"lake_refresh": lake_refresh, "price_top_up": price_top_up,
            "garbage_collection": garbage_collection, "retrain": retrain}


def _run(store, job: str, fn: Callable[[], object], now: datetime) -> str | None:
    before = store.get_system_status()
    store.set_system_status(STATUS[job], detail=job)
    error = None
    try:
        fn()
    except Exception as exc:
        log.exception("maintenance job %s failed", job)
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if before:
            store.set_system_status(before["status"], detail=before["detail"])
        else:
            store.set_system_status(SystemStatus.RUNNING)
    store.write_heartbeat(job_thread(job), last_error=error, at=now.isoformat())
    return error


def run_now(store, job: str, *, now: datetime | None = None,
            jobs: Mapping[str, Callable[[], object]] | None = None) -> str | None:
    """Runs one job at once, whatever the schedule, with the same status and heartbeat (the
    dashboard's Update prices button, D86). Returns the error, or None."""
    now = now or datetime.now(IST)
    jobs = jobs if jobs is not None else default_jobs(store, now)
    return _run(store, job, jobs[job], now)


def run_due(*, store, now: datetime | None = None,
            jobs: Mapping[str, Callable[[], object]] | None = None,
            pending_retrain: Callable[[], bool] | None = None) -> list[str]:
    """Runs the due jobs, then a queued drift retrain, outside market hours. Returns what ran."""
    now = now or datetime.now(IST)
    store.write_heartbeat(HEARTBEAT, at=now.isoformat())
    if _market_hours(now):
        return []
    jobs = dict(jobs) if jobs is not None else default_jobs(store, now)
    ran = []
    for job in due_jobs(store, now=now):
        _run(store, job, jobs[job], now)
        ran.append(job)
    if retrain_held(now):                           # D85: a queued drift retrain waits
        return ran
    if pending_retrain is None:
        from agents.learning import pending_retrain as queued, run_pending_retrain
        if queued(store) is None:                   # nothing queued: the status is left alone
            return ran

        def pending_retrain():
            return run_pending_retrain(store=store, now=now) is not None
    flag = {}
    _run(store, "drift_retrain", lambda: flag.setdefault("ran", bool(pending_retrain())), now)
    if flag.get("ran"):
        ran.append("drift_retrain")
    return ran
