"""The stability log (Task 5.15, PRD 8 "Stability", D92).

`python -m ops.stability [--db PATH] [--out PATH]` writes `reports/stability_log.md` from the
`runs` rows the controller writes (ops/system_controller.RunLog) and the state it keeps.

A run ends one of four ways:
- clean: it wrote its end ("shutdown: ...", or "self-test failed at ..." with no thread run);
- crash: it ended in an error ("error: ..."), or it wrote no end and the next start's lock
  found it dead (`recovered_pid`). A power cut or a PC switched off without stopping the system
  first is a crash (owner, D92): the system cannot tell it from one;
- unexplained: it wrote no end and the next start did not find it dead, so two copies may have
  run at once; that start is a lock violation;
- open: the latest run, with no end yet (running, or not restarted since it stopped).

A lock violation is also a start before an earlier run's end. A crash is dated at the run's
last sighting (its end, or `last_seen`), a lock violation at the second start.

Only NSE trading days count (owner, D92). A trading day counts once its session has closed
and from the first one whose session ends after the first recorded start. It ran when a run's
threads were up for any part of the session (MARKET_OPEN to MARKET_CLOSE IST); it is clean when
it ran and no incident falls after the previous trading day's close up to its own close, so an
incident on a weekend or holiday is charged to the next trading day. The streak is the number
of consecutive clean trading days; `STABILITY_DAYS` of them meet the PRD target.

The report says how the system stayed up, never how trades did: it is no track record (D80).
Same state and the same `now` give the same text.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd

import config
from agents.position_monitor import market_calendar
from core.calendar import IST, NSECalendar
from core.state import StateStore

REPORT_PATH = config.REPORTS_DIR / "stability_log.md"
ENDINGS = ("clean", "crash", "unexplained", "open")
INCIDENTS = ("crash", "lock_violation")
DAY_COLUMNS = ("date", "ran", "crashes", "violations", "clean")
WEEK_COLUMNS = ("week", "trading_days", "ran", "clean", "crashes", "violations", "alerts",
                "trades_opened", "trades_closed")


@dataclass(frozen=True)
class RunVerdict:
    run_id: str
    pid: int
    started_at: datetime
    running_from: datetime | None      # threads started; None when the boot never got there
    until: datetime                    # its end, or the last time it was seen alive
    ending: str                        # one of ENDINGS
    reason: str
    recovered_pid: int | None


@dataclass(frozen=True)
class Incident:
    kind: str                          # one of INCIDENTS
    at: datetime
    run_id: str                        # the run that crashed, or the start that broke the lock
    detail: str


def _ts(value) -> datetime | None:
    if not value:
        return None
    ts = datetime.fromisoformat(str(value))
    return ts.astimezone(IST) if ts.tzinfo else ts.replace(tzinfo=IST)


def classify_runs(rows: Iterable[Mapping]) -> tuple[list[RunVerdict], list[Incident]]:
    """Each run's ending, and the crashes and lock violations, both in time order."""
    runs = sorted(rows, key=lambda r: (_ts(r["started_at"]), r["run_id"]))
    verdicts, incidents = [], []
    for i, r in enumerate(runs):
        start, ended = _ts(r["started_at"]), _ts(r.get("ended_at"))
        seen = _ts(r.get("last_seen")) or ended or start
        reason = r.get("end_reason") or ""
        nxt = runs[i + 1] if i + 1 < len(runs) else None
        if ended is not None:
            ending, until = ("crash" if reason.startswith("error:") else "clean"), ended
        elif nxt is None:
            ending, until = "open", seen
        elif nxt.get("recovered_pid") == r["pid"]:
            ending, until = "crash", seen
            reason = f"no clean stop; pid {nxt['pid']} found its lock dead"
        else:
            ending, until = "unexplained", seen
            reason = "no clean stop, and the next start did not find it dead"
        if ending == "crash":
            incidents.append(Incident("crash", until, r["run_id"],
                                      f"pid {r['pid']}, last seen {_fmt(until)}: {reason}"))
        verdicts.append(RunVerdict(r["run_id"], int(r["pid"]), start, _ts(r.get("running_at")),
                                   until, ending, reason, r.get("recovered_pid")))
        if i:
            broken = _overlapped(runs[:i], r, verdicts[i - 1])
            if broken:
                incidents.append(Incident("lock_violation", start, r["run_id"], broken))
    incidents.sort(key=lambda x: (x.at, x.kind, x.run_id))
    return verdicts, incidents


def _overlapped(earlier: Sequence[Mapping], run: Mapping, previous: RunVerdict) -> str | None:
    """Why `run` started while another copy may have been running, or None."""
    start = _ts(run["started_at"])
    for e in earlier:
        ended = _ts(e.get("ended_at"))
        if ended is not None and ended > start:
            return f"pid {run['pid']} started while pid {e['pid']} ran (it stopped {_fmt(ended)})"
    if previous.ending == "unexplained":
        return (f"pid {run['pid']} started while pid {previous.pid} had not stopped cleanly "
                "and its lock was not found dead")
    return None


def _session(d: date) -> tuple[datetime, datetime]:
    return (datetime.combine(d, time.fromisoformat(config.MARKET_OPEN), IST),
            datetime.combine(d, time.fromisoformat(config.MARKET_CLOSE), IST))


def day_table(verdicts: Sequence[RunVerdict], incidents: Sequence[Incident],
              calendar: NSECalendar, *, now: datetime) -> pd.DataFrame:
    """One row per counted trading day: ran, crashes, violations, clean."""
    now = now.astimezone(IST)
    if not verdicts or min(v.started_at for v in verdicts).date() > now.date():
        return pd.DataFrame(columns=list(DAY_COLUMNS))
    first = min(v.started_at for v in verdicts)
    days = [d for d in calendar.trading_days_between(first.date(), now.date())
            if first < _session(d)[1] <= now]
    rows, previous_close = [], None
    for d in days:
        open_, close = _session(d)
        ran = any(v.running_from is not None and v.running_from < close and v.until > open_
                  for v in verdicts)
        charged = [i for i in incidents
                   if i.at <= close and (previous_close is None or i.at > previous_close)]
        crashes = sum(i.kind == "crash" for i in charged)
        violations = sum(i.kind == "lock_violation" for i in charged)
        rows.append({"date": d, "ran": ran, "crashes": crashes, "violations": violations,
                     "clean": ran and not crashes and not violations})
        previous_close = close
    return pd.DataFrame(rows, columns=list(DAY_COLUMNS))


def streaks(days: pd.DataFrame) -> tuple[int, int]:
    """(current, longest) runs of consecutive clean trading days."""
    current = longest = 0
    for clean in days["clean"]:
        current = current + 1 if clean else 0
        longest = max(longest, current)
    return current, longest


def weekly_table(days: pd.DataFrame, *, store) -> pd.DataFrame:
    """Per week (Monday) of counted days: the stability figures, alerts sent, paper trades
    opened (entry date) and closed (exit date)."""
    if days.empty:
        return pd.DataFrame(columns=list(WEEK_COLUMNS))
    alerts = [str(r["alerted_at"])[:10] for r in
              store.query("SELECT alerted_at FROM news_events WHERE alerted_at IS NOT NULL")]
    trades = store.query("SELECT entry_date, exit_date FROM positions")
    rows = []
    weeks = days.assign(week=[d - timedelta(days=d.weekday()) for d in days["date"]])
    for week, group in weeks.groupby("week", sort=True):
        lo, hi = week.isoformat(), (week + timedelta(days=7)).isoformat()
        inside = lambda s: s is not None and lo <= str(s)[:10] < hi   # noqa: E731
        rows.append({"week": week, "trading_days": len(group), "ran": int(group["ran"].sum()),
                     "clean": int(group["clean"].sum()), "crashes": int(group["crashes"].sum()),
                     "violations": int(group["violations"].sum()),
                     "alerts": sum(inside(a) for a in alerts),
                     "trades_opened": sum(inside(t["entry_date"]) for t in trades),
                     "trades_closed": sum(inside(t["exit_date"]) for t in trades)})
    return pd.DataFrame(rows, columns=list(WEEK_COLUMNS))


def _fmt(ts: datetime | None) -> str:
    return ts.astimezone(IST).strftime("%Y-%m-%d %H:%M") if ts else "-"


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _yes(flag) -> str:
    return "yes" if flag else "no"


def render_stability_log(*, store, now: datetime, calendar: NSECalendar | None = None) -> str:
    """`reports/stability_log.md` as of `now`."""
    now = now.astimezone(IST)
    verdicts, incidents = classify_runs(store.query("SELECT * FROM runs"))
    lines = ["# Stability log", "",
             "Task 5.15 (D92): the trading system's own record of its runs during the "
             "paper-trading period. It says whether the system stayed up, never how trades did, "
             "so it is not a track record.", "",
             f"As of {now.date().isoformat()}; a trading day counts once its session has closed. "
             f"Config hash: `{config.config_hash()}`.", ""]
    if not verdicts:
        return "\n".join(lines + ["No controller run recorded yet.", ""])
    calendar = calendar or market_calendar(today=now.date())
    days = day_table(verdicts, incidents, calendar, now=now)
    current, longest = streaks(days)
    met = "met" if longest >= config.STABILITY_DAYS else "not yet met"
    crashes = sum(i.kind == "crash" for i in incidents)
    lines += ["## Summary", "",
              f"- Runs recorded: {len(verdicts)} (first started {_fmt(verdicts[0].started_at)} IST)",
              f"- Crashes: {crashes}",
              f"- Lock violations: {len(incidents) - crashes}",
              f"- Trading days counted: {len(days)}; the system ran on {int(days['ran'].sum())}, "
              f"clean {int(days['clean'].sum())}",
              f"- Current run of clean trading days: {current}",
              f"- Longest run of clean trading days: {longest} (target {config.STABILITY_DAYS}): {met}",
              "",
              "A trading day is clean when the system's threads ran during part of its session "
              f"({config.MARKET_OPEN}-{config.MARKET_CLOSE} IST) and no crash or lock violation "
              "fell after the previous trading day's close up to its own. A stop without a clean "
              "shutdown, a power cut included, is a crash. Weekends and holidays are skipped.", ""]
    lines += ["## Incidents", ""]
    if incidents:
        lines += ["| When (IST) | Kind | Run | Detail |", "| --- | --- | --- | --- |"]
        lines += [f"| {_fmt(i.at)} | {i.kind.replace('_', ' ')} | {i.run_id} | {_cell(i.detail)} |"
                  for i in incidents]
    else:
        lines.append("None.")
    lines += ["", "## Runs", "",
              "| Run | Started (IST) | Threads from | Until | Ending | Reason |",
              "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {v.run_id} | {_fmt(v.started_at)} | {_fmt(v.running_from)} | {_fmt(v.until)} "
              f"| {v.ending} | {_cell(v.reason) or '-'} |" for v in verdicts]
    weeks = weekly_table(days, store=store)
    lines += ["", "## Weeks", "",
              "| Week of | Trading days | Ran | Clean | Crashes | Lock violations | Alerts sent "
              "| Paper trades opened | Paper trades closed |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {w.week.isoformat()} | {w.trading_days} | {w.ran} | {w.clean} | {w.crashes} "
              f"| {w.violations} | {w.alerts} | {w.trades_opened} | {w.trades_closed} |"
              for w in weeks.itertuples()]
    lines += ["", "## Trading days", "",
              "| Date | Ran | Crashes | Lock violations | Clean |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {d.date.isoformat()} | {_yes(d.ran)} | {d.crashes} | {d.violations} | {_yes(d.clean)} |"
              for d in days.itertuples()]
    beats = store.query("SELECT thread, last_beat, last_error FROM heartbeats ORDER BY thread")
    lines += ["", "## Heartbeats now", "", "| Thread | Last beat (IST) | Last error |",
              "| --- | --- | --- |"]
    lines += [f"| {b['thread']} | {_fmt(_ts(b['last_beat']))} | {_cell(b['last_error'] or '-')} |"
              for b in beats]
    return "\n".join(lines + [""])


def write_stability_log(*, store=None, now: datetime | None = None,
                        calendar: NSECalendar | None = None, path: Path | None = None) -> Path:
    store = store if store is not None else StateStore()
    path = Path(path) if path is not None else REPORT_PATH
    text = render_stability_log(store=store, now=now or datetime.now(IST), calendar=calendar)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ops.stability",
                                     description="Write the stability log from state.sqlite.")
    parser.add_argument("--db", type=Path, help="state database (default: config.STATE_DB_PATH)")
    parser.add_argument("--out", type=Path, help=f"default: {REPORT_PATH}")
    args = parser.parse_args(argv)
    store = StateStore(args.db) if args.db else StateStore()
    try:
        print(write_stability_log(store=store, path=args.out))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
