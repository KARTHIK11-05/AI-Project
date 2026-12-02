"""Alert volume over the live run (Task 4.10, TRD 11.1, D65, D71).

`alert_volume_summary` reads `news_events` and counts the alerts sent in a window, per day
(IST) and per ticker, and the most sent in any NEWS_ALERT_WINDOW_HOURS, overall and per
ticker, which is what the rate limits cap. It also lists the stories stored in the window
that were not alerted, with the reason, so the review can look for missed alerts.
`read_cycles` summarises the cycle log `python -m agents.news_agent cycle --log` writes.
`render_alert_review` writes `reports/alert_volume_review.md`; which alerts were false and
which stories were missed come from the review file (JSON), so the report stays written by
code.

    python -m agents.alert_volume --trial [--start YYYY-MM-DD] [--days N] [--review PATH] [--out PATH]
    python -m agents.alert_volume --db PATH --log PATH --start YYYY-MM-DD [...]

A story alerted again when its state rose keeps only its latest `alerted_at`, so it counts
once here; the cycle log's alert count counts every send.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import config
from agents import news_agent
from core.calendar import IST

REPORT_PATH = config.REPORTS_DIR / "alert_volume_review.md"
_RATED = re.compile(r"\brated (\w+)\.")


@dataclass(frozen=True)
class AlertVolume:
    start: datetime
    end: datetime
    alerts: tuple[dict, ...]                      # sent in [start, end), by alerted_at
    per_day: dict[str, int]                       # every IST date in the window
    per_ticker: dict[str, int]
    per_day_ticker: dict[tuple[str, str], int]
    max_window_total: int                         # most sent in any NEWS_ALERT_WINDOW_HOURS
    max_window_per_ticker: dict[str, int]
    not_alerted: tuple[dict, ...]                 # stored by the window's cycles, never alerted

    @property
    def alert_ids(self) -> tuple[str, ...]:
        return tuple(a["id"] for a in self.alerts)

    @property
    def within_limits(self) -> bool:
        return (self.max_window_total <= config.NEWS_ALERT_MAX_TOTAL
                and all(n <= config.NEWS_ALERT_MAX_PER_TICKER
                        for n in self.max_window_per_ticker.values()))


@dataclass(frozen=True)
class Cycles:
    n: int
    first: datetime | None
    last: datetime | None
    longest_gap_hours: float                      # between cycles
    feed_failures: dict[str, int]                 # outlet -> cycles in which its feed failed
    crashed: int                                  # cycles that failed as a whole
    story_errors: int
    alerted: int                                  # alerts sent, every send counted
    head_gap_hours: float = 0.0                   # window start to the first cycle
    tail_gap_hours: float = 0.0                   # last cycle to the window's end (or now, if sooner)


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(IST)


def _severity(row: Mapping) -> str | None:
    impact = row.get("impact") or {}
    if isinstance(impact, str):
        impact = json.loads(impact)
    if impact.get("severity"):
        return impact["severity"]
    m = _RATED.search(row.get("summary") or "")
    return m.group(1) if m else None


headline = news_agent.headline_of      # the headline the alert quotes


def _why_not(row: Mapping, now: datetime, sent: Sequence[Mapping],
             names: Mapping[str, Sequence[str]]) -> str:
    severity = _severity(row)
    ranks = {s: i for i, s in enumerate(config.NEWS_SEVERITIES)}
    if row["state"] not in config.NEWS_ALERT_STATES:
        return row["state"]
    if ranks.get(severity, -1) < ranks[config.NEWS_ALERT_MIN_SEVERITY]:
        return f"severity {severity or 'unknown'}"
    block = news_agent.alert_block(row, sent, names)      # D90
    if block:
        return block
    if _when(row["timestamp"]) < now - timedelta(hours=config.NEWS_MAX_AGE_HOURS):
        return "held back by the limits until too old"
    return "held back by the limits"


def alert_volume_summary(store, *, start: datetime, days: int | None = None,
                         names: Mapping[str, Sequence[str]] | None = None) -> AlertVolume:
    """Alerts sent in [start, start + days), counted per day, per ticker and per rolling
    NEWS_ALERT_WINDOW_HOURS (a send at t counts the sends in (t - window, t], as the limits do).
    With `names`, a story the D90 rules keep from alerting says why (no names: the headline
    check is skipped)."""
    if start.tzinfo is None:
        raise ValueError("start must carry a timezone")
    start = start.astimezone(IST)
    end = start + timedelta(days=days or config.NEWS_TRIAL_DAYS)
    rows = store.query("SELECT * FROM news_events ORDER BY timestamp, id")
    all_sent = [r for r in rows if r["alerted_at"]]
    sent = sorted((r for r in rows if r["alerted_at"] and start <= _when(r["alerted_at"]) < end),
                  key=lambda r: (_when(r["alerted_at"]), r["id"]))
    alerts = tuple({"id": r["id"], "ticker": r["ticker"], "alerted_at": _when(r["alerted_at"]),
                    "timestamp": _when(r["timestamp"]), "state": r["state"],
                    "severity": _severity(r), "headline": headline(r)} for r in sent)
    day, last = start.date(), (end - timedelta(microseconds=1)).date()
    per_day: dict[str, int] = {}
    while day <= last:
        per_day[day.isoformat()] = 0
        day += timedelta(days=1)
    per_ticker: dict[str, int] = {}
    per_day_ticker: dict[tuple[str, str], int] = {}
    for a in alerts:
        d = a["alerted_at"].date().isoformat()
        per_day[d] += 1
        per_ticker[a["ticker"]] = per_ticker.get(a["ticker"], 0) + 1
        per_day_ticker[(d, a["ticker"])] = per_day_ticker.get((d, a["ticker"]), 0) + 1
    window = timedelta(hours=config.NEWS_ALERT_WINDOW_HOURS)
    max_total, max_ticker = 0, {t: 0 for t in per_ticker}
    for a in alerts:
        inside = [b for b in alerts if a["alerted_at"] - window < b["alerted_at"] <= a["alerted_at"]]
        max_total = max(max_total, len(inside))
        n = sum(b["ticker"] == a["ticker"] for b in inside)
        max_ticker[a["ticker"]] = max(max_ticker[a["ticker"]], n)
    # a cycle reads items up to NEWS_MAX_AGE_HOURS old, so the window's first cycle stores
    # stories published that long before it opened
    read_from = start - timedelta(hours=config.NEWS_MAX_AGE_HOURS)
    not_alerted = tuple(
        {"id": r["id"], "ticker": r["ticker"], "timestamp": _when(r["timestamp"]),
         "state": r["state"], "severity": _severity(r), "why": _why_not(r, end, all_sent, names or {}),
         "headline": headline(r)}
        for r in rows if not r["alerted_at"] and read_from <= _when(r["timestamp"]) < end)
    return AlertVolume(start, end, alerts, per_day, dict(sorted(per_ticker.items())),
                       per_day_ticker, max_total, dict(sorted(max_ticker.items())), not_alerted)


def read_cycles(path: Path, *, start: datetime, days: int | None = None,
                now: datetime | None = None) -> Cycles:
    """The cycle log's lines that fall in [start, start + days), and the hours at either end
    of the window with no cycle (up to `now` while the window is still open)."""
    end = start + timedelta(days=days or config.NEWS_TRIAL_DAYS)
    upto = min(end, now or datetime.now(IST))
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if start <= _when(r["at"]) < end:
                rows.append(r)
    rows.sort(key=lambda r: _when(r["at"]))
    times = [_when(r["at"]) for r in rows]
    hours = lambda a, b: max((b - a).total_seconds() / 3600, 0.0)   # noqa: E731
    gaps = [hours(a, b) for a, b in zip(times, times[1:])]
    head = hours(start, times[0] if times else upto)
    tail = hours(times[-1], upto) if times else 0.0
    failures: dict[str, int] = {}
    for r in rows:
        for outlet in r.get("failures", []):
            failures[outlet] = failures.get(outlet, 0) + 1
    return Cycles(n=len(rows), first=times[0] if times else None, last=times[-1] if times else None,
                  longest_gap_hours=max(gaps, default=0.0),
                  feed_failures=dict(sorted(failures.items())),
                  crashed=sum(1 for r in rows if r.get("crash")),
                  story_errors=sum(r.get("errors", 0) for r in rows),
                  alerted=sum(r.get("alerted", 0) for r in rows),
                  head_gap_hours=head, tail_gap_hours=tail)


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _t(when: datetime) -> str:
    return when.strftime("%Y-%m-%d %H:%M")


def render_alert_review(summary: AlertVolume, *, cycles: Cycles | None = None,
                        review: Mapping | None = None,
                        tickers: Sequence[str] | None = None) -> str:
    """`reports/alert_volume_review.md`. No run timestamps; same inputs, same text."""
    s, hours = summary, config.NEWS_ALERT_WINDOW_HOURS
    lines = ["# Alert volume review", "",
             f"Window: {_t(s.start)} to {_t(s.end)} IST ({(s.end - s.start).days} days).",
             f"Config hash: `{config.config_hash()}`."]
    if tickers:
        lines.append(f"Tickers watched ({len(tickers)}): {', '.join(tickers)}.")
    lines += ["", f"Limits (D65): at most {config.NEWS_ALERT_MAX_PER_TICKER} per ticker and "
              f"{config.NEWS_ALERT_MAX_TOTAL} in all in any {hours} hours. A story alerts when it "
              f"is {' or '.join(config.NEWS_ALERT_STATES)} and rated "
              f"{config.NEWS_ALERT_MIN_SEVERITY} or higher.", ""]
    busiest = max(s.max_window_per_ticker.values(), default=0)
    verdict = "Within the limits" if s.within_limits else "Over the limit"
    lines += [f"**{verdict}.** {len(s.alerts)} alert{'' if len(s.alerts) == 1 else 's'} in the window. The busiest {hours} hours "
              f"had {s.max_window_total} (limit {config.NEWS_ALERT_MAX_TOTAL}); the most on one "
              f"ticker in {hours} hours was {busiest} (limit {config.NEWS_ALERT_MAX_PER_TICKER}).", ""]
    if cycles is not None:
        c = cycles
        span = f", from {_t(c.first)} to {_t(c.last)}" if c.first else ""
        failed = (", ".join(f"{o} in {n} cycles" for o, n in c.feed_failures.items())
                  if c.feed_failures else "none")
        lines += ["## Cycles", "",
                  f"Cycles run: {c.n}{span}; longest gap between cycles: {c.longest_gap_hours:.1f} h "
                  "(the computer was off or asleep, or a cycle was skipped)."]
        if c.head_gap_hours >= 1:
            lines.append(f"No cycle ran in the window's first {c.head_gap_hours:.1f} h "
                         f"(from {_t(s.start)}).")
        if c.tail_gap_hours >= 1:
            lines.append(f"No cycle ran in the window's last {c.tail_gap_hours:.1f} h "
                         f"(after {_t(c.last)}): the computer was off or asleep, so news in "
                         "that time was not watched.")
        lines += [f"Feeds that failed: {failed}.",
                  f"Cycles that failed as a whole: {c.crashed}. Stories that failed: {c.story_errors}.",
                  f"Alerts sent, by the cycle log: {c.alerted} (a story alerted again when its state "
                  "rose counts each time; news_events keeps only its latest alert).", ""]
    lines += ["## Alerts per day", "", "| Day (IST) | Alerts | By ticker |", "| --- | ---: | --- |"]
    for d, n in s.per_day.items():
        by = ", ".join(f"{t} {k}" for (dd, t), k in sorted(s.per_day_ticker.items()) if dd == d)
        lines.append(f"| {d} | {n} | {by or '-'} |")
    names = sorted(set(tickers or ()) | set(s.per_ticker))
    lines += ["", "## Alerts per ticker", "",
              f"| Ticker | Alerts | Most in {hours} h |", "| --- | ---: | ---: |"]
    lines += [f"| {t} | {s.per_ticker.get(t, 0)} | {s.max_window_per_ticker.get(t, 0)} |" for t in names]
    false = dict((review or {}).get("false", {}))
    lines += ["", "## Alerts sent", ""]
    if s.alerts:
        lines += ["| Event | Ticker | Sent (IST) | State | Severity | Headline | Review |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for a in s.alerts:
            mark = ("not reviewed" if review is None else
                    f"false: {false[a['id']]}" if a["id"] in false else "right")
            lines.append(f"| {a['id']} | {a['ticker']} | {_t(a['alerted_at'])} | {a['state']} | "
                         f"{a['severity'] or '-'} | {_cell(a['headline'])} | {_cell(mark)} |")
    else:
        lines.append("None.")
    lines += ["", "## Stories stored but not alerted", "",
              f"Stories published from {config.NEWS_MAX_AGE_HOURS} hours before the window opened "
              "(the oldest a cycle reads), by when they were first published.", ""]
    if s.not_alerted:
        lines += ["| Event | Ticker | First seen (IST) | State | Why not alerted | Headline |",
                  "| --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {r['id']} | {r['ticker']} | {_t(r['timestamp'])} | {r['state']} | {r['why']} | "
                  f"{_cell(r['headline'])} |" for r in s.not_alerted]
    else:
        lines.append("None.")
    lines += ["", "## Review", ""]
    if review is None:
        lines += ["Not reviewed yet: each alert above is to be checked against its story, and the "
                  "stories not alerted, and the week's news on the tickers, for any that should "
                  "have alerted.", ""]
        return "\n".join(lines)
    unknown = sorted(set(false) - set(s.alert_ids))
    if unknown:
        raise ValueError(f"review marks unknown alerts false: {', '.join(unknown)}")
    lines.append(f"False alerts: {len(false)} of {len(s.alerts)}." if s.alerts else "False alerts: none sent.")
    missed = list(review.get("missed", []))
    lines += [f"Missed alerts: {len(missed)}.", ""]
    if missed:
        lines += ["| Day | Ticker | Headline | Why it was missed |", "| --- | --- | --- | --- |"]
        lines += [f"| {m['date']} | {m['ticker']} | {_cell(m['headline'])} | {_cell(m['why'])} |"
                  for m in missed]
        lines.append("")
    lines += [f"- {_cell(n)}" for n in review.get("notes", [])]
    return "\n".join(lines + [""])


def write_alert_review(text: str, path: Path | None = None) -> Path:
    path = Path(path or REPORT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    from core.state import StateStore

    parser = argparse.ArgumentParser(prog="python -m agents.alert_volume",
                                     description="Write reports/alert_volume_review.md.")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--trial", action="store_true", help="the live run in NEWS_TRIAL_DIR")
    where.add_argument("--db", type=Path, help="state file to read")
    parser.add_argument("--log", type=Path, help="cycle log (default with --trial: NEWS_TRIAL_DIR/cycles.jsonl)")
    parser.add_argument("--start", help="first day, YYYY-MM-DD (default: the first logged cycle)")
    parser.add_argument("--days", type=int, default=config.NEWS_TRIAL_DAYS)
    parser.add_argument("--review", type=Path, help="review file: {false: {id: reason}, missed: [...], notes: [...]}")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    db, log_path, review_path = args.db, args.log, args.review
    if args.trial:
        db = config.NEWS_TRIAL_DIR / "state.sqlite"
        log_path = log_path or config.NEWS_TRIAL_DIR / "cycles.jsonl"
        default_review = config.NEWS_TRIAL_DIR / "review.json"
        review_path = review_path or (default_review if default_review.exists() else None)
    if args.start:
        start = datetime.combine(date.fromisoformat(args.start), datetime.min.time(), IST)
    elif log_path and Path(log_path).exists():
        times = [_when(json.loads(line)["at"]) for line in
                 Path(log_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        if not times:
            parser.error("the cycle log is empty; give --start")
        start = min(times)
    else:
        parser.error("give --start, or a cycle log to start from")
    store = StateStore(db)
    try:
        names = news_agent.ticker_names(config.NEWS_TRIAL_TICKERS) if args.trial else None
        summary = alert_volume_summary(store, start=start, days=args.days, names=names)
    finally:
        store.close()
    cycles = read_cycles(log_path, start=start, days=args.days) if log_path and Path(log_path).exists() else None
    review = json.loads(Path(review_path).read_text(encoding="utf-8")) if review_path else None
    text = render_alert_review(summary, cycles=cycles, review=review,
                               tickers=list(config.NEWS_TRIAL_TICKERS) if args.trial else None)
    path = write_alert_review(text, args.out)
    print(f"wrote {path}: {len(summary.alerts)} alerts, "
          + ("within the limits" if summary.within_limits else "OVER THE LIMIT"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
