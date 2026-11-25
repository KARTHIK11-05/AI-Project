"""The watchlist monitor (Task 5.2, TRD 12.2, D53, D74).

A watchlist name passed the gate but closed more than `WATCHLIST_TRIGGER_PCT` above its
trigger level, so it was not worth chasing (D53). Each cycle, for every name still
watching, the monitor reads the latest close known at `now`:

- at or below its stored stop: **dropped** (the setup failed before it could be taken);
- within `WATCHLIST_TRIGGER_PCT` of the trigger level (where the scan would have put it
  in Immediate): **promoted**;
- otherwise **promoted** if a scan dated after the name was added ranks it Immediate (its
  score and price now pass together), else it keeps watching.

The status change, its time and its reason are written to the row. Promotion only flags
the name for the owner: it never opens a position (rule 3). `run_once` runs in NSE hours,
pauses on DOWNLOADING or MAINTENANCE, and writes the heartbeat.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime

import config
from agents.news_agent import WATCHING
from agents.position_monitor import Reader, default_reader, market_calendar, paused
from core.calendar import IST, NSECalendar

log = logging.getLogger(__name__)

HEARTBEAT = "watchlist_monitor"
PROMOTED, DROPPED = "promoted", "dropped"


@dataclass(frozen=True)
class WatchResult:
    checked: tuple[str, ...]
    promoted: tuple[str, ...]
    dropped: tuple[str, ...]
    errors: tuple[tuple[str, str], ...]


def _newer_immediate_scan(store, ticker: str, added: date) -> str | None:
    rows = store.query("SELECT s.scan_id FROM candidates c JOIN scans s ON s.scan_id = c.scan_id "
                       "WHERE c.ticker = ? AND c.bucket = 'immediate' AND s.asof > ? "
                       "ORDER BY s.asof DESC, s.scan_id DESC LIMIT 1", (ticker, added.isoformat()))
    return rows[0]["scan_id"] if rows else None


def verdict(row, close: float, *, store) -> tuple[str, str] | None:
    """(status, reason) for a name that changes, or None to keep watching."""
    if close <= row["stop"]:
        return DROPPED, f"closed at {close:.2f}, at or below the stop {row['stop']:.2f}"
    reach = row["trigger_level"] * (1 + config.WATCHLIST_TRIGGER_PCT / 100)
    if close <= reach:
        return PROMOTED, (f"closed at {close:.2f}, within {config.WATCHLIST_TRIGGER_PCT:g}% of the "
                          f"trigger {row['trigger_level']:.2f}")
    added = datetime.fromisoformat(row["added_at"]).astimezone(IST).date()
    scan_id = _newer_immediate_scan(store, row["ticker"], added)
    if scan_id:
        return PROMOTED, f"ranked Immediate by scan {scan_id}"
    return None


def check_watchlist(*, store, now: datetime, reader: Reader | None = None) -> WatchResult:
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    reader = reader or default_reader()
    asof = now.astimezone(IST).date()
    rows = store.query("SELECT * FROM watchlist WHERE status = ? ORDER BY ticker", (WATCHING,))
    checked, promoted, dropped, errors = [], [], [], []
    for row in rows:
        try:
            ohlcv = reader(row["ticker"], None, asof, asof)
            close = float(ohlcv["close"].iloc[-1])
            change = verdict(row, close, store=store)
            checked.append(row["ticker"])
            if change is None:
                continue
            status, reason = change
            store.write_watchlist({**row, "status": status, "reason": reason,
                                   "changed_at": now.isoformat()})
            (promoted if status == PROMOTED else dropped).append(row["ticker"])
        except Exception as exc:
            log.exception("watchlist name %s could not be checked", row["ticker"])
            errors.append((row["ticker"], f"{type(exc).__name__}: {exc}"))
    return WatchResult(tuple(checked), tuple(promoted), tuple(dropped), tuple(errors))


def run_once(*, store, now: datetime | None = None, reader: Reader | None = None,
             calendar: NSECalendar | None = None) -> WatchResult | None:
    """One cycle in NSE hours; None when paused or the market is closed. Heartbeat always."""
    now = now or datetime.now(IST)
    result = None
    if not paused(store):
        calendar = calendar or market_calendar(reader=reader, today=now.astimezone(IST).date())
        if calendar.is_market_open(now):
            result = check_watchlist(store=store, now=now, reader=reader)
    error = "; ".join(f"{t}: {r}" for t, r in result.errors) if result and result.errors else None
    store.write_heartbeat(HEARTBEAT, last_error=error, at=now.isoformat())
    return result
