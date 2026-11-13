"""NSE trading days and market hours.

Past trading days come from a supplied date index (the NIFTY 50 series once the lake
exists), so exchange holidays in history are known exactly. Dates after the end of that
index are weekdays minus a supplied holiday list. All times are timezone-aware; IST has no
daylight saving, so a fixed UTC+05:30 offset is exact.
"""
from __future__ import annotations

import bisect
from datetime import date, datetime, time, timedelta, timezone
from typing import Iterable

import pandas as pd

import config

IST = timezone(timedelta(hours=5, minutes=30), name="IST")


def _to_date(d: date | datetime | pd.Timestamp) -> date:
    if isinstance(d, pd.Timestamp):
        return d.date()
    if isinstance(d, datetime):
        return d.date()
    return d


class NSECalendar:
    """Trading-day arithmetic over a known history plus a projected future."""

    def __init__(self, trading_days: Iterable[date] | pd.DatetimeIndex,
                 holidays: Iterable[date] = ()) -> None:
        days = sorted({_to_date(d) for d in trading_days})
        if not days:
            raise ValueError("trading_days must not be empty")
        self._history = days
        self._history_set = set(days)
        self._first = days[0]
        self._last = days[-1]
        self._holidays = {_to_date(h) for h in holidays}

    # -- single days ------------------------------------------------------------------
    def is_trading_day(self, d: date) -> bool:
        d = _to_date(d)
        if d < self._first:
            raise ValueError(f"{d} is before the calendar's first known day {self._first}")
        if d <= self._last:
            return d in self._history_set
        return d.weekday() < 5 and d not in self._holidays

    def add_trading_days(self, d: date, n: int) -> date:
        """The n-th trading day after d (before d if n < 0). n = 0 returns d unchanged."""
        d = _to_date(d)
        step = 1 if n > 0 else -1
        current = d
        for _ in range(abs(n)):
            current = current + timedelta(days=step)
            while current >= self._first and not self.is_trading_day(current):
                current = current + timedelta(days=step)
            if current < self._first:
                raise ValueError(f"moving {n} trading days from {d} leaves the known history")
        return current

    def trading_days_between(self, start: date, end: date) -> list[date]:
        """Every trading day d with start <= d <= end. Raises if start is before the history."""
        start, end = _to_date(start), _to_date(end)
        if start > end:
            raise ValueError(f"start {start} is after end {end}")
        if start < self._first:
            raise ValueError(f"{start} is before the calendar's first known day {self._first}")
        lo = bisect.bisect_left(self._history, start)
        hi = bisect.bisect_right(self._history, end)
        days = self._history[lo:hi]
        current = max(start, self._last + timedelta(days=1))
        while current <= end:
            if self.is_trading_day(current):
                days.append(current)
            current += timedelta(days=1)
        return days

    # -- intraday ---------------------------------------------------------------------
    def is_market_open(self, ts: datetime) -> bool:
        """True from MARKET_OPEN to MARKET_CLOSE IST (both minutes included) on a trading day."""
        if ts.tzinfo is None or ts.tzinfo.utcoffset(ts) is None:
            raise ValueError("ts must be timezone-aware")
        local = ts.astimezone(IST)
        if not self.is_trading_day(local.date()):
            return False
        minute = local.time().replace(second=0, microsecond=0)
        return _parse(config.MARKET_OPEN) <= minute <= _parse(config.MARKET_CLOSE)


def _parse(hhmm: str) -> time:
    hh, mm = hhmm.split(":")
    return time(int(hh), int(mm))
