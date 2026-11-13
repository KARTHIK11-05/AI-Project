"""Task 0.4: NSE trading-day arithmetic and market hours."""
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from core.calendar import IST, NSECalendar

# Two weeks of history: Mon 2024-01-01 .. Fri 2024-01-12, with Wed 2024-01-10 a holiday
# (absent from the index, as it would be absent from the NIFTY series).
HISTORY = [d.date() for d in pd.bdate_range("2024-01-01", "2024-01-12") if d.day != 10]
# Future holidays (after the end of the supplied index).
FUTURE_HOLIDAYS = [date(2024, 1, 16)]


@pytest.fixture
def cal():
    return NSECalendar(HISTORY, holidays=FUTURE_HOLIDAYS)


def test_is_trading_day(cal):
    assert cal.is_trading_day(date(2024, 1, 9))
    assert not cal.is_trading_day(date(2024, 1, 10))   # holiday inside history
    assert not cal.is_trading_day(date(2024, 1, 13))   # Saturday
    assert cal.is_trading_day(date(2024, 1, 15))       # future weekday
    assert not cal.is_trading_day(date(2024, 1, 16))   # future holiday


def test_add_trading_days_skips_weekends_and_holidays(cal):
    assert cal.add_trading_days(date(2024, 1, 9), 1) == date(2024, 1, 11)    # skips holiday
    assert cal.add_trading_days(date(2024, 1, 12), 1) == date(2024, 1, 15)   # skips weekend
    assert cal.add_trading_days(date(2024, 1, 12), 2) == date(2024, 1, 17)   # skips future holiday
    assert cal.add_trading_days(date(2024, 1, 11), -1) == date(2024, 1, 9)
    assert cal.add_trading_days(date(2024, 1, 13), 1) == date(2024, 1, 15)   # from a weekend
    assert cal.add_trading_days(date(2024, 1, 9), 0) == date(2024, 1, 9)


def test_add_trading_days_before_history_raises(cal):
    with pytest.raises(ValueError):
        cal.add_trading_days(date(2024, 1, 2), -5)


def test_trading_days_between_before_history_raises(cal):
    with pytest.raises(ValueError):
        cal.trading_days_between(date(2023, 12, 1), date(2024, 1, 5))


def test_trading_days_between(cal):
    days = cal.trading_days_between(date(2024, 1, 8), date(2024, 1, 16))
    assert days == [date(2024, 1, d) for d in (8, 9, 11, 12, 15)]
    assert cal.trading_days_between(date(2024, 1, 13), date(2024, 1, 14)) == []
    with pytest.raises(ValueError):
        cal.trading_days_between(date(2024, 1, 12), date(2024, 1, 8))


@pytest.mark.parametrize(
    "hh,mm,expected",
    [(9, 14, False), (9, 15, True), (12, 0, True), (15, 30, True), (15, 31, False)],
)
def test_is_market_open_boundaries(cal, hh, mm, expected):
    assert cal.is_market_open(datetime(2024, 1, 9, hh, mm, tzinfo=IST)) is expected


def test_market_closed_on_weekend_and_holiday(cal):
    assert not cal.is_market_open(datetime(2024, 1, 13, 11, 0, tzinfo=IST))   # Saturday
    assert not cal.is_market_open(datetime(2024, 1, 10, 11, 0, tzinfo=IST))   # holiday


def test_market_open_converts_other_timezones(cal):
    # 04:00 UTC is 09:30 IST
    assert cal.is_market_open(datetime(2024, 1, 9, 4, 0, tzinfo=timezone.utc))
    assert not cal.is_market_open(datetime(2024, 1, 9, 3, 30, tzinfo=timezone.utc))


def test_naive_datetime_rejected(cal):
    with pytest.raises(ValueError):
        cal.is_market_open(datetime(2024, 1, 9, 10, 0))


def test_ist_is_utc_plus_0530():
    assert IST.utcoffset(None) == timedelta(hours=5, minutes=30)


def test_accepts_datetime_index():
    cal = NSECalendar(pd.DatetimeIndex(pd.to_datetime([str(d) for d in HISTORY])))
    assert cal.is_trading_day(date(2024, 1, 11))
