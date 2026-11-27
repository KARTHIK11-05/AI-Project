"""D86: the daily price top-up (data/downloader.top_up_universe_data).

The lake holds Yahoo's adjusted prices, which Yahoo rewrites after every split, bonus or
dividend, so the weekly refresh downloads in full (TRD 6). The top-up fetches only the last
`PRICE_TOP_UP_LOOKBACK_DAYS` and adds the days a file does not have yet, but only when the
days both hold agree: a stored close that moved means the history was re-adjusted, and that
ticker is downloaded in full instead.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

import config
from core.calendar import IST
from core.state import StateStore, SystemStatus
from data.downloader import (TopUpReport, download_end, lake_path, sync_universe_data,
                             top_up_universe_data)

pytestmark = [pytest.mark.phase5, pytest.mark.integration]

DAYS = pd.bdate_range("2026-09-01", "2026-11-27")         # Yahoo's history, to Friday 27 Nov
STORED_TO = pd.Timestamp("2026-11-25")
AFTER = datetime(2026, 11, 27, 17, 0, tzinfo=IST)          # after PRICE_TOP_UP_AFTER
UNIVERSE = pd.DataFrame({"isin": ["I1", "I2"], "ticker": ["AAA.NS", "BBB.NS"],
                         "nse_symbol": ["AAA", "BBB"], "bse_symbol": ["AAAB", ""]})


def history(scale=1.0, days=DAYS):
    close = pd.Series(range(100, 100 + len(days)), index=days, dtype=float) * scale
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Volume": 1000}, index=days)


class Yahoo:
    """Serves `frames[symbol]` cut to [start, end), as Yahoo does; records each call."""

    def __init__(self, frames):
        self.frames, self.calls = frames, []

    def __call__(self, tickers, start, end):
        self.calls.append((list(tickers), start, end))
        out = {}
        for t in tickers:
            if t in self.frames:
                f = self.frames[t]
                f = f[(f.index >= pd.Timestamp(start)) & (f.index < pd.Timestamp(end))]
                if len(f):
                    out[t] = f
        return out


@pytest.fixture
def lake(tmp_path):
    return tmp_path / "lake"


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def stored(lake, ticker, frame, upto=STORED_TO):
    df = frame[frame.index <= upto].rename(columns=str.lower).rename_axis("date").reset_index()
    path = lake_path(ticker, lake)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read(lake, ticker):
    return pd.read_parquet(lake_path(ticker, lake)).set_index("date")


def top_up(yahoo, lake, store, tickers=("AAA.NS",), now=AFTER):
    return top_up_universe_data(list(tickers), now=now, download=yahoo, store=store, lake_dir=lake,
                                universe=UNIVERSE, sleep=lambda s: None)


def everything_stored(lake, frames, **kw):
    for t, f in frames.items():
        stored(lake, t, f, **kw)


def test_top_up_adds_the_new_days_and_keeps_the_history(lake, store):
    frames = {"AAA.NS": history(), config.BENCHMARK_TICKER: history()}
    everything_stored(lake, frames)
    before = read(lake, "AAA.NS")
    yahoo = Yahoo(frames)
    report = top_up(yahoo, lake, store)
    after = read(lake, "AAA.NS")
    assert list(after.index[-2:]) == [pd.Timestamp("2026-11-26"), pd.Timestamp("2026-11-27")]
    pd.testing.assert_frame_equal(after.loc[before.index], before)
    assert report.appended == {"AAA.NS": 2, config.BENCHMARK_TICKER: 2} and report.full == {}
    start = AFTER.date() + timedelta(days=1) - timedelta(days=config.PRICE_TOP_UP_LOOKBACK_DAYS)
    assert {c[1] for c in yahoo.calls} == {start}               # only the recent window is fetched


def test_a_late_bar_inside_the_window_is_added(lake, store):
    """Yahoo's BSE bars can arrive a day late: a missing day in the window is filled in."""
    frames = {"AAA.NS": history(), config.BENCHMARK_TICKER: history()}
    everything_stored(lake, frames, upto=pd.Timestamp("2026-11-27"))
    path = lake_path("AAA.NS", lake)
    df = pd.read_parquet(path)
    df[df["date"] != pd.Timestamp("2026-11-25")].to_parquet(path, index=False)
    report = top_up(Yahoo(frames), lake, store)
    assert pd.Timestamp("2026-11-25") in read(lake, "AAA.NS").index
    assert report.appended == {"AAA.NS": 1}


def test_a_re_adjusted_history_is_downloaded_in_full(lake, store):
    """A dividend or split rescales Yahoo's whole history: appending would mix two scales."""
    everything_stored(lake, {"AAA.NS": history(), config.BENCHMARK_TICKER: history()})
    frames = {"AAA.NS": history(scale=0.98), config.BENCHMARK_TICKER: history()}
    yahoo = Yahoo(frames)
    report = top_up(yahoo, lake, store)
    assert "re-adjusted" in report.full["AAA.NS"]
    after = read(lake, "AAA.NS")
    assert after["close"].iloc[0] == pytest.approx(100 * 0.98)          # the whole history replaced
    assert after.index[-1] == pd.Timestamp("2026-11-27")
    assert any("AAA.NS" in c[0] and c[1] == config.DATA_START for c in yahoo.calls)


def test_tolerance_allows_rounding_but_not_a_real_move(lake, store):
    tiny = 1 + config.PRICE_TOP_UP_TOLERANCE_PCT / 100 / 2
    everything_stored(lake, {"AAA.NS": history(), "BBB.NS": history(), config.BENCHMARK_TICKER: history()})
    frames = {"AAA.NS": history(scale=tiny), "BBB.NS": history(scale=1 + 3 * (tiny - 1)),
              config.BENCHMARK_TICKER: history()}
    report = top_up(Yahoo(frames), lake, store, tickers=("AAA.NS", "BBB.NS"))
    assert report.appended["AAA.NS"] == 2 and "AAA.NS" not in report.full
    assert "BBB.NS" in report.full


def test_a_file_without_overlap_or_a_missing_file_is_downloaded_in_full(lake, store):
    frames = {"AAA.NS": history(), "BBB.NS": history(), config.BENCHMARK_TICKER: history()}
    stored(lake, "AAA.NS", frames["AAA.NS"], upto=pd.Timestamp("2026-10-01"))   # weeks behind
    stored(lake, config.BENCHMARK_TICKER, frames[config.BENCHMARK_TICKER])
    report = top_up(Yahoo(frames), lake, store, tickers=("AAA.NS", "BBB.NS"))
    assert "overlap" in report.full["AAA.NS"] and "no file" in report.full["BBB.NS"]
    for t in ("AAA.NS", "BBB.NS"):
        assert len(read(lake, t)) == len(DAYS)


def test_no_new_data_leaves_the_file_alone(lake, store):
    """A suspended stock: nothing from Yahoo on either exchange. The quality gate, not the
    top-up, decides when its file is too old."""
    everything_stored(lake, {"AAA.NS": history(), config.BENCHMARK_TICKER: history()})
    path = lake_path("AAA.NS", lake)
    before = path.read_bytes()
    report = top_up(Yahoo({config.BENCHMARK_TICKER: history()}), lake, store)
    assert path.read_bytes() == before
    assert report.unchanged == ["AAA.NS"] and "AAA.NS" not in report.full


def test_the_other_exchange_supplies_a_ticker_yahoo_misses(lake, store):
    frames = {"AAAB.BO": history(), config.BENCHMARK_TICKER: history()}
    everything_stored(lake, {"AAA.NS": history(), config.BENCHMARK_TICKER: history()})
    report = top_up(Yahoo(frames), lake, store)
    assert report.appended["AAA.NS"] == 2 and report.retried == {"AAA.NS": "AAAB.BO"}
    assert not lake_path("AAAB.BO", lake).exists()


@pytest.mark.parametrize("hour, minute, last", [(15, 45, "2026-11-26"), (16, 30, "2026-11-27")])
def test_the_days_bar_is_taken_only_after_the_close_settles(lake, store, hour, minute, last):
    """Before PRICE_TOP_UP_AFTER Yahoo's bar for today can still change, so it is left out."""
    frames = {"AAA.NS": history(), config.BENCHMARK_TICKER: history()}
    everything_stored(lake, frames)
    top_up(Yahoo(frames), lake, store, now=AFTER.replace(hour=hour, minute=minute))
    assert read(lake, "AAA.NS").index[-1] == pd.Timestamp(last)


def test_status_is_downloading_during_the_top_up_and_restored(lake, store):
    frames = {"AAA.NS": history(), config.BENCHMARK_TICKER: history()}
    everything_stored(lake, frames)
    store.set_system_status(SystemStatus.RUNNING, detail="threads")
    seen = []

    def yahoo(tickers, start, end):
        seen.append(store.get_system_status()["status"])
        return Yahoo(frames)(tickers, start, end)

    top_up(yahoo, lake, store)
    assert seen and set(seen) == {"DOWNLOADING"}
    status = store.get_system_status()
    assert (status["status"], status["detail"]) == ("RUNNING", "threads")


def test_report_summary():
    report = TopUpReport(requested=3, appended={"A": 1}, unchanged=["B"], full={"C": "no file"})
    assert report.summary() == "requested 3: topped up 1, nothing new 1, downloaded in full 1, failed 0"


@pytest.mark.parametrize("hhmm, end", [("08:00", "2026-11-27"), ("16:29", "2026-11-27"),
                                       ("16:30", "2026-11-28"), ("23:00", "2026-11-28")])
def test_download_end_leaves_out_an_unsettled_day(hhmm, end):
    now = datetime(2026, 11, 27, *map(int, hhmm.split(":")), tzinfo=IST)
    assert download_end(now) == date.fromisoformat(end)


def test_a_full_download_stops_at_the_same_end(lake, store):
    """The weekly refresh must not store a bar the next top-up would see move."""
    yahoo = Yahoo({config.BENCHMARK_TICKER: history()})
    before = download_end(datetime.now(IST))
    sync_universe_data([], True, download=yahoo, store=store, lake_dir=lake, universe=UNIVERSE,
                       sleep=lambda s: None)
    assert yahoo.calls[0][2] in {before, download_end(datetime.now(IST))}
