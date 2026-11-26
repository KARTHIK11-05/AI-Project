"""Task 0.9: get_ohlcv is the only read path for prices, and it blocks lookahead."""
import socket
from datetime import date

import pandas as pd
import pytest

import data.downloader as downloader
from conftest import repo_python_files, synthetic_ohlcv
from core.state import StateStore
from data.db import (LookaheadError, QuarantinedTickerError, UnknownTickerError, get_ohlcv,
                     lake_tickers, simulated_asof)

pytestmark = pytest.mark.integration


@pytest.fixture
def lake(tmp_path):
    lake_dir = tmp_path / "lake"
    df = synthetic_ohlcv(n=60, seed=3, start="2024-01-01")
    df = pd.concat([df, df.iloc[[10]]])                         # a duplicate date
    df = df.sample(frac=1.0, random_state=1)                    # and out of order
    for ticker in ("AAA.NS", "BBB.BO"):
        downloader.write_atomic(df.rename_axis("date").reset_index(),
                                downloader.lake_path(ticker, lake_dir))
    return lake_dir


@pytest.fixture
def store(tmp_path):
    return StateStore(tmp_path / "state.sqlite")


@pytest.fixture
def read(lake, store):
    def _read(ticker="AAA.NS", start=None, end=date(2024, 3, 1), asof=date(2024, 3, 1), **kw):
        return get_ohlcv(ticker, start, end, asof, lake_dir=lake, store=store, **kw)
    return _read


def test_raises_when_end_after_asof(read):
    with pytest.raises(LookaheadError):
        read(end=date(2024, 2, 2), asof=date(2024, 2, 1))


def test_lookahead_checked_before_anything_else(read):
    with pytest.raises(LookaheadError):
        read(ticker="NOPE.NS", end=date(2024, 2, 2), asof=date(2024, 2, 1))


def test_accepts_timestamps(read):
    df = read(end=pd.Timestamp("2024-02-01"), asof=pd.Timestamp("2024-02-01 15:30"))
    assert df.index.max() <= pd.Timestamp("2024-02-01")


def test_returns_only_rows_up_to_end(read):
    df = read(start=date(2024, 1, 10), end=date(2024, 2, 1), asof=date(2024, 3, 1))
    assert df.index.min() >= pd.Timestamp("2024-01-10")
    assert df.index.max() <= pd.Timestamp("2024-02-01")
    assert df.index.max() == pd.Timestamp("2024-02-01")


def test_sorted_unique_with_lake_schema(read):
    df = read()
    assert df.index.name == "date"
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 45          # business days from 2024-01-01 to 2024-03-01, deduped


def test_returned_frame_is_a_copy(read):
    df = read()
    df.iloc[0, 0] = -1.0
    assert read().iloc[0, 0] != -1.0


@pytest.mark.phase0
@pytest.mark.gate
def test_reload_no_network(read, monkeypatch, fake_yahoo):
    yahoo = fake_yahoo()
    monkeypatch.setattr(downloader, "yahoo_download", yahoo)

    def no_network(*args, **kwargs):
        raise AssertionError("get_ohlcv opened a network connection")
    monkeypatch.setattr(socket.socket, "connect", no_network)

    first = read()
    second = read()
    pd.testing.assert_frame_equal(first, second)
    assert yahoo.calls == []


def test_unknown_ticker_raises(read):
    with pytest.raises(UnknownTickerError):
        read(ticker="NOPE.NS")


def test_quarantined_ticker_raises_unless_raw(read, store):
    store.replace_quarantine([("BBB.BO", "history", "after trimming: 90 rows", "2026-11-13")])
    with pytest.raises(QuarantinedTickerError, match="history"):
        read(ticker="BBB.BO")
    assert len(read(ticker="BBB.BO", raw=True)) > 0
    assert len(read(ticker="AAA.NS")) > 0


def test_trimmed_ticker_starts_at_usable_from(read, store):
    store.replace_data_trims([("AAA.NS", "2024-02-01", "moves: 1 move", "2026-11-13")])
    df = read()
    assert df.index.min() == pd.Timestamp("2024-02-01")
    earlier = read(start=date(2024, 1, 5))
    assert earlier.index.min() == pd.Timestamp("2024-02-01")       # never before the trim
    later = read(start=date(2024, 2, 15))
    assert later.index.min() == pd.Timestamp("2024-02-15")          # a later start is kept
    assert read(raw=True).index.min() == pd.Timestamp("2024-01-01")  # the gate sees it all


def test_read_ending_before_usable_from_is_empty(read, store):
    store.replace_data_trims([("AAA.NS", "2024-02-01", "moves: 1 move", "2026-11-13")])
    assert read(end=date(2024, 1, 20), asof=date(2024, 1, 20)).empty


def test_cache_sees_a_rewritten_file(read, lake):
    before = read()
    shorter = synthetic_ohlcv(n=20, seed=3, start="2024-01-01").rename_axis("date").reset_index()
    path = downloader.lake_path("AAA.NS", lake)
    downloader.write_atomic(shorter, path)
    import os
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10_000_000))
    assert len(read()) == 20 != len(before)


def test_lake_tickers(lake):
    assert lake_tickers(lake) == ["AAA.NS", "BBB.BO"]


def test_only_db_reads_lake():
    """Only data/db.py reads lake files; only the downloader writes them. The research
    snapshot copies them (D81) and never writes the live lake: it does not use the
    downloader's writer."""
    offenders = []
    for rel, path in repo_python_files(exclude=("tests/",)):
        text = path.read_text(encoding="utf-8")
        touches_lake = "LAKE_DIR" in text or "lake_path(" in text
        if rel in ("config.py", "data/db.py"):
            continue
        if rel == "data/snapshot.py":
            if "write_atomic" in text or "lake_path(" in text or "data.downloader" in text:
                offenders.append(rel)
            continue
        if rel == "data/downloader.py":
            if "read_parquet" in text:
                offenders.append(rel)
        elif touches_lake:
            offenders.append(rel)
    assert offenders == []


def test_simulated_asof_caps_every_read(read):
    """Task 1.16: inside the harness's simulated date no read may use a later as-of, even
    one whose end is within it."""
    with simulated_asof(date(2024, 2, 1)):
        assert read(end=date(2024, 2, 1), asof=date(2024, 2, 1)).index.max() == pd.Timestamp("2024-02-01")
        with pytest.raises(LookaheadError, match="simulated"):
            read(end=date(2024, 1, 15), asof=date(2024, 2, 2))
        with pytest.raises(LookaheadError):
            read(ticker="NOPE.NS", end=date(2024, 2, 2), asof=date(2024, 2, 2))
    assert len(read(end=date(2024, 3, 1), asof=date(2024, 3, 1)))       # lifted on exit


def test_simulated_asof_applies_to_raw_reads(read):
    with simulated_asof(date(2024, 2, 1)), pytest.raises(LookaheadError):
        read(end=date(2024, 2, 2), asof=date(2024, 2, 2), raw=True)


def test_simulated_asof_nested_keeps_the_earlier_date(read):
    with simulated_asof(date(2024, 2, 1)):
        with simulated_asof(date(2024, 2, 20)), pytest.raises(LookaheadError):
            read(end=date(2024, 2, 5), asof=date(2024, 2, 5))
        with simulated_asof(date(2024, 1, 20)), pytest.raises(LookaheadError):
            read(end=date(2024, 1, 25), asof=date(2024, 1, 25))


def test_simulated_asof_lifted_after_an_error(read):
    with pytest.raises(RuntimeError):
        with simulated_asof(date(2024, 2, 1)):
            raise RuntimeError
    assert len(read(end=date(2024, 3, 1), asof=date(2024, 3, 1)))


def test_simulated_asof_ignores_time_of_day(read):
    with simulated_asof(pd.Timestamp("2024-02-01 00:00")):
        assert len(read(end=date(2024, 2, 1), asof=pd.Timestamp("2024-02-01 15:30")))
