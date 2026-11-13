"""Task 0.10: five data checks per ticker, a quarantine table and a saved report."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

import config
import data.downloader as downloader
from conftest import synthetic_ohlcv
from core.state import StateStore
from data.quality_checker import QualityReport, assess_ticker, check_ticker, run_quality_gate

ASOF = date(2026, 11, 13)


def clean(n: int = 400) -> pd.DataFrame:
    """A healthy series ending on the as-of date."""
    df = synthetic_ohlcv(n=n, seed=11, start="2025-06-01")
    df.index = pd.bdate_range(end=ASOF, periods=n, name="date")
    return df


def checks_failed(df):
    return [name for name, _detail in check_ticker(df, ASOF)]


def test_clean_ticker_passes():
    assert check_ticker(clean(), ASOF) == []


def test_flags_short_history():
    assert checks_failed(clean(n=config.QC_MIN_ROWS - 1)) == ["history"]


def test_flags_stale_history():
    df = clean()
    df = df[df.index <= pd.Timestamp(ASOF) - pd.Timedelta(days=config.QC_STALE_DAYS + 1)]
    failed = check_ticker(df, ASOF)
    assert [c for c, _ in failed] == ["history"] and "last row" in failed[0][1]


def test_flags_nulls():
    df = clean()
    df.iloc[5, df.columns.get_loc("close")] = np.nan
    assert checks_failed(df) == ["nulls"]


def test_flags_gap_over_7_days():
    df = clean()
    cut = df.index[100]
    df = df[(df.index < cut) | (df.index > cut + pd.Timedelta(days=9))]
    failed = check_ticker(df, ASOF)
    assert [c for c, _ in failed] == ["gaps"]
    assert "days" in failed[0][1]


def test_gap_of_exactly_7_days_passes():
    df = clean()
    cut = df.index[100]                                   # a Monday-to-Monday week
    df = df[(df.index <= cut) | (df.index >= cut + pd.Timedelta(days=7))]
    assert "gaps" not in checks_failed(df)


def test_flags_high_below_low():
    df = clean()
    i = 50
    df.iloc[i, df.columns.get_loc("high")] = df["low"].iloc[i] * 0.9
    assert checks_failed(df) == ["ohlc"]


def test_flags_non_positive_price():
    df = clean()
    df.iloc[60, df.columns.get_loc("low")] = 0.0
    assert checks_failed(df) == ["ohlc"]


def test_small_rounding_outside_bar_tolerated():
    df = clean()
    i = 70
    df.iloc[i, df.columns.get_loc("open")] = df["high"].iloc[i] * 1.001   # 0.1% above high
    assert "ohlc" not in checks_failed(df)


def test_flags_move_over_50pct():
    df = clean()
    df.iloc[200:] = df.iloc[200:] * [2.1, 2.1, 2.1, 2.1, 1]               # unadjusted split
    df["volume"] = df["volume"].astype("int64")
    assert checks_failed(df) == ["moves"]


def test_several_failures_reported_together():
    df = clean(n=config.QC_MIN_ROWS - 10)
    df.iloc[3, df.columns.get_loc("open")] = np.nan
    assert checks_failed(df) == ["history", "nulls"]


# -- trimming (D24): use a ticker from the day after its last bad day -------------------------
def test_clean_series_is_not_trimmed():
    a = assess_ticker(clean(), ASOF)
    assert a.usable_from is None and a.trims == [] and a.quarantine == []


def test_trims_after_last_bad_day():
    df = clean()
    df.iloc[10, df.columns.get_loc("high")] = df["low"].iloc[10] * 0.9       # ohlc
    df.iloc[40:, :4] = df.iloc[40:, :4] * 3                                  # moves at row 40
    a = assess_ticker(df, ASOF)
    assert a.usable_from == df.index[41].date()                              # day after row 40
    assert [c for c, _ in a.trims] == ["ohlc", "moves"]
    assert a.quarantine == []


def test_gap_trims_from_the_row_after_the_gap():
    df = clean()
    cut = df.index[100]
    df = df[(df.index < cut) | (df.index > cut + pd.Timedelta(days=9))]
    a = assess_ticker(df, ASOF)
    first_after_gap = df.index[df.index > cut][0]
    assert a.usable_from == df.index[df.index > first_after_gap][0].date()
    assert a.quarantine == []


def test_trim_leaving_short_history_quarantines():
    df = clean()
    i = len(df) - config.QC_MIN_ROWS                       # leaves QC_MIN_ROWS - 1 rows after
    df.iloc[i, df.columns.get_loc("low")] = 0.0
    a = assess_ticker(df, ASOF)
    assert [c for c, _ in a.quarantine] == ["history"]
    assert "after" in a.quarantine[0][1] and str(a.usable_from) in a.quarantine[0][1]


def test_bad_last_row_leaves_nothing():
    df = clean()
    df.iloc[-1, df.columns.get_loc("close")] = np.nan
    a = assess_ticker(df, ASOF)
    assert [c for c, _ in a.quarantine] == ["history"]


def test_short_or_stale_series_quarantined_without_trims():
    a = assess_ticker(clean(n=config.QC_MIN_ROWS - 1), ASOF)
    assert a.trims == [] and [c for c, _ in a.quarantine] == ["history"]


# -- the gate over a whole lake --------------------------------------------------------------
@pytest.fixture
def gate(tmp_path):
    lake = tmp_path / "lake"
    store = StateStore(tmp_path / "state.sqlite")
    good, early, late = clean(), clean(), clean()
    early.iloc[10, early.columns.get_loc("volume")] = -1            # trimmed, still usable
    early.iloc[20, early.columns.get_loc("close")] = np.nan
    late.iloc[300, late.columns.get_loc("close")] = np.nan          # only 99 rows left
    for ticker, df in (("GOOD.NS", good), ("EARLY.BO", early), ("LATE.NS", late),
                       (config.BENCHMARK_TICKER, good)):
        downloader.write_atomic(df.rename_axis("date").reset_index(),
                                downloader.lake_path(ticker, lake))
    universe = pd.DataFrame({"ticker": ["EARLY.BO", "GOOD.NS", "GONE.NS", "LATE.NS"],
                             "as_of": ["2026-11-13"] * 4})

    def run(path=None):
        return run_quality_gate(asof=ASOF, lake_dir=lake, store=store, universe=universe,
                                report_path=path or tmp_path / "data_quality.txt")
    run.store = store
    return run


@pytest.mark.integration
def test_quarantine_row_has_reason(gate):
    report = gate()
    assert isinstance(report, QualityReport)
    rows = gate.store.query("SELECT * FROM quarantine ORDER BY check_failed")
    assert [(r["ticker"], r["check_failed"]) for r in rows] == [("LATE.NS", "history")]
    assert all(r["detail"] and r["since"] == "2026-11-13" for r in rows)
    trims = gate.store.query("SELECT * FROM data_trims ORDER BY ticker")
    assert [t["ticker"] for t in trims] == ["EARLY.BO", "LATE.NS"]
    assert "nulls" in trims[0]["reasons"] and "ohlc" in trims[0]["reasons"]
    assert report.checked == 4 and report.clean == 2
    assert sorted(report.trimmed) == ["EARLY.BO"] and sorted(report.quarantined) == ["LATE.NS"]
    assert report.missing == ["GONE.NS"]


@pytest.mark.integration
def test_rerun_clears_fixed_tickers(gate, tmp_path):
    gate()
    import os
    for ticker in ("EARLY.BO", "LATE.NS"):
        p = downloader.lake_path(ticker, tmp_path / "lake")
        downloader.write_atomic(clean().rename_axis("date").reset_index(), p)
        os.utime(p, ns=(p.stat().st_atime_ns, p.stat().st_mtime_ns + 10_000_000))
    gate()
    assert gate.store.query("SELECT * FROM quarantine") == []
    assert gate.store.query("SELECT * FROM data_trims") == []


@pytest.mark.integration
def test_report_is_deterministic(gate, tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    gate(a)
    gate(b)
    assert a.read_bytes() == b.read_bytes()
    text = a.read_text(encoding="utf-8")
    assert "Universe as of 2026-11-13" in text
    assert "delisted companies excluded" in text
    assert "LATE.NS" in text and "EARLY.BO" in text and "GONE.NS" in text
    assert "Used from a later date" in text
