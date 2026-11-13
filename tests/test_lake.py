"""Task 0.11: the real lake after the full download and quality run (slow, needs the lake)."""
from datetime import date

import pandas as pd
import pytest

import config
from core.state import StateStore
from data.build_universe import read_universe
from data.db import get_ohlcv, lake_tickers

pytestmark = [pytest.mark.slow, pytest.mark.phase0]

REPORT = config.REPORTS_DIR / "data_quality.txt"


@pytest.fixture(scope="module")
def lake():
    tickers = lake_tickers()
    if not tickers:
        pytest.fail("the lake is empty: run `python -m data.downloader` first")
    return set(tickers)


@pytest.fixture(scope="module")
def quarantined():
    rows = StateStore().query("SELECT DISTINCT ticker FROM quarantine")
    return {r["ticker"] for r in rows}


def _missing_section(text: str) -> set[str]:
    section = text.split("In the universe but not in the lake", 1)[1].split("\n", 2)[2]
    return {line.strip() for line in section.splitlines() if line.strip() and line != "(none)"}


def test_lake_covers_universe(lake, quarantined):
    """Every universe ticker has a lake file or is named in the report as missing; every
    clean file is readable and starts no earlier than DATA_START."""
    universe = set(read_universe()["ticker"])
    assert REPORT.exists(), "run `python -m data.quality_checker` first"
    missing = _missing_section(REPORT.read_text(encoding="utf-8"))
    assert universe - lake == missing
    today = date.today()
    for ticker in sorted((universe & lake) - quarantined):
        df = get_ohlcv(ticker, None, today, today)
        assert len(df) >= config.QC_MIN_ROWS, ticker
        assert df.index.min() >= pd.Timestamp(config.DATA_START), ticker


def test_every_quarantined_ticker_has_a_reason_in_the_report(quarantined):
    text = REPORT.read_text(encoding="utf-8")
    quarantined_lines = text.split("Quarantined tickers", 1)[1].split(
        "In the universe but not in the lake", 1)[0]
    for ticker in quarantined:
        assert f"\n{ticker} " in quarantined_lines, ticker


@pytest.mark.gate
def test_nifty_benchmark_present(lake, quarantined):
    assert config.BENCHMARK_TICKER in lake
    assert config.BENCHMARK_TICKER not in quarantined
    today = date.today()
    nifty = get_ohlcv(config.BENCHMARK_TICKER, None, today, today)
    assert nifty.index.min() <= pd.Timestamp(config.DATA_START) + pd.Timedelta(days=10)
    assert (pd.Timestamp(today) - nifty.index.max()).days <= config.QC_STALE_DAYS
