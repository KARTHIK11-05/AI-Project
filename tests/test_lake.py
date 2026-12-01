"""Task 0.11: the real lake after the full download and quality run (slow, needs the lake)."""
import re
from datetime import date

import pandas as pd
import pytest

import config
from core.state import StateStore
from data.build_universe import read_universe
from data.db import get_ohlcv, lake_tickers

pytestmark = [pytest.mark.slow, pytest.mark.phase0]

COMMITTED_REPORT = config.REPORTS_DIR / "data_quality.txt"
_CHECKED = re.compile(r"^Checked on data up to (\d{4}-\d{2}-\d{2})\.$", re.M)


def _checked_on(path):
    m = _CHECKED.search(path.read_text(encoding="utf-8"))
    return m.group(1) if m else None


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


@pytest.fixture(scope="module")
def report():
    """The report of the gate run that wrote the quarantine table: its "checked on" date is
    the rows' `since`. The running system writes its report to LIVE_QUALITY_REPORT_PATH (D86),
    a run by hand to the committed one; on the same date the later file wins."""
    rows = StateStore().query("SELECT MAX(since) AS since FROM quarantine")
    since = rows[0]["since"] if rows else None
    paths = [p for p in (config.LIVE_QUALITY_REPORT_PATH, COMMITTED_REPORT)
             if p.exists() and _checked_on(p) == since]
    assert paths, f"no quality report checked on {since}: run `python -m data.quality_checker`"
    return max(paths, key=lambda p: p.stat().st_mtime)


def _missing_section(text: str) -> set[str]:
    section = text.split("In the universe but not in the lake", 1)[1].split("\n", 2)[2]
    return {line.strip() for line in section.splitlines() if line.strip() and line != "(none)"}


def test_lake_covers_universe(lake, quarantined, report):
    """Every universe ticker has a lake file or is named in the report as missing; every
    clean file is readable and starts no earlier than DATA_START."""
    universe = set(read_universe()["ticker"])
    missing = _missing_section(report.read_text(encoding="utf-8"))
    assert universe - lake == missing
    today = date.today()
    for ticker in sorted((universe & lake) - quarantined):
        df = get_ohlcv(ticker, None, today, today)
        assert len(df) >= config.QC_MIN_ROWS, ticker
        assert df.index.min() >= pd.Timestamp(config.DATA_START), ticker


def test_every_quarantined_ticker_has_a_reason_in_the_report(quarantined, report):
    text = report.read_text(encoding="utf-8")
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
