"""Task 0.8: batched Yahoo download into the Parquet lake."""
from datetime import date

import pandas as pd
import pytest

import config
from core.state import StateStore, SystemStatus
from data.downloader import SyncReport, alternate_tickers, lake_path, sync_universe_data

pytestmark = pytest.mark.integration

UNIVERSE = pd.DataFrame({
    "isin": ["INE000000101", "INE000000201", "INE000000301"],
    "ticker": ["AAA.NS", "BBB.NS", "CCC.BO"],
    "nse_symbol": ["AAA", "BBB", ""],
    "bse_symbol": ["AAABSE", "", "CCC"],
})


@pytest.fixture
def store(tmp_path):
    return StateStore(tmp_path / "state.sqlite")


@pytest.fixture
def run(tmp_path, store):
    lake = tmp_path / "lake"

    def _run(download, tickers=None, full=False, universe=UNIVERSE):
        return sync_universe_data(tickers, full, download=download, store=store,
                                  lake_dir=lake, universe=universe, sleep=lambda s: None)
    _run.lake = lake
    return _run


def test_batches_of_200(run, fake_yahoo):
    tickers = [f"T{i:03d}.NS" for i in range(449)]          # plus the benchmark = 450
    yahoo = fake_yahoo()
    run(yahoo, tickers)
    assert [len(c) for c in yahoo.calls] == [200, 200, 50]
    assert config.DOWNLOAD_BATCH_SIZE == 200


def test_benchmark_always_downloaded(run, fake_yahoo):
    yahoo = fake_yahoo()
    run(yahoo, ["AAA.NS"])
    assert config.BENCHMARK_TICKER == "^NSEI"
    assert "^NSEI" in yahoo.tickers_requested
    assert lake_path(config.BENCHMARK_TICKER, run.lake).exists()


def test_alternate_tickers_from_universe():
    alt = alternate_tickers(UNIVERSE)
    assert alt["AAA.NS"] == "AAABSE.BO"     # BSE symbol differs from the NSE one
    assert alt["BBB.NS"] == "BBB.BO"        # no BSE listing known: plain suffix swap
    assert alt["CCC.BO"] == "CCC.NS"


def test_failed_ticker_retried_on_other_suffix(run, fake_yahoo):
    yahoo = fake_yahoo(missing={"AAA.NS"})
    report = run(yahoo, ["AAA.NS", "BBB.NS"])
    assert report.retried == {"AAA.NS": "AAABSE.BO"}
    assert yahoo.calls[-1] == ["AAABSE.BO"]
    assert lake_path("AAA.NS", run.lake).exists()          # stored under the universe ticker
    assert not lake_path("AAABSE.BO", run.lake).exists()


def test_failed_on_both_suffixes_is_reported_and_leaves_no_file(run, fake_yahoo):
    report = run(fake_yahoo(missing={"AAA.NS", "AAABSE.BO"}), ["AAA.NS"])
    assert set(report.failed) == {"AAA.NS"}
    assert "AAABSE.BO" in report.failed["AAA.NS"]
    assert not lake_path("AAA.NS", run.lake).exists()
    assert not list(run.lake.glob("*.tmp"))


def test_writes_one_parquet_per_ticker_with_schema(run, fake_yahoo):
    run(fake_yahoo(n=120), ["AAA.NS", "BBB.NS"])
    files = sorted(p.name for p in run.lake.glob("*.parquet"))
    assert files == ["AAA.NS.parquet", "BBB.NS.parquet", "^NSEI.parquet"]
    df = pd.read_parquet(lake_path("AAA.NS", run.lake))
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert str(df["volume"].dtype) == "int64"
    assert pd.api.types.is_datetime64_dtype(df["date"]) and df["date"].is_monotonic_increasing
    assert len(df) == 120


def test_rows_with_no_prices_are_dropped(run, tmp_path):
    def download(tickers, start, end):
        idx = pd.bdate_range("2024-01-01", periods=4)
        frame = pd.DataFrame({"Open": [1, None, 1, 1.0], "High": [2, None, 2, 2.0],
                              "Low": [0.5, None, 0.5, 0.5], "Close": [1.5, None, 1.5, 1.5],
                              "Volume": [10, None, 10, 10.0]}, index=idx)
        return {t: frame for t in tickers}
    run(download, ["AAA.NS"])
    assert len(pd.read_parquet(lake_path("AAA.NS", run.lake))) == 3


def test_resume_skips_completed_tickers(run, fake_yahoo):
    run(fake_yahoo(), ["AAA.NS"])
    yahoo = fake_yahoo()
    report = run(yahoo, ["AAA.NS", "BBB.NS"])
    assert yahoo.tickers_requested == ["BBB.NS"]            # AAA and the benchmark exist
    assert sorted(report.skipped) == ["AAA.NS", "^NSEI"]


def test_full_refresh_downloads_everything_and_keeps_old_file_on_failure(run, fake_yahoo):
    run(fake_yahoo(n=100), ["AAA.NS", "BBB.NS"])
    report = run(fake_yahoo(n=150, missing={"BBB.NS", "BBB.BO"}), ["AAA.NS", "BBB.NS"],
                 full=True)
    assert len(pd.read_parquet(lake_path("AAA.NS", run.lake))) == 150
    assert len(pd.read_parquet(lake_path("BBB.NS", run.lake))) == 100   # old copy kept
    assert "BBB.NS" in report.failed


def test_sets_downloading_status_then_restores(run, store, fake_yahoo):
    store.set_system_status(SystemStatus.RUNNING)
    seen = []
    yahoo = fake_yahoo()

    def download(tickers, start, end):
        seen.append(store.get_system_status()["status"])
        return yahoo(tickers, start, end)

    run(download, ["AAA.NS"])
    assert seen and set(seen) == {"DOWNLOADING"}
    assert store.get_system_status()["status"] == "RUNNING"


def test_status_restored_even_when_download_crashes(run, store):
    store.set_system_status(SystemStatus.MAINTENANCE)

    def broken(tickers, start, end):
        raise ConnectionError("network down")

    with pytest.raises(ConnectionError):
        run(broken, ["AAA.NS"])
    assert store.get_system_status()["status"] == "MAINTENANCE"


def test_no_previous_status_ends_as_shutdown(run, store, fake_yahoo):
    run(fake_yahoo(), ["AAA.NS"])
    assert store.get_system_status()["status"] == "SHUTDOWN"


def test_sync_report_counts(run, fake_yahoo):
    run(fake_yahoo(), ["AAA.NS"])
    report = run(fake_yahoo(missing={"BBB.NS", "BBB.BO", "CCC.BO"}),
                 ["AAA.NS", "BBB.NS", "CCC.BO"])
    assert isinstance(report, SyncReport)
    assert report.requested == 4
    assert sorted(report.skipped) == ["AAA.NS", "^NSEI"]
    assert report.downloaded == ["CCC.BO"]
    assert report.retried == {"CCC.BO": "CCC.NS"}
    assert list(report.failed) == ["BBB.NS"]
    assert report.requested == (len(report.skipped) + len(report.downloaded)
                                + len(report.failed))
    assert "downloaded 1" in report.summary()


def test_tickers_default_to_universe(run, fake_yahoo):
    yahoo = fake_yahoo()
    run(yahoo, None)
    assert sorted(yahoo.tickers_requested) == ["AAA.NS", "BBB.NS", "CCC.BO", "^NSEI"]


@pytest.mark.network
@pytest.mark.phase0
def test_real_yahoo_three_tickers(tmp_path):
    from data.downloader import yahoo_download
    frames = yahoo_download(["RELIANCE.NS", "TCS.NS", "^NSEI"], date(2024, 1, 1),
                            date(2024, 2, 1))
    assert set(frames) == {"RELIANCE.NS", "TCS.NS", "^NSEI"}
    for df in frames.values():
        assert {"Open", "High", "Low", "Close", "Volume"} <= set(df.columns)
        assert 15 <= len(df.dropna(how="all")) <= 25
