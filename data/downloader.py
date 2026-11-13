"""Downloads daily OHLCV from Yahoo into the Parquet lake, one file per ticker.

- Tickers are fetched in batches of `config.DOWNLOAD_BATCH_SIZE` with `auto_adjust=True`,
  pausing `config.DOWNLOAD_PAUSE_SECONDS` between requests.
- A ticker with no data is retried once on the other exchange: an NSE ticker on its BSE
  symbol (from the universe), a BSE ticker on `.NS`. The file is stored under the universe
  ticker either way, and the report records which symbol supplied it.
- Every file is written to a temporary name and renamed into place, so a failed or
  interrupted download never leaves a partial file. On a full refresh, a ticker that fails
  keeps its previous file.
- Without `full`, tickers that already have a file are skipped, so an interrupted run can be
  restarted. With `full`, every ticker is downloaded again: adjusted prices change after
  every split or bonus, so the lake is refreshed in full rather than appended to (TRD 6).
- `system_status` is DOWNLOADING for the whole run and put back afterwards, even on error.

The Yahoo call is the injectable `download` argument; tests pass a fake.
Run `python -m data.downloader [--full] [TICKER ...]`.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Iterable, Mapping

import pandas as pd

import config
from core.state import StateStore, SystemStatus

LAKE_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]

Download = Callable[[list[str], date, date], Mapping[str, pd.DataFrame]]


@dataclass
class SyncReport:
    requested: int = 0
    downloaded: list[str] = field(default_factory=list)   # written this run (incl. retried)
    retried: dict[str, str] = field(default_factory=dict)  # universe ticker -> symbol used
    failed: dict[str, str] = field(default_factory=dict)   # ticker -> reason
    skipped: list[str] = field(default_factory=list)       # already in the lake (resume)

    def summary(self) -> str:
        return (f"requested {self.requested}: downloaded {len(self.downloaded)} "
                f"(of which {len(self.retried)} on the other exchange), "
                f"skipped {len(self.skipped)}, failed {len(self.failed)}")


def lake_path(ticker: str, lake_dir: Path | None = None) -> Path:
    return Path(lake_dir if lake_dir is not None else config.LAKE_DIR) / f"{ticker}.parquet"


def _swap_suffix(ticker: str) -> str | None:
    if ticker.endswith(".NS"):
        return ticker[:-3] + ".BO"
    if ticker.endswith(".BO"):
        return ticker[:-3] + ".NS"
    return None


def alternate_tickers(universe: pd.DataFrame) -> dict[str, str]:
    """Universe ticker -> the symbol to try on the other exchange."""
    alt = {}
    for row in universe.itertuples(index=False):
        if row.ticker.endswith(".NS") and row.bse_symbol:
            alt[row.ticker] = f"{row.bse_symbol}.BO"
        elif row.ticker.endswith(".BO") and row.nse_symbol:
            alt[row.ticker] = f"{row.nse_symbol}.NS"
        else:
            swapped = _swap_suffix(row.ticker)
            if swapped:
                alt[row.ticker] = swapped
    return alt


def normalise(raw: pd.DataFrame | None) -> pd.DataFrame | None:
    """Yahoo frame -> lake frame (LAKE_COLUMNS), or None when it holds no prices."""
    if raw is None or raw.empty:
        return None
    df = raw.rename(columns=lambda c: str(c).strip().lower())
    if not set(PRICE_COLUMNS + ["volume"]) <= set(df.columns):
        return None
    df = df[PRICE_COLUMNS + ["volume"]].dropna(how="all", subset=PRICE_COLUMNS)
    if df.empty:
        return None
    index = pd.DatetimeIndex(df.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    df.index = index.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if df["volume"].notna().all():
        df["volume"] = df["volume"].round().astype("int64")
    df = df.rename_axis("date").reset_index()
    return df[LAKE_COLUMNS]


def write_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def yahoo_download(tickers: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
    """One Yahoo request for a batch of tickers. Missing tickers are absent from the result."""
    import yfinance as yf

    data = yf.download(tickers, start=start.isoformat(), end=end.isoformat(),
                       auto_adjust=True, group_by="ticker", threads=True, progress=False)
    if data is None or data.empty:
        return {}
    if isinstance(data.columns, pd.MultiIndex):
        present = set(data.columns.get_level_values(0))
        return {t: data[t] for t in tickers if t in present}
    return {tickers[0]: data}


def _batches(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def sync_universe_data(tickers: list[str] | None = None, full: bool = False, *,
                       download: Download | None = None, store: StateStore | None = None,
                       lake_dir: Path | None = None, universe: pd.DataFrame | None = None,
                       start: date | None = None, end: date | None = None,
                       sleep: Callable[[float], None] = time.sleep) -> SyncReport:
    """Downloads `tickers` (default: the whole universe) plus the benchmark into the lake."""
    from data.build_universe import read_universe

    download = download or yahoo_download
    if universe is None and (tickers is None or config.UNIVERSE_PATH.exists()):
        universe = read_universe()
    if tickers is None:
        tickers = universe["ticker"].tolist()
    alt = alternate_tickers(universe) if universe is not None else {}
    start = start or config.DATA_START
    end = end or date.today() + timedelta(days=1)          # Yahoo's end date is exclusive

    report = SyncReport()
    wanted = list(dict.fromkeys([*tickers, config.BENCHMARK_TICKER]))
    report.requested = len(wanted)
    todo = []
    for ticker in wanted:
        if not full and lake_path(ticker, lake_dir).exists():
            report.skipped.append(ticker)
        else:
            todo.append(ticker)

    store = store or StateStore()
    previous = store.get_system_status()
    store.set_system_status(SystemStatus.DOWNLOADING, detail=f"{len(todo)} tickers")
    requests_made = 0

    def fetch(symbols: list[str]) -> Mapping[str, pd.DataFrame]:
        nonlocal requests_made
        if requests_made:
            sleep(config.DOWNLOAD_PAUSE_SECONDS)
        requests_made += 1
        return download(symbols, start, end)

    def store_frame(ticker: str, raw: pd.DataFrame | None) -> bool:
        df = normalise(raw)
        if df is None:
            return False
        write_atomic(df, lake_path(ticker, lake_dir))
        return True

    try:
        first_miss = []
        for batch in _batches(todo, config.DOWNLOAD_BATCH_SIZE):
            frames = fetch(batch)
            for ticker in batch:
                if store_frame(ticker, frames.get(ticker)):
                    report.downloaded.append(ticker)
                else:
                    first_miss.append(ticker)

        retries = {}
        for ticker in first_miss:
            other = alt.get(ticker) or _swap_suffix(ticker)
            if other:
                retries[ticker] = other
            else:
                report.failed[ticker] = f"no data for {ticker}; no other exchange to try"
        retry_items = list(retries.items())
        for batch in _batches([t for t, _ in retry_items], config.DOWNLOAD_BATCH_SIZE):
            frames = fetch([retries[t] for t in batch])
            for ticker in batch:
                other = retries[ticker]
                if store_frame(ticker, frames.get(other)):
                    report.downloaded.append(ticker)
                    report.retried[ticker] = other
                else:
                    report.failed[ticker] = f"no data for {ticker} or {other}"
    finally:
        if previous is not None:
            store.set_system_status(previous["status"], detail=previous["detail"])
        else:
            store.set_system_status(SystemStatus.SHUTDOWN,
                                    detail="download finished; system not running")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m data.downloader")
    parser.add_argument("--full", action="store_true", help="re-download every ticker")
    parser.add_argument("tickers", nargs="*", help="default: the whole universe")
    args = parser.parse_args(argv)
    report = sync_universe_data(args.tickers or None, args.full)
    print(report.summary())
    for ticker, reason in sorted(report.failed.items()):
        print(f"  failed {ticker}: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
