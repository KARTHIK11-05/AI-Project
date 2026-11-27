"""`get_ohlcv`: the only way any module reads prices.

It raises `LookaheadError` when asked for data after the as-of date, before it touches
anything else. In the backtest harness `asof` is the simulated date; in live code it is
today. It reads only the local Parquet lake and never the network: a missing ticker raises
`UnknownTickerError` rather than triggering a download.

The quality gate's results are applied here (D24): a quarantined ticker raises
`QuarantinedTickerError`, and a trimmed ticker (one with bad days in its history) is returned
only from its `usable_from` date onward. `raw=True` skips both, for the quality gate and the price top-up's merge (D86) alone.

The backtest harness wraps each simulated date in `simulated_asof(day)`: inside it, a read
with an as-of after that day raises `LookaheadError` too, so a model that passes its own
later as-of is still stopped (TRD 8.2).

Research reads a frozen copy (D81). After `use_research_lake()` (or inside
`research_lake()`), a read that names no lake or store uses `config.RESEARCH_LAKE_DIR` and
its own quality results in `config.RESEARCH_QUALITY_PATH`, so the weekly refresh of the live
lake cannot change a research result. The switch is process-wide; live code never sets it.

Each lake file is read once and kept in memory, keyed by its modification time, so a
rewritten file is picked up and repeated reads in the harness are cheap. Callers always get
a copy.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd

import config
from core.state import StateStore

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


class LookaheadError(Exception):
    """A read asked for data after the as-of date."""


class UnknownTickerError(LookupError):
    """The ticker has no file in the lake."""


class QuarantinedTickerError(LookupError):
    """The ticker failed the quality gate and is quarantined."""


_cache: dict[Path, tuple[int, pd.DataFrame]] = {}
_simulated: ContextVar[pd.Timestamp | None] = ContextVar("simulated_asof", default=None)
_cache_lock = threading.Lock()
_research = False            # process-wide: reads default to the research snapshot (D81)


def _as_timestamp(d: date | datetime | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(d).tz_localize(None) if pd.Timestamp(d).tz else pd.Timestamp(d)


@contextmanager
def simulated_asof(day: date | datetime | pd.Timestamp):
    """Inside this block no read may use an as-of after `day`. Nested blocks keep the
    earlier date. Used by the harness for every simulated date (TRD 8.2)."""
    ceiling = _as_timestamp(day).normalize()
    outer = _simulated.get()
    token = _simulated.set(ceiling if outer is None else min(outer, ceiling))
    try:
        yield
    finally:
        _simulated.reset(token)


def _lake_file(ticker: str, lake_dir: Path | None) -> Path:
    return Path(lake_dir if lake_dir is not None else config.LAKE_DIR) / f"{ticker}.parquet"


@lru_cache(maxsize=1)
def _default_store() -> StateStore:
    return StateStore()


@lru_cache(maxsize=4)
def _snapshot_store(path: Path) -> StateStore:
    return StateStore(path)


def use_research_lake(on: bool = True) -> None:
    """From now on in this process, reads that name no lake or store use the frozen research
    snapshot and its quality results (D81). Research entry points call it first."""
    global _research
    if on and not Path(config.RESEARCH_LAKE_DIR).is_dir():
        raise UnknownTickerError(f"no research snapshot at {config.RESEARCH_LAKE_DIR}; "
                                 f"freeze one first: python -m data.snapshot freeze")
    _research = on


def research_lake_active() -> bool:
    return _research


@contextmanager
def research_lake():
    """`use_research_lake()` for the block only; the previous setting comes back after."""
    before = _research
    use_research_lake(True)
    try:
        yield
    finally:
        use_research_lake(before)


def _source(lake_dir: Path | None, store: StateStore | None):
    if not _research:
        return lake_dir, store
    return (lake_dir if lake_dir is not None else Path(config.RESEARCH_LAKE_DIR),
            store if store is not None else _snapshot_store(Path(config.RESEARCH_QUALITY_PATH)))


def _load(path: Path) -> pd.DataFrame:
    mtime = path.stat().st_mtime_ns
    with _cache_lock:
        hit = _cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
    df = pd.read_parquet(path)
    df = (df.assign(date=pd.to_datetime(df["date"]))
            .drop_duplicates("date", keep="last")
            .set_index("date")
            .sort_index()[OHLCV_COLUMNS])
    with _cache_lock:
        _cache[path] = (mtime, df)
    return df


def quarantine_reasons(ticker: str, store: StateStore | None = None) -> list[str]:
    store = store or _default_store()
    rows = store.query("SELECT check_failed, detail FROM quarantine WHERE ticker = ? "
                       "ORDER BY check_failed", (ticker,))
    return [f"{r['check_failed']}: {r['detail']}" for r in rows]


def usable_from(ticker: str, store: StateStore | None = None) -> pd.Timestamp | None:
    """First date the quality gate trusts for a trimmed ticker; None if not trimmed."""
    store = store or _default_store()
    rows = store.query("SELECT usable_from FROM data_trims WHERE ticker = ?", (ticker,))
    return pd.Timestamp(rows[0]["usable_from"]) if rows else None


def get_ohlcv(ticker: str, start: date | None, end: date, asof: date, *,
              lake_dir: Path | None = None, store: StateStore | None = None,
              raw: bool = False) -> pd.DataFrame:
    """Daily OHLCV for `ticker` with start <= date <= end, indexed by date.

    Raises LookaheadError if end > asof, UnknownTickerError if the lake has no file, and
    QuarantinedTickerError if the ticker is quarantined. A trimmed ticker starts no earlier
    than its usable_from date. raw=True skips quarantine and trimming (quality gate and price top-up only, D86).
    """
    end_ts, asof_ts = _as_timestamp(end), _as_timestamp(asof)
    if end_ts.normalize() > asof_ts.normalize():
        raise LookaheadError(f"{ticker}: end {end_ts.date()} is after as-of {asof_ts.date()}")
    ceiling = _simulated.get()
    if ceiling is not None and asof_ts.normalize() > ceiling:
        raise LookaheadError(f"{ticker}: as-of {asof_ts.date()} is after the simulated date "
                             f"{ceiling.date()}")
    lake_dir, store = _source(lake_dir, store)
    path = _lake_file(ticker, lake_dir)
    if not path.exists():
        raise UnknownTickerError(f"{ticker} is not in the lake ({path.parent})")
    lo = _as_timestamp(start).normalize() if start is not None else None
    if not raw:
        reasons = quarantine_reasons(ticker, store)
        if reasons:
            raise QuarantinedTickerError(f"{ticker} is quarantined: {'; '.join(reasons)}")
        first_good = usable_from(ticker, store)
        if first_good is not None and (lo is None or lo < first_good):
            lo = first_good
    df = _load(path)
    return df.loc[lo:end_ts.normalize()].copy()


def lake_tickers(lake_dir: Path | None = None) -> list[str]:
    """Every ticker with a file in the lake (the research snapshot when it is active), sorted."""
    lake_dir, _ = _source(lake_dir, None)
    folder = Path(lake_dir if lake_dir is not None else config.LAKE_DIR)
    return sorted(p.name[: -len(".parquet")] for p in folder.glob("*.parquet"))
