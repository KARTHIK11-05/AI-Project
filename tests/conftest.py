"""Shared test helpers.

- `make_ohlcv`: a seeded synthetic daily OHLCV generator (Task 0.1).
- `synthetic_ohlcv`: the function behind it, importable by non-fixture helpers.
- `fake_yahoo`: a stand-in for the Yahoo download function that counts its calls (0.8).
- `repo_python_files`: the project's .py files, for source-scan tests.

Task 1.1 adds the hand-built trade-rule price paths; 1.13 adds `FakeReader`, a stand-in
for `data.db.get_ohlcv`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pytest

from data.db import QuarantinedTickerError, UnknownTickerError


def synthetic_ohlcv(n: int = 500, seed: int = 0, start: str = "2015-01-01",
                    start_price: float = 100.0, drift: float = 0.0003,
                    vol: float = 0.018, base_volume: int = 200_000) -> pd.DataFrame:
    """Geometric random walk on weekdays, with OHLC bars consistent with each other.

    The same arguments always give the same frame. Columns follow the lake schema:
    a DatetimeIndex named `date` and open, high, low, close, volume.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n, name="date")
    log_ret = rng.normal(drift, vol, n)
    close = start_price * np.exp(np.cumsum(log_ret))
    prev_close = np.concatenate([[start_price], close[:-1]])
    open_ = prev_close * np.exp(rng.normal(0.0, vol / 3, n))
    body_hi = np.maximum(open_, close)
    body_lo = np.minimum(open_, close)
    high = body_hi * (1 + np.abs(rng.normal(0.0, vol / 2, n)))
    low = body_lo * (1 - np.abs(rng.normal(0.0, vol / 2, n)))
    volume = (base_volume * np.exp(rng.normal(0.0, 0.4, n))).astype(np.int64) + 1
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


ROOT = Path(__file__).resolve().parents[1]
_NOT_SOURCE = {".venv", ".git", "__pycache__", "lake"}


def repo_python_files(exclude: tuple[str, ...] = ()) -> Iterator[tuple[str, Path]]:
    """(repo-relative posix path, Path) for every project .py file, skipping .venv and .git.

    Used by the source-scan tests. Directories are pruned while walking, so the scan does
    not descend into the virtual environment.
    """
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in _NOT_SOURCE)
        for name in sorted(filenames):
            if name.endswith(".py"):
                path = Path(dirpath) / name
                rel = path.relative_to(ROOT).as_posix()
                if not rel.startswith(exclude):
                    yield rel, path


@pytest.fixture(autouse=True)
def _restore_research_switch():
    """A test that runs a research command leaves the process reading the live lake again."""
    from data import db
    before = db.research_lake_active()
    yield
    db._research = before


@pytest.fixture
def stub_snapshot(monkeypatch):
    """For command tests: the research switch and the snapshot manifest as stand-ins (D81).
    Returns the list of switch calls."""
    from data import db, snapshot
    calls = []
    monkeypatch.setattr(db, "use_research_lake", lambda on=True: calls.append(on))
    monkeypatch.setattr(snapshot, "read_manifest", lambda target=None: {"asof": "2026-11-25"})
    return calls


@pytest.fixture
def research_lake():
    """For this test, reads that name no lake go to the frozen research snapshot (D81), as
    the research commands do; a test that rebuilds a saved result uses it."""
    from data import db
    with db.research_lake():
        yield


@pytest.fixture
def make_ohlcv():
    """Factory fixture: `make_ohlcv(n=300, seed=7)` returns a synthetic OHLCV frame."""
    return synthetic_ohlcv


def build_trade_path(after: list[tuple[float, float, float, float]], *, atr_pct: float = 4.5,
                     warmup: int = 20, price: float = 100.0,
                     start: str = "2024-01-01") -> tuple[pd.DataFrame, pd.Timestamp]:
    """A hand-built path for trade-rule tests (Task 1.1).

    `warmup` flat bars plus the signal bar, each with a true range of exactly `atr_pct`% of
    `price` (so ATR = atr_pct at the signal), followed by `after` bars given as
    (open, high, low, close). Returns the frame and the signal date.
    """
    half = price * atr_pct / 200
    rows = [(price, price + half, price - half, price)] * (warmup + 1) + list(after)
    index = pd.bdate_range(start, periods=len(rows), name="date")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index)
    df["volume"] = 100_000
    return df, index[warmup]


QUIET = (100.0, 100.5, 99.5, 100.0)      # a bar that touches neither stop nor target


@pytest.fixture
def trade_path():
    return build_trade_path


# --- Feature lookahead checks (Tasks 1.5-1.11) -----------------------------------------
# Two shapes of feature function exist. A "frame" function returns one row per input date;
# its rows up to t must not change when the data after t is removed. An "asof" function
# returns a list (swings, zones, gaps...) known at the end of the data, and takes an `asof`
# date that filters the full-series result; run on data ending at t it must give exactly
# what the full series gives with asof=t.

def assert_frame_invariant(func, ohlcv: pd.DataFrame, dates) -> None:
    full = func(ohlcv)
    full = full.to_frame() if isinstance(full, pd.Series) else full
    for t in dates:
        part = func(ohlcv.loc[:t])
        part = part.to_frame() if isinstance(part, pd.Series) else part
        pd.testing.assert_frame_equal(part, full.loc[:t], check_exact=False, rtol=1e-9,
                                      obj=f"{getattr(func, '__name__', func)} at {t.date()}")


def assert_asof_invariant(func, ohlcv: pd.DataFrame, dates) -> None:
    for t in dates:
        pd.testing.assert_frame_equal(func(ohlcv.loc[:t]), func(ohlcv, asof=t),
                                      check_exact=False, rtol=1e-9,
                                      obj=f"{getattr(func, '__name__', func)} at {t.date()}")


def sample_dates(ohlcv: pd.DataFrame, n: int = 8, skip: int = 30) -> list[pd.Timestamp]:
    """n evenly spaced dates after the first `skip` rows, always including the last one."""
    idx = np.linspace(skip, len(ohlcv) - 1, n).astype(int)
    return [ohlcv.index[i] for i in sorted(set(idx))]


def bars_from_closes(closes, *, spread: float = 0.2, start: str = "2024-01-01",
                     volume: int = 100_000) -> pd.DataFrame:
    """Bars whose open is the previous close and whose high and low sit `spread` outside
    the body, for hand-built price-action paths."""
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    df = pd.DataFrame({"open": opens,
                       "high": np.maximum(opens, closes) + spread,
                       "low": np.minimum(opens, closes) - spread,
                       "close": closes},
                      index=pd.bdate_range(start, periods=len(closes), name="date"))
    df["volume"] = volume
    return df


def zigzag(pivots, leg: int = 5) -> np.ndarray:
    """Closes that move in straight lines between the pivot prices, `leg` bars per leg."""
    out = [pivots[0]]
    for a, b in zip(pivots[:-1], pivots[1:]):
        out.extend(np.linspace(a, b, leg + 1)[1:])
    return np.array(out)


class FakeReader:
    """Stands in for `data.db.get_ohlcv`: serves frames by ticker and refuses reads past
    asof, like the real reader."""

    def __init__(self, frames: dict, quarantined=()):
        self.frames, self.quarantined = frames, set(quarantined)
        self.calls = []

    def __call__(self, ticker, start, end, asof):
        self.calls.append((ticker, end, asof))
        assert pd.Timestamp(end) <= pd.Timestamp(asof)
        if ticker in self.quarantined:
            raise QuarantinedTickerError(ticker)
        if ticker not in self.frames:
            raise UnknownTickerError(ticker)
        return self.frames[ticker].loc[:pd.Timestamp(end)].copy()


class FakeYahoo:
    """Stands in for `data.downloader.yahoo_download`: same signature, no network.

    Returns Yahoo-shaped frames (columns Open, High, Low, Close, Volume) for every ticker
    except those in `missing`, and records every call so tests can count them.
    """

    def __init__(self, missing: set[str] | None = None, n: int = 300) -> None:
        self.missing = set(missing or ())
        self.n = n
        self.calls: list[list[str]] = []

    def __call__(self, tickers, start, end):
        self.calls.append(list(tickers))
        out = {}
        for i, ticker in enumerate(tickers):
            if ticker in self.missing:
                continue
            df = synthetic_ohlcv(n=self.n, seed=sum(map(ord, ticker)))
            out[ticker] = df.rename(columns=str.capitalize)
        return out

    @property
    def tickers_requested(self) -> list[str]:
        return [t for call in self.calls for t in call]


@pytest.fixture
def fake_yahoo():
    return FakeYahoo
