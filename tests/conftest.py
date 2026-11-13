"""Shared test helpers.

- `make_ohlcv`: a seeded synthetic daily OHLCV generator (Task 0.1).
- `synthetic_ohlcv`: the function behind it, importable by non-fixture helpers.

Later tasks add the hand-built trade-rule price paths (1.1), a temporary lake and a fake
Yahoo download function that counts its calls (0.8).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pytest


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


@pytest.fixture
def make_ohlcv():
    """Factory fixture: `make_ohlcv(n=300, seed=7)` returns a synthetic OHLCV frame."""
    return synthetic_ohlcv
