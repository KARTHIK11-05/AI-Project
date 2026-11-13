"""Shared test helpers.

- `make_ohlcv`: a seeded synthetic daily OHLCV generator (Task 0.1).
- `synthetic_ohlcv`: the function behind it, importable by non-fixture helpers.

Later tasks add the hand-built trade-rule price paths (1.1), a temporary lake and a fake
Yahoo download function that counts its calls (0.8).
"""
from __future__ import annotations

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


@pytest.fixture
def make_ohlcv():
    """Factory fixture: `make_ohlcv(n=300, seed=7)` returns a synthetic OHLCV frame."""
    return synthetic_ohlcv
