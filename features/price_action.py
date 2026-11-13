"""Price-action features (TRD 7.1): swings, support and resistance zones, candle patterns
and trend state.

Every feature is dated when it becomes known, never when it formed. A swing high at bar i
needs the `SWING_BARS` bars after it, so it is known only at the close of bar i + k; using
the swing bar as the date is the most common hidden lookahead in price-action code.

Two shapes of public function (see `features.FEATURE_FUNCTIONS`):
- list functions (`find_swings`, `find_zones`) return what is known at the end of the
  data; their `asof` argument filters the full-series result to what was known at that date.
- frame functions (`candle_patterns`, `trend_state`, `zone_features`) return one row per
  date, and each row uses only the data up to that date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import config

SWING_COLUMNS = ["kind", "swing_bar", "confirmed_at", "price"]


def _upto(frame: pd.DataFrame, column: str, asof) -> pd.DataFrame:
    if asof is None:
        return frame
    return frame[frame[column] <= pd.Timestamp(asof)].reset_index(drop=True)


def find_swings(ohlcv: pd.DataFrame, asof=None, bars: int | None = None) -> pd.DataFrame:
    """Swing highs and lows, one row each: kind ("high" or "low"), swing_bar, confirmed_at
    and price.

    A swing high at bar i has a high above each of the k bars before it and at least as high
    as each of the k bars after it, so a flat double top gives one swing, at its first bar.
    Swing lows mirror this. `confirmed_at` is bar i + k: the first close at which the swing
    is known. Rows are sorted by confirmed_at, highs before lows on the same date.
    """
    k = config.SWING_BARS if bars is None else bars
    n = len(ohlcv)
    rows = []
    if n >= 2 * k + 1:
        for kind, col, sign in (("high", "high", 1.0), ("low", "low", -1.0)):
            v = sign * ohlcv[col].to_numpy(dtype=float)    # lows are found as highs of -low
            windows = sliding_window_view(v, k)             # windows[j] = v[j : j + k]
            centre = v[k: n - k]
            left = windows[: n - 2 * k].max(axis=1)         # v[i-k : i]
            right = windows[k + 1: n - k + 1].max(axis=1)   # v[i+1 : i+k+1]
            for i in np.flatnonzero((centre > left) & (centre >= right)) + k:
                rows.append((kind, ohlcv.index[i], ohlcv.index[i + k], sign * v[i]))
    swings = pd.DataFrame(rows, columns=SWING_COLUMNS)
    swings["swing_bar"] = pd.to_datetime(swings["swing_bar"])
    swings["confirmed_at"] = pd.to_datetime(swings["confirmed_at"])
    swings["price"] = swings["price"].astype(float)
    swings = swings.sort_values(["confirmed_at", "kind"], kind="stable").reset_index(drop=True)
    return _upto(swings, "confirmed_at", asof)
