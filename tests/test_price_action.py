"""Tasks 1.5-1.7: swings dated at confirmation, support and resistance zones, candle
patterns and trend state (TRD 7.1)."""
import numpy as np
import pandas as pd
import pytest

import config
from conftest import (assert_asof_invariant, assert_frame_invariant, bars_from_closes,
                      sample_dates, synthetic_ohlcv, zigzag)
from features import price_action as pa

K = config.SWING_BARS


# --- Task 1.5: swings ------------------------------------------------------------------

def _peak_at(i: int, n: int = 30) -> pd.DataFrame:
    """Closes that rise to a single peak at bar i and fall after it."""
    closes = [100 + j if j <= i else 100 + i - (j - i) for j in range(n)]
    return bars_from_closes(closes)


def test_swing_confirmation_date():
    """A swing at bar i, with k confirmation bars, first appears at bar i+k."""
    i = 12
    df = _peak_at(i)
    before = pa.find_swings(df.iloc[: i + K])            # data ends at bar i+k-1
    assert not (before["kind"] == "high").any()
    after = pa.find_swings(df.iloc[: i + K + 1])          # data ends at bar i+k
    highs = after[after["kind"] == "high"]
    assert len(highs) == 1
    row = highs.iloc[0]
    assert row["swing_bar"] == df.index[i]
    assert row["confirmed_at"] == df.index[i + K]
    assert row["price"] == df["high"].iloc[i]


def test_every_swing_confirmed_k_bars_after_it_forms():
    df = synthetic_ohlcv(n=400, seed=3)
    swings = pa.find_swings(df)
    assert len(swings) > 20
    pos = {d: n for n, d in enumerate(df.index)}
    gaps = {pos[c] - pos[s] for s, c in zip(swings["swing_bar"], swings["confirmed_at"])}
    assert gaps == {K}
    assert list(swings.columns) == ["kind", "swing_bar", "confirmed_at", "price"]
    assert swings["confirmed_at"].is_monotonic_increasing


def test_swing_high_is_highest_of_its_window():
    df = synthetic_ohlcv(n=300, seed=5)
    for row in pa.find_swings(df).itertuples():
        i = df.index.get_loc(row.swing_bar)
        col = "high" if row.kind == "high" else "low"
        window = df[col].iloc[i - K: i + K + 1]
        assert row.price == (window.max() if row.kind == "high" else window.min())


def test_equal_highs_give_one_swing_at_the_first():
    closes = [100, 101, 102, 103, 105, 105, 103, 102, 101, 100, 99]
    df = bars_from_closes(closes, spread=0.0)
    df.loc[df.index[4:6], "high"] = 106.0
    highs = pa.find_swings(df).query("kind == 'high'")
    assert list(highs["swing_bar"]) == [df.index[4]]


def test_no_swing_in_monotonic_series():
    up = bars_from_closes(np.arange(100, 160, 1.0))
    down = bars_from_closes(np.arange(160, 100, -1.0))
    assert pa.find_swings(up).empty
    assert pa.find_swings(down).empty


def test_too_short_series_has_no_swings():
    assert pa.find_swings(_peak_at(2, n=2 * K)).empty


def test_swing_truncation_invariance():
    df = synthetic_ohlcv(n=400, seed=11)
    assert_asof_invariant(pa.find_swings, df, sample_dates(df))


def test_asof_filters_by_confirmation_not_swing_bar():
    i = 12
    df = _peak_at(i, n=40)
    assert pa.find_swings(df, asof=df.index[i + K - 1]).query("kind == 'high'").empty
    assert len(pa.find_swings(df, asof=df.index[i + K]).query("kind == 'high'")) == 1
