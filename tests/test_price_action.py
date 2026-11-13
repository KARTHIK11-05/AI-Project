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


# --- Task 1.6: support and resistance zones ---------------------------------------------

# Swing lows near 100 (bar lows 99.8, 100.6, 99.4) and highs far apart (115, 118).
CLUSTER = [110, 100, 115, 100.8, 118, 99.6, 125]


def _cluster_path(pivots=CLUSTER, leg=5):
    return bars_from_closes(zigzag(pivots, leg))


def _low_swings(df):
    return pa.find_swings(df).query("kind == 'low'").reset_index(drop=True)


def test_zone_from_clustered_swings():
    df = _cluster_path()
    zones = pa.find_zones(df)
    assert list(zones.columns) == ["kind", "low", "high", "touches", "known_at", "last_touch_at"]
    assert len(zones) == 1                       # the two highs are 2.6% apart: no zone
    z = zones.iloc[0]
    lows = _low_swings(df)
    assert z["touches"] == 3
    assert z["low"] == pytest.approx(lows["price"].min())
    assert z["high"] == pytest.approx(lows["price"].max())
    assert z["kind"] == "support"                # the last close (125) is above it


def test_zone_not_known_before_swings_confirmed():
    df = _cluster_path()
    second = _low_swings(df)["confirmed_at"].iloc[1]
    day_before = df.index[df.index.get_loc(second) - 1]
    assert pa.find_zones(df, asof=day_before).empty
    zones = pa.find_zones(df, asof=second)
    assert len(zones) == 1
    assert zones["known_at"].iloc[0] == second
    assert zones["touches"].iloc[0] == 2


def test_zone_touch_count():
    df = _cluster_path()
    lows = _low_swings(df)
    third = lows["confirmed_at"].iloc[2]
    before_third = df.index[df.index.get_loc(third) - 1]
    assert pa.find_zones(df, asof=before_third)["touches"].tolist() == [2]
    zone = pa.find_zones(df, asof=third).iloc[0]
    assert zone["touches"] == 3
    assert zone["last_touch_at"] == third
    assert zone["known_at"] == lows["confirmed_at"].iloc[1]


def test_zone_kind_follows_the_close():
    # Lows near 100 then a fall to 90: the zone is above the close, so it is resistance.
    df = _cluster_path([110, 100, 115, 100.8, 118, 99.6, 90])
    assert pa.find_zones(df)["kind"].tolist() == ["resistance"]


def test_far_apart_swings_make_no_zone():
    df = _cluster_path([110, 100, 130, 115, 150, 135, 170])
    assert pa.find_zones(df).empty


def test_zone_truncation_invariance():
    df = synthetic_ohlcv(n=500, seed=21)
    assert not pa.find_zones(df).empty
    assert_asof_invariant(pa.find_zones, df, sample_dates(df))


def test_zone_features_nearest_support_and_resistance():
    df = _cluster_path([110, 100, 115, 100.8, 118, 99.6, 108, 104])
    feats = pa.zone_features(df)
    assert list(feats.columns) == ["support_low", "support_high", "support_touches",
                                   "resistance_low", "resistance_high", "resistance_touches"]
    last = feats.iloc[-1]
    zone = pa.find_zones(df).iloc[0]
    assert last["support_low"] == zone["low"] and last["support_high"] == zone["high"]
    assert last["support_touches"] == 3
    assert np.isnan(last["resistance_low"])
    known = pa.find_zones(df)["known_at"].iloc[0]
    assert feats.loc[: known - pd.Timedelta(days=1), "support_low"].isna().all()


def test_zone_features_truncation_invariance():
    df = synthetic_ohlcv(n=500, seed=21)
    assert_frame_invariant(pa.zone_features, df, sample_dates(df))
