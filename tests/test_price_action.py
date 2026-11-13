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


@pytest.mark.phase1
@pytest.mark.gate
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


# --- Task 1.7: candle patterns and trend state --------------------------------------------

QUIET_BAR = (100.0, 100.5, 99.5, 100.0)           # zero body: no pattern

PATTERN_BARS = {
    "hammer": [(100.0, 100.3, 97.0, 100.2)],
    "shooting_star": [(100.0, 103.0, 99.7, 99.8)],
    "bullish_engulfing": [(101.0, 101.2, 99.8, 100.0), (99.8, 102.2, 99.7, 102.0)],
    "bearish_engulfing": [(100.0, 101.2, 99.8, 101.0), (101.2, 101.3, 98.8, 99.0)],
    "morning_star": [(104.0, 104.2, 99.8, 100.0), (99.5, 99.9, 99.0, 99.6),
                     (99.8, 103.2, 99.7, 103.0)],
    "evening_star": [(100.0, 104.2, 99.8, 104.0), (104.5, 105.0, 104.1, 104.4),
                     (104.2, 104.3, 100.8, 101.0)],
}


def _bars(rows, quiet: int = 5) -> pd.DataFrame:
    rows = [QUIET_BAR] * quiet + list(rows)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                      index=pd.bdate_range("2024-01-01", periods=len(rows), name="date"))
    df["volume"] = 100_000
    return df


def _fired(df) -> set[str]:
    last = pa.candle_patterns(df).iloc[-1]
    return {name for name, flag in last.items() if flag}


def test_pattern_list_fixed_in_config():
    assert set(PATTERN_BARS) == set(config.CANDLE_PATTERNS)
    df = synthetic_ohlcv(n=50)
    assert list(pa.candle_patterns(df).columns) == list(config.CANDLE_PATTERNS)


def test_detects_hammer():
    assert _fired(_bars(PATTERN_BARS["hammer"])) == {"hammer"}


def test_detects_shooting_star():
    assert _fired(_bars(PATTERN_BARS["shooting_star"])) == {"shooting_star"}


def test_detects_bullish_engulfing():
    assert _fired(_bars(PATTERN_BARS["bullish_engulfing"])) == {"bullish_engulfing"}


def test_detects_bearish_engulfing():
    assert _fired(_bars(PATTERN_BARS["bearish_engulfing"])) == {"bearish_engulfing"}


def test_detects_morning_star():
    assert _fired(_bars(PATTERN_BARS["morning_star"])) == {"morning_star"}


def test_detects_evening_star():
    assert _fired(_bars(PATTERN_BARS["evening_star"])) == {"evening_star"}


def test_engulfing_needs_the_whole_body_covered():
    prev, cur = PATTERN_BARS["bullish_engulfing"]
    short = (cur[0], cur[1], cur[2], 100.9)            # closes below the prior open (101)
    assert "bullish_engulfing" not in _fired(_bars([prev, short]))


def test_morning_star_needs_close_past_the_midpoint():
    first, star, third = PATTERN_BARS["morning_star"]
    weak = (99.8, 101.9, 99.7, 101.8)                  # midpoint of the first body is 102
    assert "morning_star" not in _fired(_bars([first, star, weak]))


def test_no_pattern_on_doji_noise():
    rng = np.random.default_rng(config.SEED)
    rows = []
    for _ in range(300):
        mid = 100 + rng.normal(0, 0.2)
        body = rng.uniform(0, 0.02)
        o, c = (mid - body / 2, mid + body / 2) if rng.random() < 0.5 else (mid + body / 2, mid - body / 2)
        rows.append((o, max(o, c) + rng.uniform(0.3, 0.7), min(o, c) - rng.uniform(0.3, 0.7), c))
    flags = pa.candle_patterns(_bars(rows, quiet=0))
    assert int(flags.to_numpy().sum()) == 0


def test_pattern_truncation_invariance():
    df = synthetic_ohlcv(n=300, seed=8)
    assert pa.candle_patterns(df).to_numpy().sum() > 0
    assert_frame_invariant(pa.candle_patterns, df, sample_dates(df))


def _trend_at_end(pivots):
    return pa.trend_state(bars_from_closes(zigzag(pivots))).iloc[-1]


def test_trend_up_requires_higher_highs_and_higher_lows():
    assert _trend_at_end([100, 110, 104, 116, 108, 122, 115]) == "up"
    assert _trend_at_end([100, 110, 104, 116, 100, 122, 95]) == "sideways"   # lower low
    assert _trend_at_end([100, 110, 104, 108, 106, 106.5, 95]) == "sideways"  # lower high


def test_trend_down_requires_lower_highs_and_lower_lows():
    assert _trend_at_end([130, 120, 126, 114, 120, 108, 115]) == "down"


def test_trend_is_sideways_until_two_swings_of_each_kind():
    df = bars_from_closes(zigzag([100, 110, 104, 116, 108, 122, 115]))
    trend = pa.trend_state(df)
    assert set(trend.unique()) <= {"up", "down", "sideways"}
    second_low = pa.find_swings(df).query("kind == 'low'")["confirmed_at"].iloc[1]
    assert (trend.loc[: second_low - pd.Timedelta(days=1)] == "sideways").all()
    assert trend.loc[second_low] == "up"


def test_trend_truncation_invariance():
    df = synthetic_ohlcv(n=400, seed=13)
    assert {"up", "down"} <= set(pa.trend_state(df).unique())
    assert_frame_invariant(pa.trend_state, df, sample_dates(df))


def test_star_needs_a_small_middle_body():
    first, _, third = PATTERN_BARS["morning_star"]
    big_middle = (99.5, 101.5, 99.0, 101.0)          # body 1.5 > 0.3 x the first body (4)
    assert "morning_star" not in _fired(_bars([first, big_middle, third]))
    first, _, third = PATTERN_BARS["evening_star"]
    big_middle = (104.5, 105.0, 102.9, 103.0)
    assert "evening_star" not in _fired(_bars([first, big_middle, third]))


def test_hammer_needs_a_short_upper_wick():
    assert "hammer" not in _fired(_bars([(100.0, 101.0, 97.0, 100.2)]))   # upper 0.8 > body 0.2


# --- Task 1.14: the event trigger, a confirmed support bounce ---------------------------

# Swing lows at 100 and 100.5 (bar lows 99.8 and 100.3) make a support zone; a high at 120
# follows, then a fall to `low_close` and one more bar closing at `last_close`.
def _bounce(low_close: float = 101.0, last_close: float = 102.5) -> pd.DataFrame:
    closes = list(zigzag([110, 100, 115, 100.5, 120, low_close])) + [last_close]
    return bars_from_closes(closes)


def test_support_bounce_fires_on_the_confirming_bar():
    """It fires on the last bar, and also on the day the zone becomes known: the bar after
    the second swing low opened at that low, inside the touch window, and the day the zone
    is confirmed closed bullish above it (a confirmed double bottom). Never before."""
    df = _bounce()
    fired = pa.support_bounce(df)
    assert fired.name == "support_bounce" and fired.dtype == bool
    assert fired.index.equals(df.index)
    known = pa.find_zones(df)["known_at"].iloc[0]
    assert list(fired.index[fired]) == [known, df.index[-1]]
    zone = pa.zone_features(df).iloc[-1]
    assert (zone["support_low"], zone["support_high"]) == (99.8, 100.3)


def test_support_bounce_needs_a_bullish_close_above_the_zone():
    assert not pa.support_bounce(_bounce(last_close=100.9)).iloc[-1]   # close below open
    df = _bounce()
    df.iloc[-1, df.columns.get_loc("open")] = 102.6                   # open above close
    assert not pa.support_bounce(df).iloc[-1]


def test_support_bounce_needs_a_touch_within_tolerance():
    top = 100.3 * (1 + config.ZONE_TOLERANCE_PCT / 100)
    near = _bounce(low_close=top + 0.19)            # bar low top - 0.01: a touch
    far = _bounce(low_close=top + 0.21)             # bar low top + 0.01: no touch
    assert pa.support_bounce(near).iloc[-1]
    assert not pa.support_bounce(far).iloc[-1]


def test_support_bounce_touch_counts_for_trigger_bars_only():
    """The touch may be up to TRIGGER_TOUCH_BARS - 1 bars before the confirming bar."""
    n = config.TRIGGER_TOUCH_BARS
    base = list(zigzag([110, 100, 115, 100.5, 120, 101]))       # last bar touches (low 100.8)
    for extra, expected in [(n - 2, True), (n - 1, False)]:
        df = bars_from_closes(base + [103.0] * extra + [104.0])
        # Flat bars at 103 that stay well above the zone, then a bullish bar 103 -> 104.
        df.iloc[len(base):, :4] = [[103.0, 103.2, 102.8, 103.0]] * extra + [[103.0, 104.2,
                                                                            102.8, 104.0]]
        assert pa.support_bounce(df).iloc[-1] == expected, extra


def test_support_bounce_fails_when_a_close_breaks_the_zone():
    assert not pa.support_bounce(_bounce(low_close=99.7, last_close=101.5)).iloc[-1]


def test_support_bounce_truncation_invariance():
    df = synthetic_ohlcv(n=500, seed=17)
    assert pa.support_bounce(df).any()
    assert_frame_invariant(pa.support_bounce, df, sample_dates(df))


def test_support_bounce_touch_boundary_is_inclusive():
    df = _bounce()
    top = pa.zone_features(df)["support_high"].iloc[-1] * (1 + config.ZONE_TOLERANCE_PCT / 100)
    low = df.columns.get_loc("low")
    df.iloc[-2:, low] = top                                     # touch bar and last bar
    assert pa.support_bounce(df).iloc[-1]
    df.iloc[-2:, low] = np.nextafter(top, np.inf)
    assert not pa.support_bounce(df).iloc[-1]


def test_support_bounce_needs_a_close_above_the_day_before():
    df = _bounce(last_close=100.95)                             # below the touch bar's 101
    df.iloc[-1, :3] = [100.85, 101.15, 100.65]                  # opened lower: bullish body
    assert not pa.support_bounce(df).iloc[-1]


def test_support_bounce_needs_a_close_above_the_zone_top():
    df = _bounce(low_close=99.85, last_close=100.1)             # zone is 99.8 - 100.3
    assert not pa.support_bounce(df).iloc[-1]
    assert pa.support_bounce(_bounce(low_close=99.85, last_close=100.4)).iloc[-1]
