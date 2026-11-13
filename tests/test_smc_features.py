"""Tasks 1.8-1.9: SMC/ICT features, dated at confirmation (TRD 7.1). They only confirm or
downgrade an existing event; nothing here produces events."""
import numpy as np
import pandas as pd
import pytest

import config
from conftest import (assert_asof_invariant, assert_frame_invariant, bars_from_closes,
                      sample_dates, synthetic_ohlcv, zigzag)
from features import smc_features as smc
from features.price_action import find_swings

QUIET_BAR = (100.0, 100.5, 99.5, 100.0)


def _bars(rows, quiet: int = 20) -> pd.DataFrame:
    rows = [QUIET_BAR] * quiet + list(rows)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                      index=pd.bdate_range("2024-01-01", periods=len(rows), name="date"))
    df["volume"] = 100_000
    return df


# --- Task 1.8: fair value gaps -----------------------------------------------------------

# Bar A's high is 101 and bar C's low is 102: a bullish gap from 101 to 102.
BULL_FVG = [(100.0, 101.0, 99.0, 100.5), (100.5, 106.0, 100.4, 105.8), (105.8, 107.0, 102.0, 106.5)]
BEAR_FVG = [(100.0, 101.0, 99.0, 99.5), (99.5, 99.6, 94.0, 94.2), (94.2, 98.0, 93.0, 93.5)]


def test_fvg_detected_on_three_bar_gap():
    df = _bars(BULL_FVG)
    gaps = smc.fair_value_gaps(df)
    assert list(gaps.columns) == ["kind", "first_bar", "confirmed_at", "bottom", "top", "filled_at"]
    assert len(gaps) == 1
    g = gaps.iloc[0]
    assert (g["kind"], g["bottom"], g["top"]) == ("bullish", 101.0, 102.0)
    assert g["first_bar"] == df.index[-3]
    assert pd.isna(g["filled_at"])


def test_bearish_fvg_detected():
    gaps = smc.fair_value_gaps(_bars(BEAR_FVG))
    assert len(gaps) == 1
    g = gaps.iloc[0]
    assert (g["kind"], g["bottom"], g["top"]) == ("bearish", 98.0, 99.0)


def test_overlapping_bars_make_no_fvg():
    rows = [(100.0, 101.0, 99.0, 100.5), (100.5, 103.0, 100.4, 102.8), (102.8, 103.5, 100.9, 103.0)]
    assert smc.fair_value_gaps(_bars(rows)).empty          # C's low 100.9 is below A's high


def test_tiny_gap_below_minimum_is_ignored():
    gap = 100.0 * config.FVG_MIN_GAP_PCT / 100 / 2          # half the minimum
    rows = [(100.0, 101.0, 99.0, 100.5), (100.5, 101.5, 100.4, 101.2),
            (101.2, 102.0, 101.0 + gap, 101.8)]
    assert smc.fair_value_gaps(_bars(rows)).empty


def test_fvg_marked_filled_when_price_returns():
    partial = (106.0, 106.5, 101.5, 105.0)                 # dips into the gap, not through it
    full = (105.0, 105.2, 100.9, 101.5)                    # trades below the gap's bottom
    df = _bars(BULL_FVG + [partial, (105.0, 106.0, 104.0, 105.5), full, QUIET_BAR])
    g = smc.fair_value_gaps(df).iloc[0]
    assert g["filled_at"] == df.index[-2]
    assert pd.isna(smc.fair_value_gaps(df, asof=df.index[-3]).iloc[0]["filled_at"])


# --- Task 1.8: order blocks -------------------------------------------------------------

# Two bearish candles, a bullish one between them, then an impulse with body 2.4 against an
# ATR of about 1: the order block is the second bearish candle.
OB_PATH = [(100.2, 100.5, 99.5, 99.8), (99.8, 100.3, 99.6, 100.1),
           (100.1, 100.3, 99.4, 99.6), (99.6, 102.2, 99.5, 102.0)]


def test_order_block_is_last_opposite_candle_before_impulse():
    df = _bars(OB_PATH)
    blocks = smc.order_blocks(df)
    assert list(blocks.columns) == ["kind", "ob_bar", "confirmed_at", "bottom", "top", "broken_at"]
    assert len(blocks) == 1
    b = blocks.iloc[0]
    assert b["kind"] == "bullish"
    assert b["ob_bar"] == df.index[-2]
    assert (b["bottom"], b["top"]) == (99.4, 100.3)
    assert b["confirmed_at"] == df.index[-1]


def test_bearish_order_block():
    rows = [(99.8, 100.5, 99.5, 100.2), (100.2, 100.4, 99.7, 99.9),
            (99.9, 100.6, 99.7, 100.4), (100.4, 100.5, 97.8, 98.0)]
    b = smc.order_blocks(_bars(rows)).iloc[0]
    assert (b["kind"], b["bottom"], b["top"]) == ("bearish", 99.7, 100.6)


def test_small_move_is_not_an_impulse():
    rows = OB_PATH[:-1] + [(99.6, 100.8, 99.5, 100.6)]      # body 1.0 < 1.5 x ATR
    assert smc.order_blocks(_bars(rows)).empty


def test_order_block_broken_on_close_below():
    df = _bars(OB_PATH + [(102.0, 102.5, 99.0, 99.6), (99.6, 99.8, 99.0, 99.3), QUIET_BAR])
    b = smc.order_blocks(df).iloc[0]
    assert b["broken_at"] == df.index[-2]                  # 99.3 closes below 99.4; 99.6 does not


def test_fvg_and_ob_dated_at_confirmation():
    df = _bars(BULL_FVG + [QUIET_BAR])
    assert smc.fair_value_gaps(df.iloc[:-2]).empty         # ends at bar B
    assert smc.fair_value_gaps(df.iloc[:-1])["confirmed_at"].tolist() == [df.index[-2]]
    df = _bars(OB_PATH + [QUIET_BAR])
    assert smc.order_blocks(df.iloc[:-2]).empty            # ends before the impulse
    assert smc.order_blocks(df.iloc[:-1])["confirmed_at"].tolist() == [df.index[-2]]


@pytest.mark.parametrize("func", [smc.fair_value_gaps, smc.order_blocks])
def test_fvg_and_ob_truncation_invariance(func):
    df = synthetic_ohlcv(n=500, seed=17, vol=0.03)
    full = func(df)
    assert len(full) > 5 and full.iloc[:, -1].notna().any()   # some gaps fill, some blocks break
    assert_asof_invariant(func, df, sample_dates(df))


# --- Task 1.9: sweeps, structure breaks, premium/discount ---------------------------------

# A swing low at 98 confirmed by three quiet bars, then the bar under test.
SWING_LOW = [(100.0, 100.5, 98.0, 99.0)] + [QUIET_BAR] * 3
SWING_HIGH = [(100.0, 102.0, 99.5, 101.0)] + [QUIET_BAR] * 3


def test_liquidity_sweep_wick_beyond_swing_then_close_back():
    df = _bars(SWING_LOW + [(99.8, 100.2, 97.5, 98.5)])
    sweeps = smc.liquidity_sweeps(df)
    assert list(sweeps.columns) == ["kind", "swing_bar", "confirmed_at", "level"]
    assert len(sweeps) == 1
    s = sweeps.iloc[0]
    assert (s["kind"], s["level"], s["confirmed_at"]) == ("bullish", 98.0, df.index[-1])
    assert s["swing_bar"] == df.index[-5]


def test_close_beyond_the_swing_is_a_break_not_a_sweep():
    assert smc.liquidity_sweeps(_bars(SWING_LOW + [(99.8, 100.2, 97.5, 97.8)])).empty


def test_bearish_sweep():
    s = smc.liquidity_sweeps(_bars(SWING_HIGH + [(100.2, 102.5, 99.8, 101.5)])).iloc[0]
    assert (s["kind"], s["level"]) == ("bearish", 102.0)


def test_a_swing_is_swept_once():
    sweep = (99.8, 100.2, 97.5, 98.5)
    assert len(smc.liquidity_sweeps(_bars(SWING_LOW + [sweep, sweep]))) == 1


def test_broken_swing_cannot_be_swept():
    """Once a close has gone beyond a swing, its liquidity is gone: a later wick is no sweep."""
    rows = SWING_HIGH + [(101.0, 102.5, 100.8, 102.3), (102.3, 102.6, 101.0, 101.5)]
    assert smc.liquidity_sweeps(_bars(rows)).empty


# Up, up, then a fall through the last swing low (CHoCH), then a lower low (BOS down).
STRUCTURE = [100, 110, 104, 116, 108, 122, 100, 106, 90]


def test_bos_on_close_beyond_confirmed_swing():
    df = bars_from_closes(zigzag(STRUCTURE))
    breaks = smc.structure_breaks(df)
    assert list(breaks.columns) == ["kind", "direction", "swing_bar", "confirmed_at", "level"]
    first = breaks.iloc[0]
    assert (first["kind"], first["direction"]) == ("bos", "up")
    assert first["level"] == pytest.approx(110.2)
    bar = df.index.get_loc(first["confirmed_at"])
    assert df["close"].iloc[bar] > first["level"] >= df["close"].iloc[bar - 1]


def test_choch_on_first_break_against_trend():
    breaks = smc.structure_breaks(bars_from_closes(zigzag(STRUCTURE)))
    assert list(zip(breaks["kind"], breaks["direction"])) == [
        ("bos", "up"), ("bos", "up"), ("choch", "down"), ("bos", "down")]
    assert breaks["level"].iloc[2] == pytest.approx(107.8)     # the swing low at 108


def test_break_needs_a_close_not_a_wick():
    rows = SWING_HIGH + [(100.2, 102.5, 99.8, 101.9)]           # wick above 102, close below
    assert smc.structure_breaks(_bars(rows)).empty


def test_premium_discount_position_in_range():
    df = bars_from_closes(zigzag([110, 100, 120, 105]))
    pos = smc.premium_discount(df)
    assert pos.name == "pd_position"
    low, high = 99.8, 120.2                                     # the confirmed swings
    assert pos.iloc[-1] == pytest.approx((105 - low) / (high - low))
    assert pos.iloc[-1] < config.SMC_EQUILIBRIUM                # discount
    high_known = find_swings(df).query("kind == 'high'")["confirmed_at"].iloc[0]
    assert pos.loc[: high_known - pd.Timedelta(days=1)].isna().all()
    close = df["close"].loc[high_known]                         # the swing counts on the day
    assert pos.loc[high_known] == pytest.approx((close - low) / (high - low))   # it is confirmed


@pytest.mark.parametrize("func", [smc.liquidity_sweeps, smc.structure_breaks])
def test_sweep_and_break_truncation_invariance(func):
    df = synthetic_ohlcv(n=500, seed=19, vol=0.025)
    assert len(func(df)) > 3
    assert_asof_invariant(func, df, sample_dates(df))


def test_premium_discount_truncation_invariance():
    df = synthetic_ohlcv(n=400, seed=19)
    assert_frame_invariant(smc.premium_discount, df, sample_dates(df))


# --- Task 1.9: smc_status confirms or downgrades; it never produces events ----------------

STATUS_CASES = {
    "confirm": [100, 110, 104, 116, 108, 122, 109],      # up structure, price in discount
    "neutral": [100, 110, 104, 116, 108, 122, 121],      # up structure, price in premium
    "conflict": [130, 120, 126, 114, 120, 108, 118],     # down structure, price in premium
}


@pytest.mark.parametrize("expected,pivots", STATUS_CASES.items())
def test_smc_status_cases(expected, pivots):
    df = bars_from_closes(zigzag(pivots))
    assert smc.smc_status("TEST.NS", df.index[-1], ohlcv=df) == expected


def test_smc_status_reads_through_get_ohlcv_with_asof():
    df = bars_from_closes(zigzag(STATUS_CASES["confirm"]))
    day = df.index[-5]
    calls = []

    def reader(ticker, start, end, asof):
        calls.append((ticker, start, end, asof))
        return df.loc[:end]

    status = smc.smc_status("TEST.NS", day, reader=reader)
    assert calls == [("TEST.NS", None, day.date(), day.date())]
    assert status == smc.smc_status("TEST.NS", day, ohlcv=df)


def test_smc_status_ignores_data_after_the_date():
    df = synthetic_ohlcv(n=400, seed=23)
    for day in sample_dates(df):
        assert smc.smc_status("X", day, ohlcv=df) == smc.smc_status("X", day, ohlcv=df.loc[:day])


def test_smc_status_values():
    df = synthetic_ohlcv(n=400, seed=29)
    seen = {smc.smc_status("X", d, ohlcv=df) for d in sample_dates(df, n=40)}
    assert seen <= {"confirm", "neutral", "conflict"}
    assert len(seen) >= 2


def test_smc_module_produces_no_events():
    """PRD section 3: SMC only confirms or downgrades; it has no event producer."""
    import inspect
    public = {name for name, obj in vars(smc).items()
              if callable(obj) and not name.startswith("_")
              and getattr(obj, "__module__", None) == smc.__name__}
    assert public == {"fair_value_gaps", "order_blocks", "liquidity_sweeps",
                      "structure_breaks", "premium_discount", "smc_status"}
    source = inspect.getsource(smc)
    for banned in ("features.events", "features.funnel", "import events", "import funnel"):
        assert banned not in source
