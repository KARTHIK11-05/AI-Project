"""Tasks 1.8-1.9: SMC/ICT features, dated at confirmation (TRD 7.1). They only confirm or
downgrade an existing event; nothing here produces events."""
import numpy as np
import pandas as pd
import pytest

import config
from conftest import assert_asof_invariant, sample_dates, synthetic_ohlcv
from features import smc_features as smc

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
