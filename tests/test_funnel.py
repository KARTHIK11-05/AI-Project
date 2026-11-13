"""Tasks 1.12-1.13: funnel stages 1-4 (TRD 7.2, D26).

`funnel_measures` computes the raw numbers each stage looks at, per date; `funnel_stages`
applies the thresholds from config and gives each stage a pass or fail plus a reason.
Boundary tests feed hand-made measures to `funnel_stages`, so each threshold is hit exactly.
"""
import numpy as np
import pandas as pd
import pytest

import config
from conftest import assert_frame_invariant, bars_from_closes, sample_dates, synthetic_ohlcv
from features import funnel
from features.price_action import trend_state

pytestmark = pytest.mark.phase1


def _good_measures(n: int = 1, **changes) -> pd.DataFrame:
    """Measures that pass stages 1 and 2, with `changes` applied to every row."""
    row = {
        "close": 100.0,
        "traded_value": config.MIN_TRADED_VALUE * 2.0,
        "avg_volume": config.MIN_VOLUME * 2.0,
        "sma_short": 95.0,
        "sma_long": 90.0,
        "trend": "up",
    }
    row.update(changes)
    index = pd.bdate_range("2024-01-01", periods=n, name="date")
    return pd.DataFrame([row] * n, index=index)


def _rows(column: str, values) -> pd.DataFrame:
    df = _good_measures(len(values))
    df[column] = values
    return df


# --- Stage 1: liquidity -----------------------------------------------------------------

def _check_stage1(column, values, expected, reason):
    out = funnel.funnel_stages(_rows(column, values))
    assert out["stage1"].tolist() == expected
    assert out["stage1_reason"].tolist() == ["" if ok else reason for ok in expected]


def test_stage1_traded_value_boundary():
    t = config.MIN_TRADED_VALUE
    _check_stage1("traded_value", [t - 1, t, t + 1], [False, True, True], "low_traded_value")


def test_stage1_volume_boundary():
    t = config.MIN_VOLUME
    _check_stage1("avg_volume", [t - 1, t, t + 1], [False, True, True], "low_volume")


def test_stage1_price_boundary():
    t = config.MIN_PRICE
    df = _rows("close", [t - 0.01, t, t + 0.01])
    df[["sma_short", "sma_long"]] = [t * 0.5, t * 0.4]        # keep stage 2 out of the way
    out = funnel.funnel_stages(df)
    assert out["stage1"].tolist() == [False, True, True]
    assert out["stage1_reason"].tolist() == ["low_price", "", ""]


def test_stage1_lists_every_failed_check():
    df = _good_measures(traded_value=1.0, avg_volume=1.0, close=1.0, sma_short=0.9,
                        sma_long=0.8)
    assert funnel.funnel_stages(df)["stage1_reason"].iloc[0] == \
        "low_traded_value,low_volume,low_price"


def test_stage1_missing_history_fails():
    out = funnel.funnel_stages(_rows("traded_value", [np.nan]))
    assert not out["stage1"].iloc[0]
    assert out["stage1_reason"].iloc[0] == "no_history"


# --- Stage 2: trend ---------------------------------------------------------------------

def test_stage2_requires_close_above_sma200():
    out = funnel.funnel_stages(_rows("close", [89.99, 90.0, 90.01]))
    assert out["stage2"].tolist() == [False, False, True]
    assert out["stage2_reason"].tolist() == ["below_sma_long", "below_sma_long", ""]


def test_stage2_requires_sma50_above_sma200():
    out = funnel.funnel_stages(_rows("sma_short", [89.99, 90.0, 90.01]))
    assert out["stage2"].tolist() == [False, False, True]
    assert out["stage2_reason"].tolist() == ["sma_short_not_above_long"] * 2 + [""]


def test_stage2_requires_hh_hl():
    out = funnel.funnel_stages(_rows("trend", ["up", "sideways", "down"]))
    assert out["stage2"].tolist() == [True, False, False]
    assert out["stage2_reason"].tolist() == ["", "no_hh_hl", "no_hh_hl"]


def test_stage2_missing_history_fails():
    out = funnel.funnel_stages(_rows("sma_long", [np.nan]))
    assert not out["stage2"].iloc[0]
    assert out["stage2_reason"].iloc[0] == "no_history"


def test_stages_are_judged_independently():
    """A stage-1 failure does not hide the stage-2 verdict; `failed_stage` is the first."""
    out = funnel.funnel_stages(_good_measures(traded_value=1.0))
    assert out[["stage1", "stage2", "passed"]].iloc[0].tolist() == [False, True, False]
    assert out["failed_stage"].iloc[0] == 1
    assert out["reason"].iloc[0] == "stage1: low_traded_value"
    only_two = funnel.funnel_stages(_good_measures(trend="down")).iloc[0]
    assert not only_two["passed"] and only_two["failed_stage"] == 2
    assert only_two["reason"] == "stage2: no_hh_hl"
    both = funnel.funnel_stages(_good_measures(traded_value=1.0, trend="down")).iloc[0]
    assert both["failed_stage"] == 1 and both["reason"] == "stage1: low_traded_value"
    passing = funnel.funnel_stages(_good_measures())
    assert passing["passed"].iloc[0] and passing["failed_stage"].iloc[0] == 0
    assert passing["reason"].iloc[0] == ""


# --- Measures from prices ---------------------------------------------------------------

def test_measures_match_hand_computation():
    df = synthetic_ohlcv(n=400, seed=3)
    m = funnel.funnel_measures(df)
    n = config.LIQUIDITY_BARS
    i = 300
    window = df.iloc[i - n + 1: i + 1]
    assert m["traded_value"].iloc[i] == pytest.approx((window["close"] * window["volume"]).mean())
    assert m["avg_volume"].iloc[i] == pytest.approx(window["volume"].mean())
    assert m["close"].iloc[i] == df["close"].iloc[i]
    assert m["sma_short"].iloc[i] == pytest.approx(
        df["close"].iloc[i - config.TREND_SMA_SHORT + 1: i + 1].mean())
    assert m["sma_long"].iloc[i] == pytest.approx(
        df["close"].iloc[i - config.TREND_SMA_LONG + 1: i + 1].mean())
    assert m["trend"].equals(trend_state(df).rename("trend"))
    assert np.isnan(m["sma_long"].iloc[config.TREND_SMA_LONG - 2])
    assert not np.isnan(m["sma_long"].iloc[config.TREND_SMA_LONG - 1])


def _zigzag_trend(start: float, step: int, legs: int = 60, leg: int = 5) -> np.ndarray:
    """Closes that zigzag up (step +1) or down (step -1): each leg moves 3 points with the
    trend and 2 against, so swing highs and lows both advance."""
    out = [float(start)]
    for k in range(legs):
        target = out[-1] + step * (3 if k % 2 == 0 else -2)
        out.extend(np.linspace(out[-1], target, leg + 1)[1:])
    return np.array(out)


def test_uptrend_passes_and_downtrend_fails_stage2():
    up = funnel.funnel_frame(bars_from_closes(_zigzag_trend(50, +1), volume=500_000)).iloc[-1]
    down = funnel.funnel_frame(bars_from_closes(_zigzag_trend(200, -1), volume=500_000)).iloc[-1]
    assert up["stage1"] and up["stage2"]
    assert down["stage1"] and not down["stage2"]
    assert down["stage2_reason"] == "below_sma_long,sma_short_not_above_long,no_hh_hl"


def test_funnel_frame_joins_measures_and_stages():
    df = synthetic_ohlcv(n=300, seed=5)
    frame = funnel.funnel_frame(df)
    m = funnel.funnel_measures(df)
    pd.testing.assert_frame_equal(frame[list(m.columns)], m)
    pd.testing.assert_frame_equal(frame.drop(columns=list(m.columns)), funnel.funnel_stages(m))


@pytest.mark.phase1
@pytest.mark.gate
def test_funnel_point_in_time():
    """The verdict on a date is the same whether or not later data exists."""
    df = synthetic_ohlcv(n=600, seed=11, drift=0.001)
    assert_frame_invariant(funnel.funnel_frame, df, sample_dates(df, n=8, skip=210))
