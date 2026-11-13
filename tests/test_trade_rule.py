"""Phase 1A: the trade rule (TRD section 5.2), the only place trades are defined."""
import math

import numpy as np
import pandas as pd
import pytest

import config
from conftest import QUIET
from core.trade_rule import TradeResult, simulate_trade, wilder_atr


# -- Task 1.1: entry, risk, stop, target --------------------------------------------------------
def test_atr_matches_hand_worked_wilder_values():
    df = pd.DataFrame({
        "high":  [11.0, 12.0, 11.0, 13.0, 16.0],
        "low":   [9.0, 8.0, 8.0, 8.0, 15.0],
        "close": [10.0, 10.0, 10.0, 10.0, 15.5],
    })
    # true ranges: 2, 4, 3, 5, 6 (the last one is the gap from 10 to 15-16)
    atr = wilder_atr(df, period=3)
    assert math.isnan(atr.iloc[0]) and math.isnan(atr.iloc[1])
    assert atr.iloc[2] == pytest.approx(3.0)                  # mean of the first three
    assert atr.iloc[3] == pytest.approx((3.0 * 2 + 5) / 3)    # Wilder smoothing
    assert atr.iloc[4] == pytest.approx(((3.0 * 2 + 5) / 3 * 2 + 6) / 3)


def test_atr_period_comes_from_config():
    assert config.ATR_PERIOD == 14


def test_entry_is_next_day_open(trade_path):
    df, signal = trade_path([(101.0, 102.0, 100.5, 101.5)] + [QUIET] * 5)
    result = simulate_trade(df, signal)
    assert isinstance(result, TradeResult)
    assert result.signal_date == signal
    assert result.entry_date == df.index[df.index.get_loc(signal) + 1]
    assert result.entry == 101.0


def test_risk_clipped_low(trade_path):
    df, signal = trade_path([QUIET] * 5, atr_pct=2.0)
    assert simulate_trade(df, signal).risk_pct == pytest.approx(4.0)


def test_risk_clipped_high(trade_path):
    df, signal = trade_path([QUIET] * 5, atr_pct=9.0)
    assert simulate_trade(df, signal).risk_pct == pytest.approx(5.0)


def test_risk_unclipped_inside_band(trade_path):
    df, signal = trade_path([QUIET] * 5, atr_pct=4.5)
    assert simulate_trade(df, signal).risk_pct == pytest.approx(4.5)


def test_risk_uses_atr_at_signal_over_entry(trade_path):
    df, signal = trade_path([(90.0, 91.0, 89.0, 90.0)] + [QUIET] * 5, atr_pct=4.0)
    assert simulate_trade(df, signal).risk_pct == pytest.approx(4.0 / 90.0 * 100)   # 4.44%


def test_target_is_three_times_risk(trade_path):
    df, signal = trade_path([QUIET] * 5, atr_pct=4.5)
    r = simulate_trade(df, signal)
    assert r.stop == pytest.approx(100.0 * (1 - 0.045))
    assert r.target == pytest.approx(100.0 * (1 + 3 * 0.045))
    assert (r.target / r.entry - 1) == pytest.approx(config.RR_MULTIPLE * (1 - r.stop / r.entry))


def test_no_next_day_is_open_and_not_entered(trade_path):
    """Live case: the signal formed today, tomorrow's open is not known yet."""
    df, signal = trade_path([])
    r = simulate_trade(df, signal)
    assert r.outcome == "open"
    assert r.entry is None and r.entry_date is None and r.exit_date is None


def test_no_trade_without_enough_history_for_atr(trade_path):
    df, signal = trade_path([QUIET] * 5, warmup=config.ATR_PERIOD - 2)
    r = simulate_trade(df, signal)
    assert r.outcome == "no_trade" and r.entry is None


def test_signal_date_must_be_in_the_data(trade_path):
    df, _ = trade_path([QUIET] * 5)
    with pytest.raises(ValueError):
        simulate_trade(df, pd.Timestamp("1999-01-01"))
