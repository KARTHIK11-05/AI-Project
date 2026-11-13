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


# -- Task 1.2: exits ------------------------------------------------------------------------------
# With atr_pct=4.5 and entry 100: risk 4.5%, stop 95.5, target 113.5.
STOP, TARGET = 95.5, 113.5


def _bar(df, signal, k):
    """Date of the k-th bar after the signal (k=1 is the entry day)."""
    return df.index[df.index.get_loc(signal) + k]


def test_target_hit_exits_at_target(trade_path):
    df, signal = trade_path([QUIET, (100.0, 114.0, 99.0, 101.0), QUIET])
    r = simulate_trade(df, signal)
    assert (r.outcome, r.exit_price, r.exit_date) == ("target", pytest.approx(TARGET),
                                                      _bar(df, signal, 2))


def test_target_can_be_hit_on_the_entry_day(trade_path):
    df, signal = trade_path([(100.0, 114.0, 99.0, 101.0)])
    r = simulate_trade(df, signal)
    assert (r.outcome, r.exit_date) == ("target", _bar(df, signal, 1))


def test_gap_above_target_exits_at_open(trade_path):
    df, signal = trade_path([QUIET, (115.0, 116.0, 114.0, 115.0)])
    r = simulate_trade(df, signal)
    assert (r.outcome, r.exit_price) == ("target", 115.0)


def test_close_below_stop_exits_next_open(trade_path):
    df, signal = trade_path([QUIET, (100.0, 100.0, 95.0, 95.4), (94.0, 96.0, 93.0, 95.0)])
    r = simulate_trade(df, signal)
    assert (r.outcome, r.exit_price, r.exit_date) == ("stop", 94.0, _bar(df, signal, 3))


def test_close_exactly_at_stop_triggers(trade_path):
    df, signal = trade_path([QUIET, (100.0, 100.0, 95.0, STOP), QUIET])
    assert simulate_trade(df, signal).outcome == "stop"


def test_intraday_low_below_stop_but_close_above_does_not_exit(trade_path):
    df, signal = trade_path([QUIET, (100.0, 100.0, 90.0, 96.0)] + [QUIET] * 5)
    assert simulate_trade(df, signal).outcome == "open"


def test_gap_down_after_stop_loses_more_than_1R(trade_path):
    df, signal = trade_path([QUIET, (100.0, 100.0, 95.0, 95.0), (88.0, 90.0, 87.0, 89.0)])
    r = simulate_trade(df, signal)
    assert r.outcome == "stop" and r.exit_price == 88.0
    assert (r.entry - r.exit_price) / r.entry * 100 > r.risk_pct       # loss beyond the stop


def test_same_day_target_checked_before_stop(trade_path):
    df, signal = trade_path([QUIET, (100.0, 114.0, 94.0, 95.0), QUIET])
    r = simulate_trade(df, signal)
    assert (r.outcome, r.exit_price) == ("target", pytest.approx(TARGET))


def test_timeout_exits_next_open_after_60_days(trade_path):
    n = config.LABEL_WINDOW_DAYS
    df, signal = trade_path([QUIET] * n + [(101.0, 102.0, 100.0, 101.0)])
    r = simulate_trade(df, signal)
    assert (r.outcome, r.exit_price, r.exit_date) == ("timeout", 101.0, _bar(df, signal, n + 1))


def test_target_on_day_60_is_a_target_not_a_timeout(trade_path):
    n = config.LABEL_WINDOW_DAYS
    df, signal = trade_path([QUIET] * (n - 1) + [(100.0, 114.0, 99.0, 101.0), QUIET])
    assert simulate_trade(df, signal).outcome == "target"


def test_stop_on_day_60_close_is_a_stop(trade_path):
    n = config.LABEL_WINDOW_DAYS
    df, signal = trade_path([QUIET] * (n - 1) + [(100.0, 100.0, 95.0, 95.0),
                                                 (96.0, 97.0, 95.0, 96.0)])
    r = simulate_trade(df, signal)
    assert (r.outcome, r.exit_price) == ("stop", 96.0)


def test_data_ends_before_resolution_is_open(trade_path):
    df, signal = trade_path([QUIET] * 10)
    r = simulate_trade(df, signal)
    assert r.outcome == "open"
    assert r.entry == 100.0 and r.exit_date is None and r.exit_price is None


def test_stop_triggered_on_last_bar_waits_for_next_open(trade_path):
    df, signal = trade_path([QUIET, (100.0, 100.0, 95.0, 95.0)])
    assert simulate_trade(df, signal).outcome == "open"


def test_timeout_reached_on_last_bar_waits_for_next_open(trade_path):
    df, signal = trade_path([QUIET] * config.LABEL_WINDOW_DAYS)
    assert simulate_trade(df, signal).outcome == "open"


@pytest.mark.parametrize("after,label", [
    ([QUIET, (100.0, 114.0, 99.0, 101.0)], 1),
    ([QUIET, (100.0, 100.0, 95.0, 95.0), QUIET], 0),
    ([QUIET] * 60 + [QUIET], 0),
    ([QUIET] * 3, 0),
])
def test_label_is_1_only_on_target(trade_path, after, label):
    df, signal = trade_path(after)
    assert simulate_trade(df, signal).label == label


def test_high_exactly_at_target_hits(trade_path):
    df, signal = trade_path([QUIET, (100.0, TARGET, 99.0, 101.0)])
    assert simulate_trade(df, signal).outcome == "target"


# -- Task 1.3: costs, R-multiple, days held --------------------------------------------------------
COSTS = 2 * config.COST_PER_SIDE_PCT          # percentage points lost on a round trip


@pytest.mark.phase1
def test_cost_sanity(trade_path):
    """Buying and selling at the same price loses exactly two costs (TRD 8.4)."""
    df, signal = trade_path([QUIET] * config.LABEL_WINDOW_DAYS + [QUIET])  # exits at 100
    r = simulate_trade(df, signal)
    assert r.outcome == "timeout" and r.exit_price == r.entry
    assert r.return_pct == pytest.approx(-COSTS)
    assert r.r_multiple == pytest.approx(-COSTS / r.risk_pct)


def test_winner_r_is_3_minus_costs(trade_path):
    df, signal = trade_path([QUIET, (100.0, 114.0, 99.0, 101.0)])
    r = simulate_trade(df, signal)
    assert r.return_pct == pytest.approx(3 * 4.5 - COSTS)
    assert r.r_multiple == pytest.approx(3 - COSTS / 4.5)


def test_loser_r_is_minus_1_minus_costs(trade_path):
    df, signal = trade_path([QUIET, (100.0, 100.0, 95.0, 95.0), (STOP, 96.0, 95.0, 95.5)])
    r = simulate_trade(df, signal)
    assert r.outcome == "stop" and r.exit_price == STOP
    assert r.r_multiple == pytest.approx(-1 - COSTS / 4.5)


def test_timeout_r_is_realised(trade_path):
    df, signal = trade_path([QUIET] * config.LABEL_WINDOW_DAYS + [(102.0, 103.0, 101.0, 102.0)])
    r = simulate_trade(df, signal)
    assert r.outcome == "timeout"
    assert r.r_multiple == pytest.approx((2.0 - COSTS) / 4.5)
    assert 0 < r.r_multiple < 1


@pytest.mark.parametrize("after,days", [
    ([(100.0, 114.0, 99.0, 101.0)], 0),                                     # target on entry day
    ([QUIET, (100.0, 114.0, 99.0, 101.0)], 1),
    ([QUIET, (100.0, 100.0, 95.0, 95.0), QUIET], 2),                        # stop: next open
    ([QUIET] * 60 + [QUIET], 60),                                           # timeout
])
def test_days_held_counts_trading_days(trade_path, after, days):
    df, signal = trade_path(after)
    assert simulate_trade(df, signal).days_held == days


def test_costs_come_from_config(trade_path, monkeypatch):
    df, signal = trade_path([QUIET] * config.LABEL_WINDOW_DAYS + [QUIET])
    monkeypatch.setattr(config, "COST_PER_SIDE_PCT", 0.5)
    assert simulate_trade(df, signal).return_pct == pytest.approx(-1.0)


def test_open_trade_has_no_return_yet(trade_path):
    r = simulate_trade(*trade_path([QUIET] * 3))
    assert r.return_pct is None and r.r_multiple is None and r.days_held is None
