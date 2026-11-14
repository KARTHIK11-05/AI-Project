"""Tasks 1.17-1.18: per-trade metrics, the month-block bootstrap, and the equity curve."""
import numpy as np
import pandas as pd
import pytest

import config
from conftest import FakeReader
from research import harness
from research.harness import SUMMARY_COLUMNS, month_block_bootstrap, performance_summary, run_backtest
from test_harness_sim import Recorder, events, folds, frames  # noqa: F401  (fixtures)

pytestmark = pytest.mark.phase1


def _trades(r, *, days=None, regimes=None, dates=None, roi=None):
    n = len(r)
    dates = pd.DatetimeIndex(pd.to_datetime(dates) if dates is not None
                             else pd.bdate_range("2017-01-02", periods=n))
    days = np.asarray(days if days is not None else [10] * n, dtype=int)
    entry = dates + pd.Timedelta(days=1)
    return pd.DataFrame({
        "event_id": [f"T:{i}" for i in range(n)],
        "ticker": "T",
        "signal_date": dates,
        "regime": regimes if regimes is not None else ["2017-18"] * n,
        "r_multiple": np.asarray(r, dtype=float),
        "return_pct": np.asarray(roi if roi is not None else np.asarray(r) * 4.5, dtype=float),
        "days_held": days,
        "entry_date": entry,
        "exit_date": entry + pd.to_timedelta(days, unit="D"),
    })


def test_expectancy_on_known_trades():
    trades = _trades([2.9, -1.1, -1.1, 0.5], days=[5, 12, 7, 60], roi=[13.0, -5.0, -5.0, 2.0])
    row = performance_summary(trades).loc["overall"]
    assert row["trades"] == 4
    assert row["expectancy_r"] == pytest.approx(0.3)
    assert row["mean_roi_pct"] == pytest.approx(1.25)
    assert row["median_days_held"] == pytest.approx(9.5)
    assert row["win_rate"] == pytest.approx(0.5)


def test_win_rate_counts_timeouts_by_realised_r_not_as_wins():
    """A timeout is a win only if it made money; a losing timeout is a loss."""
    trades = _trades([2.9, 0.4, -0.3, -1.1])           # target, timeout up, timeout down, stop
    trades["outcome"] = ["target", "timeout", "timeout", "stop"]
    assert performance_summary(trades).loc["overall", "win_rate"] == pytest.approx(0.5)
    flat = _trades([0.0, 2.9])                          # a zero R is not a win
    assert performance_summary(flat).loc["overall", "win_rate"] == pytest.approx(0.5)


def test_bootstrap_resamples_whole_months():
    """Month 1 has one trade at +1R, month 2 three at 0R. Resampling whole months can only
    give means of 1, 0 or 1/4; resampling single trades would also give 1/2, 1/3, ..."""
    r = np.array([1.0, 0.0, 0.0, 0.0])
    months = pd.to_datetime(["2017-01-05", "2017-02-01", "2017-02-02", "2017-02-28"])
    means = month_block_bootstrap(r, months)
    assert len(means) == config.BOOTSTRAP_DRAWS
    assert set(np.round(means, 9)) == {0.0, 0.25, 1.0}


def test_bootstrap_months_are_calendar_months_not_30_day_windows():
    r = np.array([1.0, 0.0])
    same_month = month_block_bootstrap(r, pd.to_datetime(["2017-01-01", "2017-01-31"]))
    assert set(np.round(same_month, 9)) == {0.5}
    two_months = month_block_bootstrap(r, pd.to_datetime(["2017-01-31", "2017-02-01"]))
    assert set(np.round(two_months, 9)) == {0.0, 0.5, 1.0}


def test_bootstrap_deterministic_with_seed(monkeypatch):
    rng = np.random.default_rng(1)
    r = rng.normal(0.1, 1.5, 300)
    months = pd.bdate_range("2017-01-02", periods=300)
    first, second = month_block_bootstrap(r, months), month_block_bootstrap(r, months)
    assert np.array_equal(first, second)
    monkeypatch.setattr(config, "SEED", config.SEED + 1)
    assert not np.array_equal(first, month_block_bootstrap(r, months))


def test_interval_contains_point_estimate():
    rng = np.random.default_rng(2)
    for _ in range(5):
        trades = _trades(rng.normal(0.2, 1.8, 250), dates=pd.bdate_range("2017-01-02", periods=250))
        row = performance_summary(trades).loc["overall"]
        assert row["ci_low"] <= row["expectancy_r"] <= row["ci_high"]
        assert row["ci_low"] < row["ci_high"]


def test_interval_is_the_central_95pct_of_the_draws():
    rng = np.random.default_rng(3)
    trades = _trades(rng.normal(0.2, 1.8, 250), dates=pd.bdate_range("2017-01-02", periods=250))
    means = month_block_bootstrap(trades["r_multiple"].to_numpy(), trades["signal_date"])
    tail = (1 - config.BOOTSTRAP_LEVEL) / 2 * 100
    row = performance_summary(trades).loc["overall"]
    assert row["ci_low"] == pytest.approx(np.percentile(means, tail))
    assert row["ci_high"] == pytest.approx(np.percentile(means, 100 - tail))


def test_per_regime_tables_sum_to_overall():
    rng = np.random.default_rng(4)
    n = 400
    dates = pd.bdate_range("2017-01-02", periods=n, freq="3B")
    from features.events import regime_of
    trades = _trades(rng.normal(0.1, 1.5, n), dates=dates, regimes=regime_of(dates),
                     days=rng.integers(1, 61, n))
    table = performance_summary(trades)
    regimes = [r for r in table.index if r != "overall"]
    assert regimes == [name for name, _ in config.REGIMES if name in set(trades["regime"])]
    assert table.loc[regimes, "trades"].sum() == table.loc["overall", "trades"]
    weighted = (table.loc[regimes, "expectancy_r"] * table.loc[regimes, "trades"]).sum()
    assert weighted / table.loc["overall", "trades"] == pytest.approx(table.loc["overall", "expectancy_r"])
    for regime in regimes:
        alone = performance_summary(trades[trades["regime"] == regime]).loc["overall"]
        pd.testing.assert_series_equal(alone, table.loc[regime], check_names=False)


def test_summary_of_no_trades():
    table = performance_summary(_trades([]))
    assert list(table.index) == ["overall"]
    assert table.loc["overall", "trades"] == 0
    assert table.loc["overall", list(SUMMARY_COLUMNS[1:])].isna().all()


def test_summary_columns_in_order():
    assert list(performance_summary(_trades([1.0, -1.0])).columns) == list(SUMMARY_COLUMNS)


def test_report_carries_the_summary(frames, events, folds):  # noqa: F811
    report = run_backtest(Recorder(), events, folds, reader=FakeReader(frames))
    pd.testing.assert_frame_equal(report.summary, performance_summary(report.trades))
    assert report.summary.loc["overall", "trades"] == len(report.trades)


# --- equity curve and drawdown (Task 1.18) ------------------------------------------

from research.harness import equity_curve  # noqa: E402


def _timed(rows):
    """rows: (entry, exit, r) with dates as strings."""
    df = _trades([r for _, _, r in rows], dates=[pd.Timestamp(e) - pd.Timedelta(days=1) for e, _, _ in rows])
    df["entry_date"] = pd.to_datetime([e for e, _, _ in rows])
    df["exit_date"] = pd.to_datetime([x for _, x, _ in rows])
    return df


def test_drawdown_on_known_sequence():
    """One trade at a time: equity 1.02, 1.0098, 0.999702, 1.02969306. The peak is 1.02 and
    the trough after it 0.999702, a drawdown of 1.99%."""
    trades = _timed([("2017-01-02", "2017-01-10", 2.0), ("2017-01-11", "2017-01-20", -1.0),
                     ("2017-01-23", "2017-02-01", -1.0), ("2017-02-02", "2017-02-20", 3.0)])
    curve = equity_curve(trades)
    assert list(curve.equity.round(8)) == [1.0, 1.02, 1.0098, 0.999702, 1.02969306]
    assert curve.max_drawdown_pct == pytest.approx((1.02 - 0.999702) / 1.02 * 100)
    assert curve.taken.all()


def test_drawdown_from_the_start():
    trades = _timed([("2017-01-02", "2017-01-10", -1.0), ("2017-01-11", "2017-01-20", -1.0)])
    assert equity_curve(trades).max_drawdown_pct == pytest.approx((1 - 0.99 ** 2) * 100)


def test_no_drawdown_when_only_winning():
    trades = _timed([("2017-01-02", "2017-01-10", 1.0), ("2017-01-11", "2017-01-20", 2.0)])
    assert equity_curve(trades).max_drawdown_pct == 0.0


def test_risk_is_one_pct_of_equity_at_entry():
    """Two overlapping trades both risk 1% of the equity when they opened; the second opens
    before the first closes, so it does not compound on the first's result."""
    trades = _timed([("2017-01-02", "2017-01-10", 3.0), ("2017-01-05", "2017-01-20", -1.0)])
    curve = equity_curve(trades)
    assert curve.equity.iloc[-1] == pytest.approx(1 + 0.03 - 0.01)
    sequential = _timed([("2017-01-02", "2017-01-10", 3.0), ("2017-01-11", "2017-01-20", -1.0)])
    assert equity_curve(sequential).equity.iloc[-1] == pytest.approx(1.03 * 0.99)


def test_max_10_open_positions():
    rows = [("2017-01-02", "2017-01-31", 1.0)] * 12                  # 12 open on one day
    rows += [("2017-01-31", "2017-02-10", 1.0)]                      # still full that day
    rows += [("2017-02-01", "2017-02-10", 1.0)]                      # slots free again
    curve = equity_curve(_timed(rows))
    assert curve.taken.tolist() == [True] * config.EQUITY_MAX_OPEN + [False] * 2 + [False, True]
    assert curve.max_open == config.EQUITY_MAX_OPEN


def test_open_positions_never_exceed_the_cap():
    rng = np.random.default_rng(5)
    entries = pd.bdate_range("2017-01-02", periods=300)[rng.integers(0, 300, 400)]
    holds = pd.to_timedelta(rng.integers(1, 90, 400), unit="D")
    trades = _trades(rng.normal(0.1, 1.5, 400), dates=entries - pd.Timedelta(days=1))
    trades["entry_date"], trades["exit_date"] = entries, entries + holds
    curve = equity_curve(trades)
    taken = trades[curve.taken.to_numpy()]
    for day in pd.date_range(trades["entry_date"].min(), trades["exit_date"].max()):
        open_now = ((taken["entry_date"] <= day) & (taken["exit_date"] >= day)).sum()
        assert open_now <= config.EQUITY_MAX_OPEN
    assert (~curve.taken).any()


def test_skipped_trades_do_not_affect_per_trade_stats():
    rows = [("2017-01-02", "2017-01-31", r) for r in [3.0] * 10 + [-1.0] * 5]
    trades = _timed(rows)
    curve = equity_curve(trades)
    assert (~curve.taken).sum() == 5                                  # the five losers
    row = performance_summary(trades).loc["overall"]
    assert row["trades"] == 15
    assert row["expectancy_r"] == pytest.approx((30 - 5) / 15)
    assert row["max_drawdown_pct"] == 0.0                             # the losers never traded


def test_summary_drawdown_per_regime_uses_that_regimes_trades():
    trades = _timed([("2017-01-02", "2017-01-10", -1.0), ("2019-01-02", "2019-01-10", -1.0),
                     ("2019-01-11", "2019-01-20", -1.0)])
    trades["regime"] = ["2017-18", "2019-20", "2019-20"]
    table = performance_summary(trades)
    assert table.loc["2017-18", "max_drawdown_pct"] == pytest.approx(1.0)
    assert table.loc["2019-20", "max_drawdown_pct"] == pytest.approx((1 - 0.99 ** 2) * 100)
    assert table.loc["overall", "max_drawdown_pct"] == pytest.approx((1 - 0.99 ** 3) * 100)


def test_equity_curve_is_dated_by_exit():
    trades = _timed([("2017-01-02", "2017-01-10", 1.0), ("2017-01-03", "2017-01-10", 1.0),
                     ("2017-01-04", "2017-01-12", -1.0)])
    curve = equity_curve(trades)
    assert list(curve.equity.index) == [pd.Timestamp("2017-01-02"), pd.Timestamp("2017-01-10"),
                                        pd.Timestamp("2017-01-12")]


def test_equity_curve_of_no_trades():
    curve = equity_curve(_timed([]))
    assert curve.max_drawdown_pct == 0.0 and curve.taken.empty and list(curve.equity) == [1.0]


def test_slots_go_by_entry_date_then_signal_date():
    """Nine slots are full. A signalled first but enters later (a gap in its data), so B,
    entering earlier, gets the last slot. C and D enter together; the earlier signal wins."""
    full = [("2017-01-02", "2017-03-31", 1.0)] * (config.EQUITY_MAX_OPEN - 1)
    trades = _timed(full + [("2017-01-05", "2017-02-28", 1.0), ("2017-01-04", "2017-02-28", 1.0)])
    trades.loc[trades.index[-2:], "signal_date"] = pd.to_datetime(["2017-01-02", "2017-01-03"])
    assert equity_curve(trades).taken.tolist()[-2:] == [False, True]

    trades = _timed(full + [("2017-01-05", "2017-02-28", 1.0), ("2017-01-05", "2017-02-28", 1.0)])
    trades.loc[trades.index[-2:], "signal_date"] = pd.to_datetime(["2017-01-04", "2017-01-02"])
    assert equity_curve(trades).taken.tolist()[-2:] == [False, True]
