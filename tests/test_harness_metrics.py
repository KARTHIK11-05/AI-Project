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
    dates = pd.to_datetime(dates) if dates is not None else pd.bdate_range("2017-01-02", periods=n)
    return pd.DataFrame({
        "event_id": [f"T:{i}" for i in range(n)],
        "ticker": "T",
        "signal_date": dates,
        "regime": regimes if regimes is not None else ["2017-18"] * n,
        "r_multiple": np.asarray(r, dtype=float),
        "return_pct": np.asarray(roi if roi is not None else np.asarray(r) * 4.5, dtype=float),
        "days_held": days if days is not None else [10] * n,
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
