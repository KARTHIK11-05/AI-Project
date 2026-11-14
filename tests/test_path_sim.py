"""Task 2.6: the shared path simulator for the classical contenders (TRD 9.1, 9.2, D35)."""
import numpy as np
import pandas as pd
import pytest

import config
from conftest import synthetic_ohlcv
from core.trade_rule import simulate_trade, wilder_atr
from models.path_sim import hit_probability, trade_barriers, trailing_log_returns

pytestmark = pytest.mark.phase2

UP, DOWN = np.log(1.12), -np.log(0.96)


def test_simulator_zero_drift_zero_vol_never_hits():
    assert hit_probability(0.0, UP, DOWN) == 0.0
    assert hit_probability(np.zeros(config.LABEL_WINDOW_DAYS), UP, DOWN, mu=0.0) == 0.0


def test_simulator_strong_drift_almost_always_hits_target():
    assert hit_probability(0.01, UP, DOWN, mu=0.01) > 0.98
    assert hit_probability(0.01, UP, DOWN, mu=-0.01) < 0.01


def test_simulator_matches_closed_form_within_tolerance():
    """A driftless random walk between barriers u above and d below reaches u first with
    probability d / (u + d). Small steps and a long horizon make the discrete walk close to
    that; overshoot and timeouts keep it within 0.02."""
    up, down = 0.10, 0.05
    p = hit_probability(0.004, up, down, n_days=1500, n_paths=10000)
    assert p == pytest.approx(down / (up + down), abs=0.02)
    p2 = hit_probability(0.004, 0.05, 0.05, n_days=1500, n_paths=10000)
    assert p2 == pytest.approx(0.5, abs=0.02)


def test_simulator_deterministic_with_seed():
    a = hit_probability(0.02, UP, DOWN, seed=7)
    assert a == hit_probability(0.02, UP, DOWN, seed=7)
    assert hit_probability(0.02, UP, DOWN) == hit_probability(0.02, UP, DOWN, seed=config.SEED)
    assert hit_probability(0.02, UP, DOWN) == hit_probability(0.02, UP, DOWN)
    assert hit_probability(0.02, UP, DOWN, seed=7) != hit_probability(0.02, UP, DOWN, seed=8)


def test_simulator_defaults_from_config(monkeypatch):
    import models.path_sim as ps
    seen = {}
    real = np.random.default_rng

    def spy(seed):
        seen["seed"] = seed
        return real(seed)
    monkeypatch.setattr(ps.np.random, "default_rng", spy)
    out = ps.hit_probability(0.02, UP, DOWN, return_paths=True)
    assert seen["seed"] == config.SEED
    assert out.shape == (config.SIM_PATHS, config.LABEL_WINDOW_DAYS)


def test_barriers_checked_on_closes_target_before_stop_and_one_per_day():
    """Paths are cumulative closes: the first close at or above the target counts as a
    hit, the first at or below the stop as a loss, and a path that does neither in
    n_days is a timeout (not a hit)."""
    from models.path_sim import first_hits
    cum = np.array([[0.0, 0.2, -0.1],      # target on day 2
                    [-0.1, 0.2, 0.0],      # stop on day 1
                    [0.0, 0.0, 0.0],       # timeout
                    [0.05, 0.1, 0.0]])     # exactly at the target counts
    assert list(first_hits(cum, up=0.1, down=0.1)) == [True, False, False, True]


def test_sigma_and_mu_may_vary_by_day():
    sigma = np.r_[np.zeros(30), np.full(30, 0.05)]
    assert hit_probability(sigma, UP, DOWN) > 0
    assert hit_probability(np.full(60, 0.001), UP, DOWN, mu=np.r_[np.zeros(59), 1.0]) > 0.99
    with pytest.raises(ValueError, match="length"):
        hit_probability(np.zeros(10), UP, DOWN, n_days=60)


def test_student_t_shocks_are_standardised():
    """t shocks are scaled to unit variance, so the same sigma gives the same spread."""
    from models.path_sim import shocks
    z = shocks(np.random.default_rng(1), (200_000, 1), df=5.0)
    assert z.std() == pytest.approx(1.0, abs=0.02)
    with pytest.raises(ValueError, match="df"):
        shocks(np.random.default_rng(1), (10, 1), df=2.0)


def test_trade_barriers_follow_the_trade_rule():
    """Stop and target distances, in log terms, are the trade rule's, with the signal
    close standing in for the next open, which is not known at the signal."""
    ohlcv = synthetic_ohlcv(n=300, seed=3)
    day = ohlcv.index[250]
    up, down = trade_barriers(ohlcv, day)
    atr = wilder_atr(ohlcv.loc[:day]).iloc[-1]
    risk = np.clip(atr / ohlcv.loc[day, "close"] * 100, config.RISK_MIN_PCT, config.RISK_MAX_PCT)
    assert up == pytest.approx(np.log(1 + config.RR_MULTIPLE * risk / 100))
    assert down == pytest.approx(-np.log(1 - risk / 100))
    assert trade_barriers(ohlcv.loc[:day], day) == (up, down)        # uses data to day only
    t = simulate_trade(ohlcv, day)
    assert t.risk_pct == pytest.approx(risk, abs=1.0)                # close vs next open


def test_trade_barriers_nan_without_enough_bars():
    ohlcv = synthetic_ohlcv(n=30, seed=3)
    up, down = trade_barriers(ohlcv, ohlcv.index[5])
    assert np.isnan(up) and np.isnan(down)


def test_trailing_log_returns_end_at_the_signal_date():
    ohlcv = synthetic_ohlcv(n=700, seed=4)
    day = ohlcv.index[600]
    r = trailing_log_returns(ohlcv, day, 500)
    assert len(r) == 500 and r.index[-1] == day
    expected = np.log(ohlcv["close"]).diff().loc[:day].iloc[-500:]
    pd.testing.assert_series_equal(r, expected, check_names=False)
    short = trailing_log_returns(ohlcv, ohlcv.index[100], 500)
    assert len(short) == 100 and short.index[-1] == ohlcv.index[100]
    with pytest.raises(KeyError):
        trailing_log_returns(ohlcv, pd.Timestamp("1999-01-01"), 500)
