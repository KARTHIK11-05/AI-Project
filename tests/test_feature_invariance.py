"""Task 1.11: the universal lookahead check on every public feature function (plan,
"one universal lookahead test"; TRD 7.1).

For sampled dates t, a feature computed from data ending at t must equal the same feature
at t computed from the full series. Frame functions compare every row up to t; list
functions compare the truncated result with the full result filtered by `asof=t`.
"""
import inspect

import numpy as np
import pytest

import config
import features
from conftest import (ROOT, assert_asof_invariant, assert_frame_invariant, sample_dates,
                      synthetic_ohlcv)
from features import FEATURE_FUNCTIONS, FRAME

pytestmark = pytest.mark.phase1

N_TICKERS, N_DATES = 20, 5


def _check(name: str, ohlcv, dates, vol_forecast=None) -> None:
    func, shape = FEATURE_FUNCTIONS[name]
    if name == "ml_features.indicator_vector":
        def vector(df):
            return func(df, vol_forecast=vol_forecast, garch_dates=dates)
        vector.__name__ = name
        assert_frame_invariant(vector, ohlcv, dates)
    elif shape == FRAME:
        assert_frame_invariant(func, ohlcv, dates)
    else:
        assert_asof_invariant(func, ohlcv, dates)


def _trailing_std(returns, horizon):
    return float(returns.std() * np.sqrt(horizon) * 100)


def test_every_public_feature_function_is_registered():
    """A new feature cannot be added without joining the suite."""
    public = set()
    for module_name in features.FEATURE_MODULES:
        module = getattr(features, module_name)
        public |= {f"{module_name}.{name}" for name, obj in vars(module).items()
                   if inspect.isfunction(obj) and not name.startswith("_")
                   and obj.__module__ == module.__name__}
    assert public == set(FEATURE_FUNCTIONS) | set(features.NOT_FEATURES)
    assert not set(FEATURE_FUNCTIONS) & set(features.NOT_FEATURES)
    for func, shape in FEATURE_FUNCTIONS.values():
        assert shape in (features.FRAME, features.ASOF)
        assert ("asof" in inspect.signature(func).parameters) == (shape == features.ASOF)


def test_every_features_module_is_covered():
    on_disk = {p.stem for p in (ROOT / "features").glob("*.py") if p.stem != "__init__"}
    assert on_disk == set(features.FEATURE_MODULES) | set(features.OTHER_MODULES)


@pytest.mark.parametrize("name", sorted(FEATURE_FUNCTIONS))
def test_features_truncation_invariant_on_synthetic_data(name):
    df = synthetic_ohlcv(n=config.GARCH_WINDOW + 100, seed=31, vol=0.022)
    _check(name, df, sample_dates(df, n=5, skip=60), vol_forecast=_trailing_std)


def test_suite_catches_a_lookahead():
    """The check is not vacuous: a feature that peeks one day ahead fails it."""
    df = synthetic_ohlcv(n=300, seed=37)

    def peeking(ohlcv):
        return ohlcv["close"].shift(-1).rename("next_close")

    with pytest.raises(AssertionError):
        assert_frame_invariant(peeking, df, sample_dates(df))


@pytest.fixture(scope="module")
def real_frames():
    from datetime import date

    from data.db import get_ohlcv, lake_tickers, quarantine_reasons

    tickers = sorted(t for t in lake_tickers()
                     if t != config.BENCHMARK_TICKER and not quarantine_reasons(t))
    if len(tickers) < N_TICKERS:
        pytest.fail("the lake has too few usable tickers: run the downloader and quality gate")
    rng = np.random.default_rng(config.SEED)
    today = date.today()
    frames = []
    for ticker in sorted(rng.choice(tickers, size=N_TICKERS, replace=False)):
        df = get_ohlcv(ticker, None, today, today)
        positions = np.sort(rng.choice(np.arange(60, len(df)), size=N_DATES, replace=False))
        frames.append((ticker, df, [df.index[i] for i in positions]))
    return frames


@pytest.mark.slow
@pytest.mark.gate
@pytest.mark.parametrize("name", sorted(FEATURE_FUNCTIONS))
def test_all_features_truncation_invariant(name, real_frames):
    """20 real tickers, 5 sampled dates each; the GARCH column uses the real fit."""
    from models.volatility import garch_vol_forecast

    for ticker, df, dates in real_frames:
        try:
            _check(name, df, dates, vol_forecast=garch_vol_forecast)
        except AssertionError as exc:
            raise AssertionError(f"{name} looks ahead on {ticker}: {exc}") from None
