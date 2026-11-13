"""Task 1.10: the GARCH(1,1) volatility forecast behind the garch_vol feature (TRD 7.1, 9.2)."""
import numpy as np
import pandas as pd
import pytest

import config
from features import ml_features as mf
from models import volatility


def _garch_returns(n: int, seed: int, omega=0.02, alpha=0.08, beta=0.9) -> pd.Series:
    """Daily log returns from a known GARCH(1,1) process (in fractions, not percent)."""
    rng = np.random.default_rng(seed)
    var = omega / (1 - alpha - beta)
    out = np.empty(n)
    for t in range(n):
        out[t] = rng.normal(0, np.sqrt(var))
        var = omega + alpha * out[t] ** 2 + beta * var
    return pd.Series(out / 100, index=pd.bdate_range("2020-01-01", periods=n))


def test_forecast_is_positive_and_finite():
    vol = volatility.garch_vol_forecast(_garch_returns(config.GARCH_WINDOW, 1), 20)
    assert np.isfinite(vol) and vol > 0


def test_forecast_tracks_the_true_volatility():
    # Unconditional daily variance 0.02 / 0.02 = 1 (%^2), so 20-day volatility is near sqrt(20).
    vols = [volatility.garch_vol_forecast(_garch_returns(config.GARCH_WINDOW, s), 20)
            for s in range(5)]
    assert np.median(vols) == pytest.approx(np.sqrt(20), rel=0.35)


def test_doubling_returns_doubles_the_forecast():
    r = _garch_returns(config.GARCH_WINDOW, 2)
    one, two = volatility.garch_vol_forecast(r, 20), volatility.garch_vol_forecast(2 * r, 20)
    assert two == pytest.approx(2 * one, rel=0.02)


def test_forecast_is_deterministic():
    r = _garch_returns(config.GARCH_WINDOW, 3)
    assert volatility.garch_vol_forecast(r, 20) == volatility.garch_vol_forecast(r, 20)


def test_too_few_returns_give_nan():
    assert np.isnan(volatility.garch_vol_forecast(_garch_returns(config.GARCH_WINDOW - 1, 4), 20))


def test_nan_in_window_gives_nan():
    r = _garch_returns(config.GARCH_WINDOW, 5)
    r.iloc[10] = np.nan
    assert np.isnan(volatility.garch_vol_forecast(r, 20))


def test_plugs_into_the_indicator_vector():
    r = _garch_returns(config.GARCH_WINDOW + 5, 6)
    close = 100 * np.exp(r.fillna(0).cumsum())
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1000}, index=r.index.rename("date"))
    day = df.index[-1]
    col = mf.indicator_vector(df, vol_forecast=volatility.garch_vol_forecast,
                              garch_dates=[day])["garch_vol_20"]
    returns = np.log(df["close"]).diff().iloc[-config.GARCH_WINDOW:]
    assert col.loc[day] == pytest.approx(volatility.garch_vol_forecast(returns, 20))
