"""GARCH(1,1) volatility forecast (TRD 7.1, 9.2).

Used as the `garch_vol_<horizon>` feature: the feature builder in `features/ml_features.py`
cannot import `arch` (PRD section 3, rule 4), so the caller passes `garch_vol_forecast` in.
The GARCH contender (Task 2.6) and the ARIMA path simulation reuse the same fit.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

import config


def garch_vol_forecast(log_returns: pd.Series, horizon: int) -> float:
    """Volatility over the next `horizon` days, in percent, from a GARCH(1,1) fit.

    `log_returns` are daily log returns (fractions) ending at the as-of date; the fit uses
    the last GARCH_WINDOW of them, scaled to percent, with a constant mean and normal errors.
    The result is the square root of the summed daily variance forecasts. Returns NaN when
    there are fewer than GARCH_WINDOW returns, any of them is missing, or the fit fails.
    """
    r = np.asarray(log_returns, dtype=float)[-config.GARCH_WINDOW:] * 100
    if len(r) < config.GARCH_WINDOW or not np.isfinite(r).all():
        return float("nan")
    model = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")           # convergence notes; checked below
            fit = model.fit(disp="off", show_warning=False)
        variance = fit.forecast(horizon=horizon, reindex=False).variance.to_numpy()[-1]
    except (ValueError, np.linalg.LinAlgError):
        return float("nan")
    vol = float(np.sqrt(variance.sum()))
    return vol if np.isfinite(vol) else float("nan")
