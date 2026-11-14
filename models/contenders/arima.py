"""The ARIMA contender (TRD 9.1, D36): ARIMA mean, GARCH variance, shared simulator.

For each event, statsforecast's AutoARIMA (non-seasonal, order search bounded by `max_p`
and `max_q`) is fitted to the trailing GARCH_WINDOW daily log returns ending at the signal
date. Its 60-day mean forecast is the daily drift of the simulated paths; the daily
volatility is a zero-mean GARCH(1,1) forecast fitted to the ARIMA's in-sample residuals over
the same returns. `models.path_sim` turns them into P(target before stop) on closes.
Reading, fallbacks and saving come from `models.path_sim.PathContender`.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsforecast.models import AutoARIMA

import config
from models.base import suggest
from models.path_sim import PathContender
from models.volatility import garch_variance_path


class ArimaContender(PathContender):
    name = "arima"

    @staticmethod
    def search_space(trial) -> dict:
        return suggest(trial, config.ARIMA_SEARCH)

    def __init__(self, reader=None, **params):
        unknown = set(params) - {n for n, _ in config.ARIMA_DEFAULTS}
        if unknown:
            raise TypeError(f"arima: unknown parameter(s) {sorted(unknown)}")
        super().__init__(reader, **{**dict(config.ARIMA_DEFAULTS), **params})

    def path(self, history: pd.Series):
        y = np.asarray(history, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("arima: returns must be finite")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = AutoARIMA(max_p=int(self.params["max_p"]), max_q=int(self.params["max_q"]),
                           seasonal=False).forecast(y=y, h=config.LABEL_WINDOW_DAYS, fitted=True)
        mu = np.asarray(fc["mean"], dtype=float)
        residuals = y - np.asarray(fc["fitted"], dtype=float)
        residuals = residuals[np.isfinite(residuals)]
        if not np.isfinite(mu).all() or len(residuals) < config.GARCH_WINDOW // 2:
            raise ValueError("arima: forecast or residuals are not usable")
        sigma, _ = garch_variance_path(pd.Series(residuals), config.LABEL_WINDOW_DAYS, "normal")
        return mu, sigma, None
