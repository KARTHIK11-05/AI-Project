"""The ETS contender (TRD 9.1, D37): exponential smoothing of log price, own error variance.

For each event, statsforecast's AutoETS with additive errors and an additive trend (model
"AAN"), plain or damped (the tuned choice), is fitted to the trailing GARCH_WINDOW daily log
closes ending at the signal date. The daily drift of the simulated paths is the step-by-step
change of its mean forecast, starting from the last log close; the daily variance is the
step-by-step change of its forecast variance, read off its own ETS_INTERVAL_LEVEL interval
(negative steps, which a damped model can give, count as zero). `models.path_sim` turns
them into P(target before stop) on closes. Reading, fallbacks and saving come from
`models.path_sim.PathContender`.
"""
from __future__ import annotations

import warnings
from statistics import NormalDist

import numpy as np
import pandas as pd
from statsforecast.models import AutoETS

import config
from models.path_sim import PathContender


class EtsContender(PathContender):
    name = "ets"

    @staticmethod
    def search_space(trial) -> dict:
        return {"form": trial.suggest_categorical("form", list(config.ETS_FORMS))}

    def __init__(self, reader=None, *, form: str | None = None):
        form = config.ETS_DEFAULT_FORM if form is None else form
        if form not in config.ETS_FORMS:
            raise ValueError(f"ets: form must be one of {config.ETS_FORMS}; got {form!r}")
        super().__init__(reader, form=form)

    @property
    def form(self) -> str:
        return self.params["form"]

    def history(self, ohlcv: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
        if day not in ohlcv.index:
            raise KeyError(f"no bar on {day.date()}")
        return np.log(ohlcv["close"].loc[:day]).iloc[-config.GARCH_WINDOW:]

    def path(self, history: pd.Series):
        y = np.asarray(history, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("ets: log prices must be finite")
        level = config.ETS_INTERVAL_LEVEL
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = AutoETS(model="AAN", damped=self.form == "damped").forecast(
                y=y, h=config.LABEL_WINDOW_DAYS, level=[level])
        mean = np.asarray(fc["mean"], dtype=float)
        sd = (np.asarray(fc[f"hi-{level}"], dtype=float) - mean) / NormalDist().inv_cdf(0.5 + level / 200)
        if not (np.isfinite(mean).all() and np.isfinite(sd).all()):
            raise ValueError("ets: forecast is not finite")
        mu = np.diff(np.r_[y[-1], mean])
        sigma = np.sqrt(np.maximum(np.diff(np.r_[0.0, sd ** 2]), 0.0))
        return mu, sigma, None
