"""Native forecasting metrics and the GARCH ablation (PRD 4, TRD 9.2, D40; Task 2.10).

These answer "is it a good forecaster", beside the main question "does it pick better
trades". For each event, a classical contender's own `path` is asked at the signal date,
from prices read with that date as the as-of date, for the next days' mean and volatility
of log returns. For each horizon h in NATIVE_HORIZONS the forecast h-day return is the sum
of the first h daily means and the forecast h-day variance the sum of the first h daily
variances. They are scored against what followed: the actual h-day log return from the
signal close and the realised variance (sum of squared daily log returns over those days).

- MAE against a random walk (ARIMA, ETS): the walk forecasts a zero return; the ratio below
  1 means the model beats it.
- QLIKE against realised variance (GARCH): mean of RV/F - log(RV/F) - 1, zero for a perfect
  forecast; rows with no realised movement are left out. A naive forecast, the trailing
  GARCH_WINDOW sample variance times h, is scored beside it.

The ablation runs XGBoost with and without the GARCH feature through the same bake-off call,
so both are scored on the same events with the same parameters per fold.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

import config
from data.db import QuarantinedTickerError, UnknownTickerError, get_ohlcv
from models.contenders.xgb import XGBContender
from research.bakeoff import BakeoffResult, PerFold, run_bakeoff
from research.harness import Fold

FORECAST_COLUMNS = ("event_id", "ticker", "signal_date", "model", "horizon", "forecast_return",
                    "forecast_variance", "naive_variance", "actual_return", "realised_variance")
TABLE_COLUMNS = ["model", "horizon", "n", "mae", "mae_random_walk", "mae_ratio", "qlike",
                 "qlike_naive"]


def mae_vs_random_walk(actual: pd.Series, forecast: pd.Series) -> dict:
    """MAE of the forecast, MAE of a zero-return random walk, and their ratio."""
    a, f = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    mae, walk = float(np.mean(np.abs(a - f))), float(np.mean(np.abs(a)))
    return {"mae": mae, "mae_random_walk": walk, "ratio": mae / walk if walk else float("nan")}


def qlike(forecast_var: pd.Series, realised_var: pd.Series) -> float:
    """Mean QLIKE loss, RV/F - log(RV/F) - 1, over rows with RV > 0 and F > 0."""
    f, rv = np.asarray(forecast_var, dtype=float), np.asarray(realised_var, dtype=float)
    keep = (rv > 0) & (f > 0) & np.isfinite(rv) & np.isfinite(f)
    ratio = rv[keep] / f[keep]
    return float(np.mean(ratio - np.log(ratio) - 1)) if keep.any() else float("nan")


def forecast_rows(model, events: pd.DataFrame, *, reader=None,
                  scoring_asof: date | None = None) -> pd.DataFrame:
    """One row per event and horizon with the model's forecast and what followed. Events
    with too little history, a failed fit, or too few later bars for a horizon are left
    out. Forecasts read prices with the signal date as the as-of date; scoring reads them
    with `scoring_asof` (default today)."""
    read = reader or get_ohlcv
    later = scoring_asof or date.today()
    horizons = config.NATIVE_HORIZONS
    rows = []
    for event_id, ticker, signal_date in zip(events["event_id"], events["ticker"],
                                             events["signal_date"]):
        day = pd.Timestamp(signal_date)
        try:
            past = read(ticker, None, day.date(), day.date())
        except (QuarantinedTickerError, UnknownTickerError):
            continue
        if day not in past.index:
            continue
        history = model.history(past, day)
        if len(history) < config.GARCH_WINDOW:
            continue
        try:
            mu, sigma, _ = model.path(history)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
        sigma = np.asarray(sigma, dtype=float)
        mu = np.broadcast_to(np.asarray(mu, dtype=float), sigma.shape)    # GARCH: one 0.0
        returns = np.log(past["close"]).diff().dropna().iloc[-config.GARCH_WINDOW:]
        naive = float(returns.var(ddof=1))
        close = read(ticker, None, later, later)["close"]
        i = close.index.get_loc(day)
        daily = np.log(close).diff()
        for h in horizons:
            if i + h >= len(close) or h > len(mu):
                continue
            rows.append({
                "event_id": event_id, "ticker": ticker, "signal_date": day, "model": model.name,
                "horizon": h,
                "forecast_return": float(np.sum(mu[:h])),
                "forecast_variance": float(np.sum(np.asarray(sigma[:h]) ** 2)),
                "naive_variance": naive * h,
                "actual_return": float(np.log(close.iloc[i + h] / close.iloc[i])),
                "realised_variance": float((daily.iloc[i + 1: i + h + 1] ** 2).sum()),
            })
    return pd.DataFrame(rows, columns=list(FORECAST_COLUMNS))


def native_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per model and horizon (sorted): count, MAE, random-walk MAE, their ratio, QLIKE and
    the naive forecast's QLIKE."""
    out = []
    for (model, horizon), g in rows.groupby(["model", "horizon"], sort=True):
        m = mae_vs_random_walk(g["actual_return"], g["forecast_return"])
        out.append([model, int(horizon), len(g), m["mae"], m["mae_random_walk"], m["ratio"],
                    qlike(g["forecast_variance"], g["realised_variance"]),
                    qlike(g["naive_variance"], g["realised_variance"])])
    return pd.DataFrame(out, columns=TABLE_COLUMNS)


def garch_ablation(events: pd.DataFrame, folds: list[Fold] | None = None, *, reader=None,
                   sample_cap: int | None = None, params: dict | None = None) -> BakeoffResult:
    """XGBoost with and without `garch_vol_20`, same events, same parameters per fold
    (`params`: fold name -> XGBoost parameters, default the config defaults)."""
    params = params or {}
    models = [PerFold("xgb", lambda f: XGBContender(**params.get(f.name, {})), params),
              PerFold("xgb_no_garch",
                      lambda f: XGBContender(use_garch=False, **params.get(f.name, {})), params)]
    return run_bakeoff(models, events, folds, reader=reader, sample_cap=sample_cap)
