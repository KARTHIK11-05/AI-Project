"""The zero-drift GARCH(1,1) contender (TRD 9.1, D35): a pure-volatility benchmark.

For each event it reads the ticker's prices up to the signal date, fits GARCH(1,1) with
zero mean to the trailing GARCH_WINDOW daily log returns, forecasts the daily volatility for
the next LABEL_WINDOW_DAYS and simulates paths with zero drift (`models.path_sim`). The
probability is the share of paths that close at or above the target before closing at or
below the stop. The only tuned choice is the error distribution, normal or Student-t.

`fit` learns nothing but the training hit rate, which is the fallback probability when the
ticker cannot be read, has no bar on the signal date, has fewer than GARCH_WINDOW returns,
has no ATR yet, or the GARCH fit fails.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from data.db import QuarantinedTickerError, UnknownTickerError, get_ohlcv
from models.path_sim import hit_probability, trade_barriers, trailing_log_returns
from models.volatility import garch_variance_path


class GarchContender:
    name = "garch"

    @staticmethod
    def search_space(trial) -> dict:
        return {"dist": trial.suggest_categorical("dist", list(config.GARCH_DISTS))}

    def __init__(self, reader=None, *, dist: str | None = None):
        dist = config.GARCH_DEFAULT_DIST if dist is None else dist
        if dist not in config.GARCH_DISTS:
            raise ValueError(f"garch: dist must be one of {config.GARCH_DISTS}; got {dist!r}")
        self.reader, self.dist = reader, dist
        self.hit_rate: float | None = None

    def fit(self, events: pd.DataFrame, asof: pd.Timestamp) -> None:
        if events.empty:
            raise ValueError("garch: no events to fit on")
        self.hit_rate = float(events["label"].mean())

    def _probability(self, ohlcv: pd.DataFrame, day: pd.Timestamp) -> float:
        returns = trailing_log_returns(ohlcv, day, config.GARCH_WINDOW)
        if len(returns) < config.GARCH_WINDOW:
            return self.hit_rate
        up, down = trade_barriers(ohlcv, day)
        if not np.isfinite(up):
            return self.hit_rate
        try:
            sigma, df = garch_variance_path(returns, config.LABEL_WINDOW_DAYS, self.dist)
        except (ValueError, np.linalg.LinAlgError):
            return self.hit_rate
        return hit_probability(sigma, up, down, mu=0.0, df=df)

    def predict_proba(self, events: pd.DataFrame) -> pd.Series:
        if self.hit_rate is None:
            raise RuntimeError("garch: call fit before predict_proba")
        read = self.reader or get_ohlcv
        values = []
        for ticker, signal_date in zip(events["ticker"], events["signal_date"]):
            day = pd.Timestamp(signal_date)
            try:
                ohlcv = read(ticker, None, day.date(), day.date())
            except (QuarantinedTickerError, UnknownTickerError):
                values.append(self.hit_rate)
                continue
            values.append(self._probability(ohlcv, day) if day in ohlcv.index else self.hit_rate)
        return pd.Series(values, index=events.index, dtype="float64", name="proba")

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"name": self.name, "dist": self.dist,
                                          "hit_rate": self.hit_rate}, sort_keys=True) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "GarchContender":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(dist=data["dist"])
        model.hit_rate = data["hit_rate"]
        return model
