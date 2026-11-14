"""The shared path simulator for the classical contenders (TRD 9.1, 9.2, D35).

ARIMA, ETS and GARCH each give a daily mean and volatility of log returns for the next
LABEL_WINDOW_DAYS; `hit_probability` turns them into P(target before stop) by simulating
SIM_PATHS paths of daily closes. Both barriers are checked on closes, because simulated
paths have no intraday highs: a close at or above the target is a hit, a close at or below
the stop is a loss, and a path that does neither is a timeout. The trade rule exits at the
target intraday, so this understates hits slightly; the bake-off report says so.

Barriers come from the trade rule (`trade_barriers`): risk = ATR / price clipped to
[RISK_MIN_PCT, RISK_MAX_PCT], stop = -risk, target = +RR_MULTIPLE x risk, in log terms. The
signal close stands in for the next open, which is not known on the signal date.

Draws use `numpy.random.default_rng(SEED)` for every event, so a probability depends only
on its own inputs, not on which other events are predicted with it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from core.trade_rule import wilder_atr
from data.db import QuarantinedTickerError, UnknownTickerError, get_ohlcv


def shocks(rng: np.random.Generator, shape: tuple[int, int], df: float | None = None) -> np.ndarray:
    """Unit-variance shocks: standard normal, or Student-t with `df` > 2 scaled to unit
    variance."""
    if df is None:
        return rng.standard_normal(shape)
    if not df > 2:
        raise ValueError(f"Student-t shocks need df > 2 for a finite variance; got df={df}")
    return rng.standard_t(df, shape) * np.sqrt((df - 2) / df)


def first_hits(cum: np.ndarray, up: float, down: float) -> np.ndarray:
    """Per path (row of cumulative log returns): True when the target is reached on a
    close before the stop is."""
    never = cum.shape[1]
    hit_up, hit_down = cum >= up, cum <= -down
    first_up = np.where(hit_up.any(axis=1), hit_up.argmax(axis=1), never)
    first_down = np.where(hit_down.any(axis=1), hit_down.argmax(axis=1), never)
    return first_up < first_down


def _per_day(value, n_days: int, what: str) -> np.ndarray:
    arr = np.asarray(value, dtype="float64")
    if arr.ndim == 0:
        return np.full(n_days, float(arr))
    if arr.shape != (n_days,):
        raise ValueError(f"{what} must be a number or have length n_days ({n_days}); "
                         f"got length {len(arr)}")
    return arr


def hit_probability(sigma, up: float, down: float, *, mu=0.0, df: float | None = None,
                    n_paths: int | None = None, n_days: int | None = None,
                    seed: int | None = None, return_paths: bool = False):
    """Share of simulated paths whose close reaches `up` (log distance to the target)
    before `-down` (log distance to the stop) within `n_days`.

    `sigma` and `mu` are the daily standard deviation and mean of log returns, as numbers
    or one value per day. `n_days` defaults to the length of an array `sigma`, else
    LABEL_WINDOW_DAYS; `n_paths` to SIM_PATHS; `seed` to SEED."""
    if n_days is None:
        n_days = len(sigma) if np.ndim(sigma) else config.LABEL_WINDOW_DAYS
    n_paths = config.SIM_PATHS if n_paths is None else n_paths
    s, m = _per_day(sigma, n_days, "sigma"), _per_day(mu, n_days, "mu")
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    cum = np.cumsum(m + s * shocks(rng, (n_paths, n_days), df), axis=1)
    if return_paths:
        return cum
    return float(first_hits(cum, up, down).mean())


def trade_barriers(ohlcv: pd.DataFrame, signal_date) -> tuple[float, float]:
    """(up, down): log distances from the signal close to the target and to the stop,
    from bars up to `signal_date` only. NaN when the ATR is not yet defined."""
    day = pd.Timestamp(signal_date)
    history = ohlcv.loc[:day]
    atr = wilder_atr(history).iloc[-1]
    close = float(history["close"].iloc[-1])
    if not np.isfinite(atr) or close <= 0:
        return float("nan"), float("nan")
    risk = float(np.clip(atr / close * 100, config.RISK_MIN_PCT, config.RISK_MAX_PCT)) / 100
    return float(np.log(1 + config.RR_MULTIPLE * risk)), float(-np.log(1 - risk))


def trailing_log_returns(ohlcv: pd.DataFrame, signal_date, n: int) -> pd.Series:
    """The last `n` daily close-to-close log returns ending on `signal_date` (fewer when
    the history is shorter). Raises KeyError when the date has no bar."""
    day = pd.Timestamp(signal_date)
    if day not in ohlcv.index:
        raise KeyError(f"no bar on {day.date()}")
    returns = np.log(ohlcv["close"].loc[:day]).diff().dropna()
    return returns.iloc[-n:]


class PathContender:
    """What ARIMA, ETS and GARCH share (D35): read the event's prices up to its signal date,
    take the history the model needs, get a daily mean and volatility path from `path`,
    and simulate. `fit` stores the training hit rate, which is the probability whenever a
    path cannot be made: unreadable ticker, no bar on the date, a history shorter than
    GARCH_WINDOW, no ATR yet, or a failed fit.

    Subclasses set `name` and `search_space`, keep their parameters in `self.params`, and
    implement `path(history) -> (mu, sigma, df)`, raising ValueError, ArithmeticError or
    LinAlgError when the model cannot be fitted. `history` defaults to the trailing
    GARCH_WINDOW daily log returns."""

    name = "path_contender"
    search_space = None

    def __init__(self, reader=None, **params):
        self.reader, self.params = reader, params
        self.hit_rate: float | None = None

    def history(self, ohlcv: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
        return trailing_log_returns(ohlcv, day, config.GARCH_WINDOW)

    def path(self, history: pd.Series):
        raise NotImplementedError

    def fit(self, events: pd.DataFrame, asof: pd.Timestamp) -> None:
        if events.empty:
            raise ValueError(f"{self.name}: no events to fit on")
        self.hit_rate = float(events["label"].mean())

    def probability(self, ohlcv: pd.DataFrame, day: pd.Timestamp) -> float:
        history = self.history(ohlcv, day)
        if len(history) < config.GARCH_WINDOW:
            return self.hit_rate
        up, down = trade_barriers(ohlcv, day)
        if not np.isfinite(up):
            return self.hit_rate
        try:
            mu, sigma, df = self.path(history)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return self.hit_rate
        return hit_probability(sigma, up, down, mu=mu, df=df)

    def predict_proba(self, events: pd.DataFrame) -> pd.Series:
        if self.hit_rate is None:
            raise RuntimeError(f"{self.name}: call fit before predict_proba")
        read = self.reader or get_ohlcv
        values = []
        for ticker, signal_date in zip(events["ticker"], events["signal_date"]):
            day = pd.Timestamp(signal_date)
            try:
                ohlcv = read(ticker, None, day.date(), day.date())
            except (QuarantinedTickerError, UnknownTickerError):
                values.append(self.hit_rate)
                continue
            values.append(self.probability(ohlcv, day) if day in ohlcv.index else self.hit_rate)
        return pd.Series(values, index=events.index, dtype="float64", name="proba")

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"name": self.name, "params": self.params,
                                          "hit_rate": self.hit_rate}, sort_keys=True) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(**data["params"])
        model.hit_rate = data["hit_rate"]
        return model
