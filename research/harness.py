"""The backtest harness (TRD 8). Written once in Phase 1 and frozen: every model, future
challengers included, is measured by this code.

Folds (TRD 8.1) are expanding and purged. Fold k trains on everything from DATA_START up to
the start of regime k and tests on regime k (`config.REGIMES`); the holdout is a fifth fold
that is returned only on request. Windows are half-open: a start is included, an end is not.

Purge: the last PURGE_DAYS trading days before a test start are dropped from training,
because their labels look into the test period, and so is any row whose stored exit date is
on or after the test start. Inside the training window the last VALIDATION_FRACTION of
trading days is the validation slice for tuning and the threshold; the fit rows before it are
purged against it the same way.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import NamedTuple

import pandas as pd

import config
from data.db import get_ohlcv


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold. Every window is [start, end)."""
    name: str                       # fold1 .. fold4, holdout
    regime: str                     # the regime tested
    train_start: pd.Timestamp
    fit_end: pd.Timestamp           # fit rows signal before this (purged against validation)
    validation_start: pd.Timestamp
    train_end: pd.Timestamp         # training rows signal before this (purged against test)
    test_start: pd.Timestamp
    test_end: pd.Timestamp | None   # None: to the end of the data (holdout)


class FoldSplit(NamedTuple):
    fit: pd.DataFrame           # training rows before the validation slice, purged
    validation: pd.DataFrame    # last VALIDATION_FRACTION of the training window
    train: pd.DataFrame         # fit + validation + the rows the inner purge dropped
    test: pd.DataFrame


def _trading_days(reader) -> pd.DatetimeIndex:
    read = reader or get_ohlcv
    today = date.today()
    return pd.DatetimeIndex(read(config.BENCHMARK_TICKER, None, today, today).index)


def _back(days: pd.DatetimeIndex, start: pd.Timestamp, n: int) -> pd.Timestamp:
    """The trading day n trading days before the first trading day on or after `start`."""
    i = int(days.searchsorted(start))
    if i >= len(days):
        raise ValueError(f"the trading days end ({days[-1].date()}) before {start.date()}")
    if i - n < 1:
        raise ValueError(f"not enough trading days before {start.date()} to purge {n}")
    return days[i - n]


def make_folds(trading_days=None, *, include_holdout: bool = False, reader=None) -> list[Fold]:
    """The four expanding folds of TRD 8.1, and the holdout when asked for.

    `trading_days` is the market calendar used to count the purge; by default it is the
    benchmark's dates, read through `get_ohlcv` (or `reader`)."""
    days = pd.DatetimeIndex(trading_days if trading_days is not None
                            else _trading_days(reader)).sort_values()
    starts = [(name, pd.Timestamp(start)) for name, start in config.REGIMES]
    train_start = starts[0][1]
    folds = []
    for k in range(1, len(starts)):
        name, test_start = starts[k]
        holdout = k == len(starts) - 1
        if holdout and not include_holdout:
            break
        train_end = _back(days, test_start, config.PURGE_DAYS)
        window = days[(days >= train_start) & (days < train_end)]
        validation_start = window[int(len(window) * (1 - config.VALIDATION_FRACTION))]
        folds.append(Fold(
            name="holdout" if holdout else f"fold{k}",
            regime=name,
            train_start=train_start,
            fit_end=_back(days, validation_start, config.PURGE_DAYS),
            validation_start=validation_start,
            train_end=train_end,
            test_start=test_start,
            test_end=None if holdout else starts[k + 1][1],
        ))
    return folds


def split_fold(events: pd.DataFrame, fold: Fold) -> FoldSplit:
    """The fold's fit, validation, training and test rows, in the caller's row order."""
    missing = {"signal_date", "exit_date"} - set(events.columns)
    if missing:
        raise ValueError(f"events need columns {sorted(missing)}")
    signal, exit_ = events["signal_date"], events["exit_date"]
    train = ((signal >= fold.train_start) & (signal < fold.train_end)
             & (exit_ < fold.test_start))
    validation = train & (signal >= fold.validation_start)
    fit = train & (signal < fold.fit_end) & (exit_ < fold.validation_start)
    test = signal >= fold.test_start
    if fold.test_end is not None:
        test &= signal < fold.test_end
    return FoldSplit(events[fit], events[validation], events[train], events[test])
