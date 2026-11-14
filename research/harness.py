"""The backtest harness (TRD 8). Written once in Phase 1 and frozen: every model, future
challengers included, is measured by this code.

Folds (TRD 8.1) are expanding and purged. Fold k trains on everything from DATA_START up to
the start of regime k and tests on regime k (`config.REGIMES`); the holdout is a fifth fold
that is returned only on request. Windows are half-open: a start is included, an end is not.
The holdout ends LABEL_WINDOW_DAYS + 1 trading days before the calendar's last day, so every
signal it scores has had time to resolve; the event table must reach the same date. It trains
as of HOLDOUT_START but scores only from `score_start`, LABEL_WINDOW_DAYS trading days later:
a fold 4 trade can exit as late as that day's open, so no holdout outcome shares a price with
a fold 4 outcome (D28). For folds 1-4 `score_start` is the test start.

Purge: the last PURGE_DAYS trading days before a test start are dropped from training,
because their labels look into the test period, and so is any row whose stored exit date is
on or after the test start. Inside the training window the last VALIDATION_FRACTION of
trading days is the validation slice for tuning and the threshold; the fit rows before it are
purged against it the same way.

Simulation (TRD 8.2, D27), the same for every model, with no branch on which model it is:
1. fit on the fit rows, as of the day before the validation slice;
2. predict the validation slice one signal date at a time, each inside
   `data.db.simulated_asof(date)`, so any price read past that date raises;
3. choose the threshold from the validation predictions and their stored R alone;
4. refit on all training rows, as of the day before the test start;
5. predict the test period the same way, date by date;
6. settle every test event at or above the threshold with `core.trade_rule.simulate_trade`
   on prices read up to the table's last exit date.
Fits run inside `simulated_asof(asof)` as well. `predict_proba` never sees a trade column.

Metrics (TRD 8.3) treat every trade independently, overall and per regime: trade count,
win rate (R > 0, so a timeout counts by its realised R), expectancy in R, mean ROI%, median
days held, and the BOOTSTRAP_LEVEL interval of expectancy from BOOTSTRAP_DRAWS resamples of
whole calendar months (by signal date), because trades cluster in time.

Drawdown comes from a separate equity curve (TRD 8.2, D27): trades open in entry-date order,
each risking EQUITY_RISK_PCT of the closed-trade equity when it opens, and a trade is skipped
while EQUITY_MAX_OPEN trades are open (a trade holds its slot through its exit date). Profit
and loss is booked on the exit date. Skipped trades still count in every per-trade metric.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from datetime import date
from typing import NamedTuple

import numpy as np
import pandas as pd

import config
from core.trade_rule import simulate_trade
from data.db import get_ohlcv, simulated_asof
from features.events import TRADE_COLUMNS, event_table_hash
from models.base import SetupModel

ONE_DAY = pd.Timedelta(days=1)
_IDENTITY = ["event_id", "ticker", "signal_date", "regime"]


class HarnessError(Exception):
    """The inputs or a model's output break the harness's contract."""


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold. Every window is [start, end)."""
    name: str                       # fold1 .. fold4, holdout
    regime: str                     # the regime tested
    train_start: pd.Timestamp
    fit_end: pd.Timestamp           # fit rows signal before this (purged against validation)
    validation_start: pd.Timestamp
    train_end: pd.Timestamp         # training rows signal before this (purged against test)
    test_start: pd.Timestamp        # training is purged against this; fit as of the day before
    score_start: pd.Timestamp       # first signal scored: test_start, holdout + LABEL_WINDOW_DAYS
    test_end: pd.Timestamp | None   # holdout: where the last complete label window ends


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
        score_start, test_end = test_start, (starts[k + 1][1] if not holdout else None)
        if holdout:
            ahead = days[days >= test_start]
            if len(ahead) <= 2 * config.LABEL_WINDOW_DAYS + 1:
                raise ValueError(f"the trading days end ({days[-1].date()}) too soon after "
                                 f"{test_start.date()} to score the holdout")
            score_start = ahead[config.LABEL_WINDOW_DAYS]
            test_end = days[-(config.LABEL_WINDOW_DAYS + 1)]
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
            score_start=score_start,
            test_end=test_end,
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
    test = signal >= fold.score_start
    if fold.test_end is not None:
        test &= signal < fold.test_end
    return FoldSplit(events[fit], events[validation], events[train], events[test])


# --- simulation (Task 1.16) ---------------------------------------------------------

@dataclass(frozen=True)
class FoldResult:
    fold: Fold
    threshold: float
    n_fit: int
    n_validation: int
    n_train: int
    n_test: int
    n_taken: int


@dataclass
class PerformanceReport:
    model_name: str
    folds: list[FoldResult]
    predictions: pd.DataFrame   # validation and test rows: identity, fold, slice, proba, taken
    trades: pd.DataFrame        # test rows at or above the threshold, settled by the trade rule
    summary: pd.DataFrame       # performance_summary(trades): overall, then each regime
    event_table_hash: str
    config_hash: str


def threshold_grid() -> np.ndarray:
    """Threshold candidates: 0, THRESHOLD_STEP, 2 x THRESHOLD_STEP, ... below 1."""
    n = int(np.ceil(1 / config.THRESHOLD_STEP - 1e-9))
    return np.round(np.arange(n) * config.THRESHOLD_STEP, 10)


def choose_threshold(proba: pd.Series, r_multiple: pd.Series) -> float:
    """The candidate whose validation trades (proba >= threshold) have the highest mean R,
    among those keeping at least THRESHOLD_MIN_TRADES; ties go to the lower threshold.
    With no candidate eligible the threshold is 0, so every event is taken."""
    p = np.asarray(proba, dtype=float)
    r = np.asarray(r_multiple, dtype=float)
    best, best_mean = 0.0, -np.inf
    for t in threshold_grid():
        taken = p >= t
        if taken.sum() < config.THRESHOLD_MIN_TRADES:
            continue
        mean = r[taken].mean()
        if mean > best_mean:
            best, best_mean = float(t), mean
    return best


def _fit(model: SetupModel, rows: pd.DataFrame, asof: pd.Timestamp) -> None:
    with simulated_asof(asof):
        model.fit(rows.copy(), asof)


def _predict(model: SetupModel, rows: pd.DataFrame) -> pd.Series:
    """Predictions one signal date at a time, each capped at that date."""
    hidden = rows.drop(columns=[c for c in TRADE_COLUMNS if c in rows.columns])
    parts = []
    for day, group in hidden.groupby("signal_date", sort=True):
        with simulated_asof(day):
            proba = model.predict_proba(group.copy())
        proba = pd.Series(proba, dtype="float64")
        if not proba.index.equals(group.index):
            raise HarnessError(f"{model.name}: predict_proba must return one value per event, "
                               f"indexed like its input ({day.date()})")
        if proba.isna().any() or (proba < 0).any() or (proba > 1).any():
            raise HarnessError(f"{model.name}: probabilities must lie in [0, 1] ({day.date()})")
        parts.append(proba)
    return pd.concat(parts) if parts else pd.Series(dtype="float64")


_TRADE_FIELDS = ["outcome", "entry_date", "exit_date", "exit_price", "risk_pct", "return_pct",
                 "r_multiple", "days_held", "label"]


def _settle(rows: pd.DataFrame, read, asof: pd.Timestamp) -> pd.DataFrame:
    """Each row's trade from `simulate_trade`, on prices read up to `asof`."""
    prices: dict[str, pd.DataFrame] = {}
    out = []
    for row in rows.itertuples():
        if row.ticker not in prices:
            prices[row.ticker] = read(row.ticker, None, asof.date(), asof.date())
        t = simulate_trade(prices[row.ticker], row.signal_date)
        out.append({f: getattr(t, f) for f in _TRADE_FIELDS})
    return pd.concat([rows, pd.DataFrame(out, index=rows.index, columns=_TRADE_FIELDS)], axis=1)


def _frame(rows: pd.DataFrame, fold: Fold, part: str, proba: pd.Series,
           threshold: float | None) -> pd.DataFrame:
    out = rows[_IDENTITY].copy()
    out["fold"], out["slice"] = fold.name, part
    out["proba"] = proba.reindex(rows.index)
    out["taken"] = out["proba"] >= threshold if threshold is not None else False
    return out


def run_backtest(model: SetupModel, events: pd.DataFrame, folds: list[Fold], *,
                 reader=None) -> PerformanceReport:
    """Runs `model` through every fold (TRD 8.2); see the module docstring for the steps."""
    if not events.index.is_unique:
        raise HarnessError("events must have a unique index")
    read = reader or get_ohlcv
    settle_asof = pd.Timestamp(events["exit_date"].max()).normalize() if len(events) else None
    results, predictions, trades = [], [], []
    for fold in folds:
        split = split_fold(events, fold)
        if split.fit.empty or split.train.empty:
            raise HarnessError(f"{fold.name}: no training events before "
                               f"{fold.validation_start.date()}")
        _fit(model, split.fit, fold.validation_start - ONE_DAY)
        val_p = _predict(model, split.validation)
        threshold = choose_threshold(val_p, split.validation.loc[val_p.index, "r_multiple"])
        _fit(model, split.train, fold.test_start - ONE_DAY)
        test_rows = _frame(split.test, fold, "test", _predict(model, split.test), threshold)
        predictions += [_frame(split.validation, fold, "validation", val_p, None), test_rows]
        taken = test_rows[test_rows["taken"]]
        if len(taken):
            trades.append(_settle(taken[_IDENTITY + ["fold", "proba"]], read, settle_asof))
        results.append(FoldResult(fold, threshold, len(split.fit), len(split.validation),
                                  len(split.train), len(split.test), len(taken)))
    columns = _IDENTITY + ["fold", "proba"] + _TRADE_FIELDS
    trades = (pd.concat(trades, ignore_index=True)[columns] if trades
              else pd.DataFrame(columns=columns))
    return PerformanceReport(
        model_name=model.name,
        folds=results,
        predictions=(pd.concat(predictions, ignore_index=True) if predictions
                     else pd.DataFrame(columns=_IDENTITY + ["fold", "slice", "proba", "taken"])),
        trades=trades,
        summary=performance_summary(trades),
        event_table_hash=event_table_hash(events),
        config_hash=config.config_hash(),
    )


# --- metrics (Task 1.17) ------------------------------------------------------------

SUMMARY_COLUMNS = ("trades", "win_rate", "expectancy_r", "mean_roi_pct", "median_days_held",
                   "ci_low", "ci_high", "max_drawdown_pct")


def month_block_bootstrap(r_multiple, signal_dates) -> np.ndarray:
    """BOOTSTRAP_DRAWS resampled expectancies: each draw picks as many calendar months as
    there are, with replacement, and takes the mean R of every trade in the months picked."""
    r = np.asarray(r_multiple, dtype=float)
    months = pd.DatetimeIndex(pd.to_datetime(signal_dates)).to_period("M")
    codes, uniques = pd.factorize(months, sort=True)
    sums = np.bincount(codes, weights=r, minlength=len(uniques))
    counts = np.bincount(codes, minlength=len(uniques))
    rng = np.random.default_rng(config.SEED)
    picks = rng.integers(0, len(uniques), size=(config.BOOTSTRAP_DRAWS, len(uniques)))
    return sums[picks].sum(axis=1) / counts[picks].sum(axis=1)


def _summary_row(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0, **{c: np.nan for c in SUMMARY_COLUMNS[1:]}}
    r = trades["r_multiple"].to_numpy(dtype=float)
    means = month_block_bootstrap(r, trades["signal_date"])
    tail = (1 - config.BOOTSTRAP_LEVEL) / 2 * 100
    return {"trades": len(trades),
            "win_rate": float((r > 0).mean()),
            "expectancy_r": float(r.mean()),
            "mean_roi_pct": float(trades["return_pct"].astype(float).mean()),
            "median_days_held": float(trades["days_held"].astype(float).median()),
            "ci_low": float(np.percentile(means, tail)),
            "ci_high": float(np.percentile(means, 100 - tail)),
            "max_drawdown_pct": equity_curve(trades).max_drawdown_pct}


def performance_summary(trades: pd.DataFrame) -> pd.DataFrame:
    """One row for all trades ("overall"), then one per regime that has trades, in
    config.REGIMES order; columns SUMMARY_COLUMNS."""
    rows = {"overall": _summary_row(trades)}
    present = set(trades["regime"])
    for name, _ in config.REGIMES:
        if name in present:
            rows[name] = _summary_row(trades[trades["regime"] == name])
    table = pd.DataFrame.from_dict(rows, orient="index", columns=list(SUMMARY_COLUMNS))
    table["trades"] = table["trades"].astype("int64")
    table.index.name = "scope"
    return table


# --- equity curve (Task 1.18) -------------------------------------------------------

@dataclass(frozen=True)
class EquityCurve:
    equity: pd.Series          # closed-trade equity from 1.0: first entry date, then exit dates
    taken: pd.Series           # per trade, indexed like the input: False when the cap skipped it
    max_open: int
    max_drawdown_pct: float


def equity_curve(trades: pd.DataFrame) -> EquityCurve:
    """The drawdown-only equity curve described in the module docstring."""
    order = trades.sort_values(["entry_date", "signal_date"], kind="stable")
    taken = pd.Series(False, index=trades.index)
    equity, booked = 1.0, {}
    open_: list[tuple[pd.Timestamp, int, float]] = []    # (exit date, sequence, profit)
    max_open = 0

    def close_before(day):
        nonlocal equity
        while open_ and (day is None or open_[0][0] < day):
            exit_date, _, profit = heapq.heappop(open_)
            equity += profit
            booked[exit_date] = equity

    for seq, row in enumerate(order.itertuples()):
        close_before(row.entry_date)
        if len(open_) >= config.EQUITY_MAX_OPEN:
            continue
        risk = equity * config.EQUITY_RISK_PCT / 100
        heapq.heappush(open_, (row.exit_date, seq, risk * row.r_multiple))
        taken[row.Index] = True
        max_open = max(max_open, len(open_))
    close_before(None)
    start = order["entry_date"].iloc[0] if len(order) else pd.NaT
    curve = pd.Series([1.0], index=[start])
    if booked:
        curve = pd.concat([curve, pd.Series(booked, dtype=float)])
    peak = curve.cummax()
    drawdown = float(((peak - curve) / peak).max() * 100)
    return EquityCurve(curve, taken, max_open, drawdown)

