"""The trade rule (TRD section 5.2): the only place a trade is defined.

The label generator, the backtest harness and the live position monitor all call
`simulate_trade`. It reads no data itself and imports only `config`, pandas and numpy.

1. The signal forms on the close of day t (`signal_date`).
2. Entry is the open of day t+1.
3. Risk is ATR(`ATR_PERIOD`) at t divided by entry, clipped to [RISK_MIN_PCT, RISK_MAX_PCT].
   Stop = entry x (1 - risk); target = entry x (1 + RR_MULTIPLE x risk).
4. Target: hit when a day's high reaches it; exit at the target, or at the open if the day
   opens above it. The entry day counts.
5. Stop: hit when a day's close is at or below it; exit at the next day's open, so a gap can
   lose more than 1R.
6. Same day: the target is checked before the stop.
7. Timeout: still held after `LABEL_WINDOW_DAYS` trading days (the entry day is day 1);
   exit at the next day's open.
8. Label: 1 only when the target is hit first.

When the data ends before an exit can be priced, the outcome is "open"; a later call with
more data continues from there, which is what lets the monitor replay it day by day.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

import config

OPEN, NO_TRADE = "open", "no_trade"


@dataclass(frozen=True)
class TradeResult:
    signal_date: pd.Timestamp
    outcome: str                         # target | stop | timeout | open | no_trade
    entry_date: pd.Timestamp | None = None
    entry: float | None = None
    risk_pct: float | None = None        # percentage points, e.g. 4.5
    stop: float | None = None
    target: float | None = None
    exit_date: pd.Timestamp | None = None
    exit_price: float | None = None
    return_pct: float | None = None      # net of costs on both sides
    r_multiple: float | None = None      # return_pct / risk_pct
    days_held: int | None = None         # trading days from entry to exit

    @property
    def label(self) -> int:
        """1 when the target was hit first, otherwise 0 (TRD 5.2, rule 8)."""
        return int(self.outcome == "target")


def wilder_atr(ohlcv: pd.DataFrame, period: int | None = None) -> pd.Series:
    """Average true range with Wilder's smoothing.

    True range is max(high - low, |high - previous close|, |low - previous close|), and just
    high - low on the first bar. The first ATR value is the mean of the first `period` true
    ranges; after that ATR = (previous ATR x (period - 1) + true range) / period. Values
    before the first full period are NaN.
    """
    period = config.ATR_PERIOD if period is None else period
    high, low, close = (ohlcv[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    prev_close = np.concatenate([[np.nan], close[:-1]])
    tr = np.fmax(high - low, np.fmax(np.abs(high - prev_close), np.abs(low - prev_close)))
    seeded = np.full(len(tr), np.nan)
    if len(tr) >= period:
        seeded[period - 1] = tr[:period].mean()
        seeded[period:] = tr[period:]
    # An exponential average with alpha = 1/period that starts from the seed is exactly the
    # Wilder recursion above, computed in C rather than a Python loop.
    atr = pd.Series(seeded).ewm(alpha=1 / period, adjust=False, ignore_na=True).mean()
    atr[np.isnan(seeded)] = np.nan
    return pd.Series(atr.to_numpy(), index=ohlcv.index, name="atr")


def simulate_trade(ohlcv: pd.DataFrame, signal_date: pd.Timestamp) -> TradeResult:
    """Applies the trade rule to a signal on `signal_date` using whatever data `ohlcv` holds.

    `ohlcv` is a frame indexed by date with open, high, low, close. When the data ends before
    the trade resolves, the outcome is "open"; calling again with more data continues it.
    """
    signal_date = pd.Timestamp(signal_date)
    if signal_date not in ohlcv.index:
        raise ValueError(f"signal date {signal_date.date()} is not in the data")
    t = ohlcv.index.get_loc(signal_date)

    atr = wilder_atr(ohlcv.iloc[: t + 1]).iloc[-1]
    if np.isnan(atr):
        return TradeResult(signal_date, NO_TRADE)
    if t + 1 >= len(ohlcv):
        return TradeResult(signal_date, OPEN)          # tomorrow's open is not known yet

    entry_date = ohlcv.index[t + 1]
    entry = float(ohlcv["open"].iloc[t + 1])
    risk_pct = float(np.clip(atr / entry * 100, config.RISK_MIN_PCT, config.RISK_MAX_PCT))
    stop = entry * (1 - risk_pct / 100)
    target = entry * (1 + config.RR_MULTIPLE * risk_pct / 100)
    base = dict(entry_date=entry_date, entry=entry, risk_pct=risk_pct, stop=stop, target=target)

    opens = ohlcv["open"].to_numpy(dtype=float)
    highs = ohlcv["high"].to_numpy(dtype=float)
    closes = ohlcv["close"].to_numpy(dtype=float)
    n = len(ohlcv)
    last_day = t + config.LABEL_WINDOW_DAYS              # bar index of trading day 60

    def exit_at(k: int, price: float, outcome: str) -> TradeResult:
        # Costs: COST_PER_SIDE_PCT on the buy and again on the sell, taken off the return,
        # so a round trip at an unchanged price loses exactly two costs.
        return_pct = (price / entry - 1) * 100 - 2 * config.COST_PER_SIDE_PCT
        return TradeResult(signal_date, outcome, exit_date=ohlcv.index[k], exit_price=price,
                           return_pct=return_pct, r_multiple=return_pct / risk_pct,
                           days_held=k - (t + 1), **base)

    for k in range(t + 1, min(last_day, n - 1) + 1):
        # 4 and 6: the target is checked first, because a day's high comes before its close.
        if highs[k] >= target:
            return exit_at(k, max(opens[k], target), "target")
        # 5: a close at or below the stop exits at the next open, whatever that open is.
        if closes[k] <= stop:
            if k + 1 >= n:
                return TradeResult(signal_date, OPEN, **base)
            return exit_at(k + 1, opens[k + 1], "stop")
    # 7: still held after trading day 60: exit at the next open.
    if last_day + 1 < n:
        return exit_at(last_day + 1, opens[last_day + 1], "timeout")
    return TradeResult(signal_date, OPEN, **base)


def iter_replay(ohlcv: pd.DataFrame, signal_date: pd.Timestamp) -> Iterator[TradeResult]:
    """Yields simulate_trade on the data up to each day from the signal date onward, as the
    live position monitor sees it, and stops at the first result that is no longer open."""
    signal_date = pd.Timestamp(signal_date)
    if signal_date not in ohlcv.index:
        raise ValueError(f"signal date {signal_date.date()} is not in the data")
    t = ohlcv.index.get_loc(signal_date)
    for end in range(t, len(ohlcv)):
        result = simulate_trade(ohlcv.iloc[: end + 1], signal_date)
        yield result
        if result.outcome != OPEN:
            return


def replay_trade(ohlcv: pd.DataFrame, signal_date: pd.Timestamp) -> TradeResult:
    """The result a day-by-day monitor ends with; equal to simulate_trade on the full data."""
    result = None
    for result in iter_replay(ohlcv, signal_date):
        pass
    return result
