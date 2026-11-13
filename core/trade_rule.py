"""The trade rule (TRD section 5.2): the only place a trade is defined.

The label generator, the backtest harness and the live position monitor all call
`simulate_trade`. It reads no data itself and imports only `config`, pandas and numpy.

1. The signal forms on the close of day t (`signal_date`).
2. Entry is the open of day t+1.
3. Risk is ATR(`ATR_PERIOD`) at t divided by entry, clipped to [RISK_MIN_PCT, RISK_MAX_PCT].
   Stop = entry x (1 - risk); target = entry x (1 + RR_MULTIPLE x risk).
"""
from __future__ import annotations

from dataclasses import dataclass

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
    atr = np.full(len(tr), np.nan)
    if len(tr) >= period:
        atr[period - 1] = tr[:period].mean()
        for i in range(period, len(tr)):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    return pd.Series(atr, index=ohlcv.index, name="atr")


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
    return TradeResult(signal_date, OPEN, entry_date=entry_date, entry=entry,
                       risk_pct=risk_pct, stop=stop, target=target)
