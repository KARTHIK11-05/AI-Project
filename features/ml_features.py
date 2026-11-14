"""The indicator vector the models train on (TRD 7.1, D21, D25).

`config.FEATURE_COLUMNS` fixes the columns and their order. Each name carries its own
periods: `rsi_14` is RSI over 14 days, `macd_signal_12_26_9` the MACD signal line. Every
column uses only data up to its own date; warm-up rows are NaN and nothing is filled forward
across them. Price-scaled values (MACD, ATR, distances) are in percent of the close, so
columns compare across stocks.

The GARCH(1,1) column (`garch_vol_<horizon>`) needs a model library, which only `models/`
may import (PRD section 3). The caller passes `models.volatility.garch_vol_forecast` in as
`vol_forecast`; without it the column is NaN.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

import config
from core.trade_rule import wilder_atr

VolForecast = Callable[[pd.Series, int], float]


# --- Building blocks --------------------------------------------------------------------

def _div(a, b) -> pd.Series:
    """a / b, with NaN where b is zero."""
    return a / b.where(b != 0)


def _sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=n).mean()


def _ema(x: pd.Series, n: int) -> pd.Series:
    """EMA with alpha 2/(n+1), started at the first value; NaN for the first n-1 values."""
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def _wilder(x: pd.Series, n: int) -> pd.Series:
    """Wilder smoothing: the first value is the mean of the first n values, then
    previous x (n-1)/n + new / n. Leading NaNs are skipped."""
    v = x.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    valid = np.flatnonzero(~np.isnan(v))
    if len(valid) >= n:
        first = valid[0]
        seeded = np.full(len(v), np.nan)
        seeded[first + n - 1] = v[first: first + n].mean()
        seeded[first + n:] = v[first + n:]
        out = pd.Series(seeded).ewm(alpha=1 / n, adjust=False, ignore_na=True).mean().to_numpy()
        out[: first + n - 1] = np.nan
    return pd.Series(out, index=x.index)


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(),
                      (df["low"] - prev).abs()], axis=1).max(axis=1, skipna=False)


def _hh(df, n):
    return df["high"].rolling(n, min_periods=n).max()


def _ll(df, n):
    return df["low"].rolling(n, min_periods=n).min()


def _rsi(c: pd.Series, n: int) -> pd.Series:
    change = c.diff()
    gain, loss = _wilder(change.clip(lower=0), n), _wilder(-change.clip(upper=0), n)
    rsi = 100 - 100 / (1 + gain / loss.where(loss != 0))
    rsi[(loss == 0) & (gain > 0)] = 100.0
    rsi[(loss == 0) & (gain == 0)] = 50.0
    return rsi


def _macd(c: pd.Series, fast: int, slow: int, signal: int | None = None):
    line = _ema(c, fast) - _ema(c, slow)          # NaN until the slow EMA exists
    return line if signal is None else (line, _ema(line, signal))


def _dmi(df: pd.DataFrame, n: int):
    up, down = df["high"].diff(), -df["low"].diff()
    plus = up.where((up > down) & (up > 0), 0.0).where(up.notna())
    minus = down.where((down > up) & (down > 0), 0.0).where(down.notna())
    tr = _true_range(df)
    tr.iloc[0] = np.nan                              # align with the directional moves
    atr = _wilder(tr, n)
    plus_di, minus_di = 100 * _div(_wilder(plus, n), atr), 100 * _div(_wilder(minus, n), atr)
    dx = 100 * _div((plus_di - minus_di).abs(), plus_di + minus_di)
    return plus_di, minus_di, _wilder(dx, n)


def _aroon(x: pd.Series, n: int, use_max: bool) -> pd.Series:
    pick = np.argmax if use_max else np.argmin
    # Bars since the extreme within the last n+1 bars: 0 is today (the most recent on ties).
    pos = x.rolling(n + 1, min_periods=n + 1).apply(lambda w: pick(w[::-1]), raw=True)
    return 100 * (n - pos) / n


# --- Column builders, keyed by the name without its numbers -----------------------------

def _b_ret(df, n):
    return (df["close"] / df["close"].shift(n) - 1) * 100


def _b_close_sma(df, n):
    return (df["close"] / _sma(df["close"], n) - 1) * 100


def _b_close_ema(df, n):
    return (df["close"] / _ema(df["close"], n) - 1) * 100


def _b_sma_ratio(df, a, b):
    return (_sma(df["close"], a) / _sma(df["close"], b) - 1) * 100


def _b_sma_slope(df, n, m):
    sma = _sma(df["close"], n)
    return (sma / sma.shift(m) - 1) * 100


def _b_rsi(df, n):
    return _rsi(df["close"], n)


def _b_macd_line(df, fast, slow):
    return _macd(df["close"], fast, slow) / df["close"] * 100


def _b_macd_signal(df, fast, slow, signal):
    return _macd(df["close"], fast, slow, signal)[1] / df["close"] * 100


def _b_macd_hist(df, fast, slow, signal):
    line, sig = _macd(df["close"], fast, slow, signal)
    return (line - sig) / df["close"] * 100


def _bands(df, n, k):
    mid = _sma(df["close"], n)
    sd = df["close"].rolling(n, min_periods=n).std(ddof=0)
    return mid, k * sd


def _b_bb_pctb(df, n, k):
    mid, width = _bands(df, n, k)
    return _div(df["close"] - (mid - width), 2 * width)


def _b_bb_width(df, n, k):
    mid, width = _bands(df, n, k)
    return _div(2 * width, mid) * 100


def _b_atr_pct(df, n):
    return wilder_atr(df, n) / df["close"] * 100


def _b_adx(df, n):
    return _dmi(df, n)[2]


def _b_plus_di(df, n):
    return _dmi(df, n)[0]


def _b_minus_di(df, n):
    return _dmi(df, n)[1]


def _b_stoch_k(df, n):
    return 100 * _div(df["close"] - _ll(df, n), _hh(df, n) - _ll(df, n))


def _b_stoch_d(df, n, m):
    return _sma(_b_stoch_k(df, n), m)


def _b_willr(df, n):
    return -100 * _div(_hh(df, n) - df["close"], _hh(df, n) - _ll(df, n))


def _b_mfi(df, n):
    tp = (df["high"] + df["low"] + df["close"]) / 3
    flow = tp * df["volume"]
    change = tp.diff()
    pos = flow.where(change > 0, 0.0).where(change.notna()).rolling(n, min_periods=n).sum()
    neg = flow.where(change < 0, 0.0).where(change.notna()).rolling(n, min_periods=n).sum()
    mfi = 100 - 100 / (1 + _div(pos, neg))
    mfi[(neg == 0) & (pos > 0)] = 100.0
    return mfi


def _b_cmf(df, n):
    mfm = _div((df["close"] - df["low"]) - (df["high"] - df["close"]), df["high"] - df["low"])
    mfv = mfm.fillna(0.0) * df["volume"]             # a zero-range bar adds no flow
    return _div(mfv.rolling(n, min_periods=n).sum(), df["volume"].rolling(n, min_periods=n).sum())


def _b_obv_ratio(df, n):
    signed = np.sign(df["close"].diff()) * df["volume"]
    return _div(signed.rolling(n, min_periods=n).sum(),
                df["volume"].where(signed.notna()).rolling(n, min_periods=n).sum())


def _b_volume_ratio(df, n):
    vol = df["volume"].astype(float)
    return _div(vol, _sma(vol, n))


def _b_volume_trend(df, a, b):
    vol = df["volume"].astype(float)
    return _div(_sma(vol, a), _sma(vol, b))


def _b_log_traded_value(df, n):
    value = _sma(df["close"] * df["volume"], n)
    return np.log10(value.where(value > 0))


def _b_realized_vol(df, n):
    return np.log(df["close"]).diff().rolling(n, min_periods=n).std() * 100


def _b_range_pos(df, n):
    return _div(df["close"] - _ll(df, n), _hh(df, n) - _ll(df, n))


def _b_dist_high(df, n):
    return (df["close"] / _hh(df, n) - 1) * 100


def _b_dist_low(df, n):
    return (df["close"] / _ll(df, n) - 1) * 100


def _b_body_pct(df):
    return 100 * _div(df["close"] - df["open"], df["high"] - df["low"])


def _b_upper_wick_pct(df):
    return 100 * _div(df["high"] - np.maximum(df["open"], df["close"]), df["high"] - df["low"])


def _b_lower_wick_pct(df):
    return 100 * _div(np.minimum(df["open"], df["close"]) - df["low"], df["high"] - df["low"])


def _b_gap_pct(df):
    return (df["open"] / df["close"].shift(1) - 1) * 100


def _b_breakout(df, n):
    prior_high = df["high"].shift(1).rolling(n, min_periods=n).max()
    return (df["close"] > prior_high).astype(float).where(prior_high.notna())


def _b_up_days(df, n):
    up = (df["close"] > df["close"].shift(1)).astype(float).where(df["close"].shift(1).notna())
    return up.rolling(n, min_periods=n).mean()


def _b_aroon_up(df, n):
    return _aroon(df["high"], n, use_max=True)


def _b_aroon_down(df, n):
    return _aroon(df["low"], n, use_max=False)


def _b_zscore(df, n):
    return _div(df["close"] - _sma(df["close"], n),
                df["close"].rolling(n, min_periods=n).std(ddof=0))


def _b_er(df, n):
    net = (df["close"] - df["close"].shift(n)).abs()
    path = df["close"].diff().abs().rolling(n, min_periods=n).sum()
    return _div(net, path)


_BUILDERS = {name[3:]: fn for name, fn in globals().items() if name.startswith("_b_")}
GARCH_PREFIX = "garch_vol"


def _parse(name: str) -> tuple[str, tuple[int, ...]]:
    """"sma_ratio_50_200" -> ("sma_ratio", (50, 200))."""
    parts = name.split("_")
    k = len(parts)
    while k > 0 and parts[k - 1].isdigit():
        k -= 1
    return "_".join(parts[:k]), tuple(int(p) for p in parts[k:])


def _column(ohlcv: pd.DataFrame, name: str) -> pd.Series:
    prefix, args = _parse(name)
    if prefix not in _BUILDERS:
        raise ValueError(f"no builder for feature column {name!r}")
    df = ohlcv.astype({c: float for c in ("open", "high", "low", "close", "volume")})
    return _BUILDERS[prefix](df, *args).rename(name)


def _garch_column(ohlcv: pd.DataFrame, horizon: int, vol_forecast: VolForecast | None,
                  dates: Iterable | None) -> pd.Series:
    """The forecast at each date, from the GARCH_WINDOW log returns ending on that date."""
    out = pd.Series(np.nan, index=ohlcv.index)
    if vol_forecast is None:
        return out
    returns = np.log(ohlcv["close"].astype(float)).diff()
    wanted = ohlcv.index if dates is None else pd.DatetimeIndex(dates)
    window = config.GARCH_WINDOW
    for day in wanted:
        if day not in ohlcv.index:
            continue
        i = ohlcv.index.get_loc(day)
        if i >= window:                               # returns exist from bar 1 onward
            out.iloc[i] = vol_forecast(returns.iloc[i - window + 1: i + 1], horizon)
    return out


def indicator_vector(ohlcv: pd.DataFrame, vol_forecast: VolForecast | None = None,
                     garch_dates: Iterable | None = None) -> pd.DataFrame:
    """The columns of config.FEATURE_COLUMNS, in order, one row per date.

    `vol_forecast(log_returns, horizon)` supplies the GARCH column; it is called only for
    `garch_dates` (default: every date with a full window), since each call fits a model.
    """
    columns = {}
    for name in config.FEATURE_COLUMNS:
        prefix, args = _parse(name)
        if prefix == GARCH_PREFIX:
            columns[name] = _garch_column(ohlcv, args[0], vol_forecast, garch_dates)
        else:
            columns[name] = _column(ohlcv, name)
    return pd.DataFrame(columns, index=ohlcv.index)


def sequence_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """The columns of config.SEQUENCE_FEATURES, in order, one row per date: the daily
    inputs of the LSTM contender (Task 2.9, D38), built with the same builders as the
    indicator vector, so each uses only data up to its own date."""
    return pd.DataFrame({name: _column(ohlcv, name) for name in config.SEQUENCE_FEATURES},
                        index=ohlcv.index)
