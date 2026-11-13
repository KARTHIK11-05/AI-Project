"""The screening funnel, stages 1-4 (TRD 7.2, D26).

Stages 1-4 run the same way in backtests and live scans. Each one is split in two:

- `funnel_measures` computes, per date, the numbers the stages look at, from data up to
  that date only. The benchmark (NIFTY 50) is aligned to the stock's dates by taking its
  last close on or before each date.
- `funnel_stages` applies the thresholds in `config.py` to those numbers. Every stage is
  judged on its own and gets a pass or fail plus a reason: a comma-separated list of the
  checks it failed, or "no_history" when a number it needs is not yet defined (a 200-day
  average on day 150). `failed_stage` is the first stage that failed (0 if none), and
  `reason` repeats that stage's reason.

`funnel_frame` is both together, one row per date. `run_funnel(asof)` judges every ticker
on one date, reading prices through `get_ohlcv` with that as-of date, and reports the
survivors and how many tickers each stage rejected.

The checks, with their reason codes, are in `_STAGES` and in TRD section 7.2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

import config
from data.db import QuarantinedTickerError, UnknownTickerError, get_ohlcv, lake_tickers
from features.ml_features import _rsi          # the same RSI as the rsi_<n> feature columns
from features.price_action import trend_state

NO_HISTORY = "no_history"
NO_BAR = "no_bar_on_asof"
EXCLUDED = {QuarantinedTickerError: "quarantined", UnknownTickerError: "not in lake"}


def _volume_signal(m: pd.DataFrame) -> pd.Series:
    rising = m["volume_recent"] > m["volume_base"]
    breakout = (m["close"] > m["prior_high"]) & (m["volume_ratio"] >= config.VOLUME_SURGE_RATIO)
    return rising | breakout


# stage -> [(reason code, measures needed, rule that is True when the check passes)]
Check = tuple[str, tuple[str, ...], Callable[[pd.DataFrame], pd.Series]]
_STAGES: dict[int, list[Check]] = {
    1: [
        ("low_traded_value", ("traded_value",),
         lambda m: m["traded_value"] >= config.MIN_TRADED_VALUE),
        ("low_volume", ("avg_volume",), lambda m: m["avg_volume"] >= config.MIN_VOLUME),
        ("low_price", ("close",), lambda m: m["close"] >= config.MIN_PRICE),
    ],
    2: [
        ("below_sma_long", ("close", "sma_long"), lambda m: m["close"] > m["sma_long"]),
        ("sma_short_not_above_long", ("sma_short", "sma_long"),
         lambda m: m["sma_short"] > m["sma_long"]),
        ("no_hh_hl", ("trend",), lambda m: m["trend"] == "up"),
    ],
    3: [
        ("weak_relative_strength", ("ret_6m", "bench_ret_6m"),
         lambda m: m["ret_6m"] > m["bench_ret_6m"]),
    ],
    4: [
        ("no_volume_signal",
         ("volume_recent", "volume_base", "close", "prior_high", "volume_ratio"),
         _volume_signal),
        ("heavy_selling", ("heavy_selling_days",), lambda m: m["heavy_selling_days"] == 0),
        ("rsi_out_of_band", ("rsi",),
         lambda m: m["rsi"].between(config.FUNNEL_RSI_MIN, config.FUNNEL_RSI_MAX)),
    ],
}
STAGES = tuple(_STAGES)
MEASURE_COLUMNS = ("close", "traded_value", "avg_volume", "sma_short", "sma_long", "trend",
                   "ret_6m", "bench_ret_6m", "volume_recent", "volume_base", "prior_high",
                   "volume_ratio", "heavy_selling_days", "rsi")


def _sma(x: pd.Series, bars: int) -> pd.Series:
    return x.rolling(bars, min_periods=bars).mean()


def _pct_change(x: pd.Series, bars: int) -> pd.Series:
    return (x / x.shift(bars) - 1) * 100


def funnel_measures(ohlcv: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    """Per date: the numbers stages 1-4 judge, each from data up to that date."""
    close, high = ohlcv["close"], ohlcv["high"]
    volume = ohlcv["volume"].astype(float)
    bench = (benchmark["close"].reindex(benchmark.index.union(ohlcv.index)).ffill()
             .reindex(ohlcv.index))
    base_bars = config.VOLUME_AVG_BARS
    prior_avg = _sma(volume, base_bars).shift(1)
    volume_ratio = volume / prior_avg.where(prior_avg > 0)
    prev_close = close.shift(1)
    heavy = ((close <= prev_close * (1 - config.HEAVY_SELL_DROP_PCT / 100))
             & (volume_ratio >= config.VOLUME_SURGE_RATIO)).astype(float)
    heavy = heavy.where(volume_ratio.notna() & prev_close.notna())

    return pd.DataFrame({
        "close": close,
        "traded_value": _sma(close * volume, config.LIQUIDITY_BARS),
        "avg_volume": _sma(volume, config.LIQUIDITY_BARS),
        "sma_short": _sma(close, config.TREND_SMA_SHORT),
        "sma_long": _sma(close, config.TREND_SMA_LONG),
        "trend": trend_state(ohlcv),
        "ret_6m": _pct_change(close, config.RS_LOOKBACK_BARS),
        "bench_ret_6m": _pct_change(bench, config.RS_LOOKBACK_BARS),
        "volume_recent": _sma(volume, config.VOLUME_RISING_BARS),
        "volume_base": _sma(volume, base_bars).shift(config.VOLUME_RISING_BARS),
        "prior_high": high.rolling(config.BREAKOUT_BARS,
                                   min_periods=config.BREAKOUT_BARS).max().shift(1),
        "volume_ratio": volume_ratio,
        "heavy_selling_days": heavy.rolling(config.HEAVY_SELL_BARS,
                                            min_periods=config.HEAVY_SELL_BARS).sum(),
        "rsi": _rsi(close, config.FUNNEL_RSI_PERIOD),
    }, index=ohlcv.index)[list(MEASURE_COLUMNS)]


def _judge(measures: pd.DataFrame, checks: list[Check]) -> tuple[pd.Series, pd.Series]:
    failed = pd.Series("", index=measures.index, dtype=object)
    for code, _, rule in checks:
        ok = rule(measures).fillna(False).astype(bool).to_numpy()
        failed = failed + np.where(ok, "", code + ",")
    reason = failed.str.rstrip(",")
    needed = sorted({name for _, names, _ in checks for name in names})
    reason[measures[needed].isna().any(axis=1)] = NO_HISTORY
    return reason == "", reason


def funnel_stages(measures: pd.DataFrame) -> pd.DataFrame:
    """Pass or fail plus the reason for every stage, then the overall verdict."""
    out = {}
    for stage, checks in _STAGES.items():
        out[f"stage{stage}"], out[f"stage{stage}_reason"] = _judge(measures, checks)
    frame = pd.DataFrame(out, index=measures.index)
    failed_stage = np.zeros(len(frame), dtype=np.int64)
    reason = np.full(len(frame), "", dtype=object)
    for stage in reversed(STAGES):
        bad = ~frame[f"stage{stage}"].to_numpy()
        failed_stage = np.where(bad, stage, failed_stage)
        reason = np.where(bad, f"stage{stage}: " + frame[f"stage{stage}_reason"], reason)
    frame["passed"] = failed_stage == 0
    frame["failed_stage"] = failed_stage
    frame["reason"] = reason
    return frame


def funnel_frame(ohlcv: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    """Measures and stage verdicts for every date of one ticker."""
    measures = funnel_measures(ohlcv, benchmark)
    return measures.join(funnel_stages(measures))


@dataclass(frozen=True)
class FunnelResult:
    asof: pd.Timestamp
    survivors: list[str]            # tickers passing stages 1-4, sorted
    stage_counts: dict[str, int]    # input, excluded, stage1..stage4 (rejected there), passed
    verdicts: pd.DataFrame          # one row per judged ticker: its funnel_frame row at asof
    excluded: dict[str, str]        # ticker -> "quarantined" | "not in lake"


def _no_bar_verdict(ticker: str, day: pd.Timestamp) -> pd.DataFrame:
    """A ticker with no bar on the as-of date fails stage 1."""
    empty = pd.DataFrame(np.nan, index=[day], columns=list(MEASURE_COLUMNS))
    empty["trend"] = None
    row = empty.join(funnel_stages(empty))
    row["stage1_reason"] = NO_BAR
    row["reason"] = f"stage1: {NO_BAR}"
    return row.set_axis([ticker])


def run_funnel(asof, tickers: list[str] | None = None, *, reader=None) -> FunnelResult:
    """Judge every ticker on `asof`, reading prices up to that date only.

    `tickers` defaults to the whole lake except the benchmark. A quarantined ticker or one
    missing from the lake is excluded, not judged. `reader` stands in for `get_ohlcv`.
    """
    read = reader or get_ohlcv
    day = pd.Timestamp(asof).normalize()
    if tickers is None:
        tickers = [t for t in lake_tickers() if t != config.BENCHMARK_TICKER]
    benchmark = read(config.BENCHMARK_TICKER, None, day.date(), day.date())
    rows, excluded = [], {}
    for ticker in sorted(set(tickers)):
        try:
            ohlcv = read(ticker, None, day.date(), day.date())
        except tuple(EXCLUDED) as exc:
            excluded[ticker] = next(v for k, v in EXCLUDED.items() if isinstance(exc, k))
            continue
        if len(ohlcv) and ohlcv.index[-1] == day:
            last = funnel_measures(ohlcv, benchmark).iloc[[-1]]
            rows.append(last.join(funnel_stages(last)).set_axis([ticker]))
        else:
            rows.append(_no_bar_verdict(ticker, day))
    verdicts = pd.concat(rows) if rows else pd.DataFrame()
    verdicts.index.name = "ticker"
    failed = verdicts["failed_stage"] if rows else pd.Series(dtype=int)
    counts = {"input": len(set(tickers)), "excluded": len(excluded)}
    counts.update({f"stage{s}": int((failed == s).sum()) for s in STAGES})
    counts["passed"] = int((failed == 0).sum())
    survivors = sorted(verdicts.index[verdicts["passed"]]) if rows else []
    return FunnelResult(day, survivors, counts, verdicts, excluded)
