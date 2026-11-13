"""The screening funnel, stages 1-4 (TRD 7.2, D26).

Stages 1-4 run the same way in backtests and live scans. Each one is split in two:

- `funnel_measures` computes, per date, the numbers the stages look at, from data up to
  that date only.
- `funnel_stages` applies the thresholds in `config.py` to those numbers. Every stage is
  judged on its own and gets a pass or fail plus a reason: a comma-separated list of the
  checks it failed, or "no_history" when a number it needs is not yet defined (a 200-day
  average on day 150). `failed_stage` is the first stage that failed (0 if none), and
  `reason` repeats that stage's reason.

`funnel_frame` is both together, one row per date.

Stage 1 (liquidity): average traded value (close x volume) and average volume over
`LIQUIDITY_BARS` days at least `MIN_TRADED_VALUE` and `MIN_VOLUME`; close at least
`MIN_PRICE`. Stage 2 (trend): close above SMA(`TREND_SMA_LONG`), SMA(`TREND_SMA_SHORT`)
above SMA(`TREND_SMA_LONG`), and higher highs with higher lows, which is
`price_action.trend_state` = "up".
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

import config
from features.price_action import trend_state

NO_HISTORY = "no_history"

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
}
STAGES = tuple(_STAGES)


def funnel_measures(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Per date: the numbers stages 1 and 2 judge, each from data up to that date."""
    close, volume = ohlcv["close"], ohlcv["volume"].astype(float)
    n = config.LIQUIDITY_BARS

    def sma(x: pd.Series, bars: int) -> pd.Series:
        return x.rolling(bars, min_periods=bars).mean()

    return pd.DataFrame({
        "close": close,
        "traded_value": sma(close * volume, n),
        "avg_volume": sma(volume, n),
        "sma_short": sma(close, config.TREND_SMA_SHORT),
        "sma_long": sma(close, config.TREND_SMA_LONG),
        "trend": trend_state(ohlcv),
    }, index=ohlcv.index)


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


def funnel_frame(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Measures and stage verdicts for every date of one ticker."""
    measures = funnel_measures(ohlcv)
    return measures.join(funnel_stages(measures))
