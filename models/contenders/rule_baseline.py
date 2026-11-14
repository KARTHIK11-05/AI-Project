"""The rule baseline (TRD 9.1, PRD 4): the floor every contender must beat.

It fires on a confirmed support bounce in an uptrend, the price-action flags
`features.price_action.support_bounce` and `trend_state == "up"`, and its probability is the
hit rate (share of targets) of the events it was fitted on. It learns nothing else.

Every event in the table is by construction a support bounce in an uptrend, so on real
events the baseline fires every time; it re-checks the flags from prices read up to the
signal date (through the as-of guard in the harness), so a flag that came out differently
there than in the event table would show up as a zero. A ticker it cannot read, or a date
with no bar, does not fire.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from data.db import QuarantinedTickerError, UnknownTickerError, get_ohlcv
from features.price_action import support_bounce, trend_state


class RuleBaseline:
    name = "rule_baseline"
    search_space = None              # nothing to tune (TRD 9.1)

    def __init__(self, reader=None):
        self.reader = reader
        self.hit_rate: float | None = None

    def fit(self, events: pd.DataFrame, asof: pd.Timestamp) -> None:
        if events.empty:
            raise ValueError("rule_baseline: no events to fit on")
        self.hit_rate = float(events["label"].mean())

    def fires(self, ticker: str, signal_date: pd.Timestamp) -> bool:
        """Support bounce and uptrend on `signal_date`, from prices up to that date only."""
        day = pd.Timestamp(signal_date)
        try:
            ohlcv = (self.reader or get_ohlcv)(ticker, None, day.date(), day.date())
        except (QuarantinedTickerError, UnknownTickerError):
            return False
        if day not in ohlcv.index:
            return False
        return bool(support_bounce(ohlcv).loc[day]) and trend_state(ohlcv).loc[day] == "up"

    def predict_proba(self, events: pd.DataFrame) -> pd.Series:
        if self.hit_rate is None:
            raise RuntimeError("rule_baseline: call fit before predict_proba")
        values = [self.hit_rate if self.fires(t, d) else 0.0
                  for t, d in zip(events["ticker"], events["signal_date"])]
        return pd.Series(values, index=events.index, dtype="float64", name="proba")

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"name": self.name, "hit_rate": self.hit_rate},
                                         sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RuleBaseline":
        model = cls()
        model.hit_rate = json.loads(Path(path).read_text(encoding="utf-8"))["hit_rate"]
        return model
