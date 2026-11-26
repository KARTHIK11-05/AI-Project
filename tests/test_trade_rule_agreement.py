"""Task 1.22: one trade rule, three callers (TRD 8.4, rule 6).

For 100 events sampled with config.SEED from the real event table, the stored label row,
the harness's settled trade and a day-by-day monitor replay must give the same outcome,
exit date, exit price and R. Needs the lake and `events.parquet`
(`python -m research.baseline`); it fails, rather than skips, when they are missing.
"""
import numpy as np
import pandas as pd
import pytest

import config
from core.trade_rule import replay_trade
from data.db import get_ohlcv, research_lake
from features.events import load_event_table
from research.harness import make_folds, run_backtest

pytestmark = [pytest.mark.phase1, pytest.mark.gate, pytest.mark.slow]

SAMPLE = 100


class TakeAll:
    """Every event at probability 1: the harness settles every test event."""
    name = "take_all"

    def fit(self, events, asof):
        pass

    def predict_proba(self, events):
        return pd.Series(1.0, index=events.index)

    def save(self, path):
        pass

    @classmethod
    def load(cls, path):
        return cls()


@pytest.fixture(scope="module")
def sampled():
    """Module-wide, reads go to the frozen research snapshot the table was built on (D81)."""
    with research_lake():
        yield _sample()


def _sample():
    assert config.EVENTS_PATH.exists(), "build the event table first: python -m research.baseline"
    events, _ = load_event_table()
    report = run_backtest(TakeAll(), events, make_folds())
    trades = report.trades
    assert len(trades) >= SAMPLE
    rng = np.random.default_rng(config.SEED)
    picked = trades.iloc[np.sort(rng.choice(len(trades), SAMPLE, replace=False))]
    stored = events.set_index("event_id").loc[picked["event_id"]]
    return picked.reset_index(drop=True), stored.reset_index(), events["exit_date"].max()


def test_trade_rule_agreement(sampled):
    harness, stored, last_exit = sampled
    asof = pd.Timestamp(last_exit).date()
    mismatches = []
    for h, s in zip(harness.itertuples(), stored.itertuples()):
        ohlcv = get_ohlcv(h.ticker, None, asof, asof)
        r = replay_trade(ohlcv, h.signal_date)
        entry = float(ohlcv.loc[s.entry_date, "open"])
        stored_exit = entry * (1 + (s.return_pct + 2 * config.COST_PER_SIDE_PCT) / 100)
        same = (
            h.outcome == r.outcome == s.outcome
            and h.exit_date == r.exit_date == s.exit_date
            and h.label == r.label == s.label
            and np.isclose(h.exit_price, r.exit_price, rtol=1e-12)
            and np.isclose(stored_exit, r.exit_price, rtol=1e-9)
            and np.isclose(h.r_multiple, r.r_multiple, rtol=1e-12)
            and np.isclose(s.r_multiple, r.r_multiple, rtol=1e-12)
        )
        if not same:
            mismatches.append(h.event_id)
    assert mismatches == []


def test_sample_spans_outcomes_and_folds(sampled):
    harness, _, _ = sampled
    assert {"target", "stop"} <= set(harness["outcome"])
    assert harness["fold"].nunique() >= 3
