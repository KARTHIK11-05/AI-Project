"""Task 4.5: the impact assessor (TRD 11.1, D63).

Prices here are invented; the reader is a fake that enforces the as-of rule like
`data.db.get_ohlcv`.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

import config
from agents import impact_assessor as ia
from agents import news_eval
from data import db
from test_config import _assert_config_error, _replace_assignment

pytestmark = pytest.mark.phase4

DAYS = pd.bdate_range("2024-01-01", "2024-12-31", name="date")
ASOF = date(2024, 12, 31)
H = config.NEWS_IMPACT_HORIZON_DAYS


def frame(closes) -> pd.DataFrame:
    closes = list(closes)
    idx = DAYS[:len(closes)]
    return pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes,
                         "volume": [1000] * len(closes)}, index=idx)


def jump_after(day: str, pct: float) -> pd.DataFrame:
    """Flat at 100, then from the bar on `day` onwards at 100 * (1 + pct/100)."""
    d = pd.Timestamp(day)
    return frame([100.0 if t < d else 100.0 * (1 + pct / 100) for t in DAYS])


class Reader:
    """A guarded reader over fixed frames that records every call."""

    def __init__(self, frames):
        self.frames, self.calls = {config.BENCHMARK_TICKER: frame([100.0] * len(DAYS)), **frames}, []

    def __call__(self, ticker, start, end, asof):
        self.calls.append((ticker, start, end, asof))
        if pd.Timestamp(end) > pd.Timestamp(asof):
            raise db.LookaheadError(f"{ticker}: end after as-of")
        if ticker not in self.frames:
            raise db.UnknownTickerError(ticker)
        lo = pd.Timestamp(start) if start is not None else None
        return self.frames[ticker].loc[lo:pd.Timestamp(end)].copy()


def past(i, category="governance or scandal", severity="high", day="2024-03-01", ticker=None):
    return ia.PastEvent(id=f"P{i}", ticker=ticker or f"T{i}.NS", date=date.fromisoformat(day),
                        category=category, severity=severity, origin="labelled")


def news(state="confirmed", category="governance or scandal", severity="high", **kw):
    return {"id": "NEW", "ticker": "NEW.NS", "category": category, "severity": severity,
            "state": state, **kw}


def moves_for(events, reader, asof=ASOF):
    return ia.analog_moves(events, asof=asof, reader=reader)


# --- The task's tests ---------------------------------------------------------------------

def test_unconfirmed_event_gets_no_estimate():
    reader = Reader({f"T{i}.NS": jump_after("2024-03-01", -8) for i in range(5)})
    moves = moves_for([past(i) for i in range(5)], reader)
    assert ia.assess(news(state="unconfirmed"), asof=ASOF, moves=moves) is None
    for state in ("developing", "confirmed"):
        assert ia.assess(news(state=state), asof=ASOF, moves=moves) is not None


def test_estimate_is_a_band_never_a_single_figure():
    reader = Reader({f"T{i}.NS": jump_after("2024-03-01", -(6 + i)) for i in range(5)})
    impact = ia.assess(news(), asof=ASOF, moves=moves_for([past(i) for i in range(5)], reader))
    assert impact.band in ia.band_labels()
    assert impact.band == "5-10%"                        # moves of 6..10%, median 8%
    assert impact.direction == "down"
    record = impact.to_record()
    estimate = {k: v for k, v in record.items() if k != "analogs"}
    assert not [k for k, v in estimate.items() if isinstance(v, float)], \
        "the estimate itself carries no figure, only labels"
    assert set(ia.band_labels()) == {"under 2%", "2-5%", "5-10%", "over 10%", "unknown"}
    assert json.loads(json.dumps(record)) == record                # stored as JSON in news_events
    assert record["severity"] == "high"                            # what the event veto reads


def test_estimate_lists_its_analogs():
    reader = Reader({f"T{i}.NS": jump_after("2024-03-01", 3) for i in range(4)})
    events = [past(i) for i in range(3)] + [past(3, category="macro shock")]
    impact = ia.assess(news(), asof=ASOF, moves=moves_for(events, reader))
    assert [a.id for a in impact.analogs] == ["P0", "P1", "P2"]   # the other category is not one
    assert all(a.category == "governance or scandal" and a.severity == "high" for a in impact.analogs)
    assert all(a.excess_return_pct == pytest.approx(3.0) for a in impact.analogs)
    assert impact.match == "category and severity"
    listed = impact.to_record()["analogs"]
    assert [a["id"] for a in listed] == ["P0", "P1", "P2"]
    assert set(listed[0]) == {"id", "ticker", "date", "category", "severity", "origin",
                              "resolved_on", "excess_return_pct"}


def test_analog_returns_read_through_guarded_reader():
    reader = Reader({"T0.NS": jump_after("2024-03-01", 5), "T1.NS": jump_after("2024-12-27", 5)})
    events = [past(0), past(1, day="2024-12-27")]       # its window ends after the as-of
    moves = moves_for(events, reader)
    assert reader.calls and all(pd.Timestamp(end) <= pd.Timestamp(asof) and asof == ASOF
                                for _, _, end, asof in reader.calls)
    assert [m.id for m in moves] == ["P0"], "an analog whose window ends after the as-of is left out"
    (m,) = moves
    assert m.resolved_on <= ASOF
    assert m.excess_return_pct == pytest.approx(5.0)
    # the default reader is data.db.get_ohlcv: under a simulated date, a later as-of raises
    with db.simulated_asof(date(2024, 6, 1)):
        with pytest.raises(db.LookaheadError):
            ia.analog_moves([past(0)], asof=ASOF)


def test_no_analogs_gives_low_confidence():
    impact = ia.assess(news(), asof=ASOF, moves=())
    assert (impact.direction, impact.band, impact.confidence, impact.match) == \
        ("unknown", "unknown", "low", "none")
    assert impact.analogs == ()


# --- Further rules ------------------------------------------------------------------------

def test_excess_return_is_against_the_benchmark():
    reader = Reader({"T0.NS": jump_after("2024-03-01", 10)})
    reader.frames[config.BENCHMARK_TICKER] = jump_after("2024-03-01", 4)
    (m,) = moves_for([past(0)], reader)
    assert m.excess_return_pct == pytest.approx(6.0)


def test_market_wide_analog_takes_the_benchmark_move():
    """News linked to the index itself: its move against itself would always be zero."""
    reader = Reader({})
    reader.frames[config.BENCHMARK_TICKER] = jump_after("2024-03-01", -7)
    (m,) = moves_for([past(0, ticker=config.BENCHMARK_TICKER, category="macro shock")], reader)
    assert m.excess_return_pct == pytest.approx(-7.0)


def test_window_starts_at_the_close_before_the_news():
    """The base is the last close before the news date and the end is H bars later, so a
    move on the news day counts and a move after the window does not."""
    base = DAYS.get_loc(pd.Timestamp("2024-03-01")) - 1
    after = DAYS[base + H + 1]
    reader = Reader({"T0.NS": jump_after("2024-03-01", 5), "T1.NS": jump_after(str(after.date()), 5)})
    moves = {m.id: m for m in moves_for([past(0), past(1)], reader)}
    assert moves["P0"].excess_return_pct == pytest.approx(5.0)
    assert moves["P1"].excess_return_pct == pytest.approx(0.0)
    assert moves["P0"].resolved_on == DAYS[base + H].date()


def test_missing_or_quarantined_prices_are_skipped():
    reader = Reader({"T0.NS": jump_after("2024-03-01", 5)})       # T1 has no prices
    assert [m.id for m in moves_for([past(0), past(1)], reader)] == ["P0"]


def test_widens_to_the_category_when_few_share_the_severity():
    reader = Reader({f"T{i}.NS": jump_after("2024-03-01", -4) for i in range(4)})
    events = [past(0)] + [past(i, severity="medium") for i in (1, 2, 3)]
    impact = ia.assess(news(), asof=ASOF, moves=moves_for(events, reader))
    assert impact.match == "category"
    assert len(impact.analogs) == 4
    assert impact.confidence == "medium"                 # agreeing, but not the same severity


def test_mixed_moves_give_mixed_direction_and_low_confidence():
    frames = {f"T{i}.NS": jump_after("2024-03-01", 6 if i % 2 else -6) for i in range(6)}
    impact = ia.assess(news(), asof=ASOF, moves=moves_for([past(i) for i in range(6)], Reader(frames)))
    assert (impact.direction, impact.confidence) == ("mixed", "low")
    assert impact.band == "5-10%"


def test_confidence_levels():
    frames = {f"T{i}.NS": jump_after("2024-03-01", 12) for i in range(config.NEWS_IMPACT_HIGH_ANALOGS)}
    reader = Reader(frames)
    many = moves_for([past(i) for i in range(config.NEWS_IMPACT_HIGH_ANALOGS)], reader)
    few = many[:config.NEWS_IMPACT_MIN_ANALOGS]
    assert ia.assess(news(), asof=ASOF, moves=many).confidence == "high"
    assert ia.assess(news(state="developing"), asof=ASOF, moves=many).confidence == "medium"
    assert ia.assess(news(), asof=ASOF, moves=few).confidence == "medium"
    assert ia.assess(news(), asof=ASOF, moves=few[:-1]).confidence == "low"
    assert ia.assess(news(), asof=ASOF, moves=many).band == "over 10%"


def test_assess_keeps_the_guard_and_drops_the_event_itself():
    reader = Reader({f"T{i}.NS": jump_after("2024-03-01", 5) for i in range(3)})
    moves = moves_for([past(i) for i in range(3)], reader)
    early = moves[0].resolved_on - timedelta(days=1)
    assert ia.assess(news(), asof=early, moves=moves).analogs == ()
    assert [a.id for a in ia.assess(news(id="P1"), asof=ASOF, moves=moves).analogs] == ["P0", "P2"]


def test_most_recent_analogs_kept_up_to_the_cap():
    n = config.NEWS_IMPACT_MAX_ANALOGS + 3
    days = [str(d.date()) for d in DAYS[10:10 + n]]
    frames = {f"T{i}.NS": jump_after(days[i], 3) for i in range(n)}
    events = [past(i, day=days[i]) for i in range(n)]
    impact = ia.assess(news(), asof=ASOF, moves=moves_for(events, Reader(frames)))
    assert len(impact.analogs) == config.NEWS_IMPACT_MAX_ANALOGS
    assert [a.id for a in impact.analogs] == [f"P{i}" for i in reversed(range(3, n))]


def test_past_events_from_labelled_set_and_store(tmp_path):
    from core.state import StateStore
    store = StateStore(tmp_path / "state.sqlite")
    base = {"summary": "s", "sources": [], "acknowledged": 0}
    ist = timezone(timedelta(hours=5, minutes=30))
    store.write_news_event({**base, "id": "N1", "timestamp": datetime(2025, 3, 3, 23, 0, tzinfo=ist).isoformat(),
                            "ticker": "AAA.NS", "category": "macro shock", "state": "confirmed",
                            "impact": {"severity": "high"}})
    store.write_news_event({**base, "id": "N2", "timestamp": datetime(2025, 3, 4, tzinfo=ist).isoformat(),
                            "ticker": "BBB.NS", "category": "other", "state": "unconfirmed",
                            "impact": None})
    labelled = news_eval.load_labelled_set()
    events = ia.past_events(store=store, labelled=labelled)
    stored = [e for e in events if e.origin == "stored"]
    assert [(e.id, e.ticker, e.date, e.category, e.severity) for e in stored] == \
        [("N1", "AAA.NS", date(2025, 3, 3), "macro shock", "high")]   # IST date; unconfirmed left out
    from_set = [e for e in events if e.origin == "labelled"]
    usable = sorted((e for e in labelled if e["state"] != "unconfirmed"),
                    key=lambda e: (e["date"], e["id"]))                 # oldest first
    assert [e.id for e in from_set] == [e["id"] for e in usable]
    assert all(p.ticker == e["tickers"][0] and p.category == e["category"]
               and p.severity == e["severity"] for p, e in zip(from_set, usable))
    assert ia.past_events(store=None, labelled=[]) == ()


def test_assessment_is_deterministic():
    reader = Reader({f"T{i}.NS": jump_after("2024-03-01", 2 + i) for i in range(5)})
    events = [past(i) for i in range(5)]
    runs = {ia.assess(news(), asof=ASOF, moves=moves_for(events, reader)) for _ in range(3)}
    assert len(runs) == 1


def test_assessor_writes_nothing():
    source = Path(ia.__file__).read_text(encoding="utf-8")
    assert "positions" not in source
    for word in ("INSERT", "UPDATE ", "DELETE", "write_", "read_parquet"):
        assert word not in source, word


@pytest.mark.parametrize("name,bad", [
    ("NEWS_IMPACT_HORIZON_DAYS", "0"),
    ("NEWS_IMPACT_MIN_ANALOGS", "0"),
    ("NEWS_IMPACT_HIGH_ANALOGS", "1"),
    ("NEWS_IMPACT_MAX_ANALOGS", "2"),
    ("NEWS_IMPACT_AGREEMENT", "0.5"),
    ("NEWS_IMPACT_BANDS_PCT", "(5.0, 2.0)"),
    ("NEWS_IMPACT_BANDS_PCT", "()"),
])
def test_impact_parameters_validated(tmp_path, name, bad):
    _assert_config_error(tmp_path, _replace_assignment(name, bad), name)
