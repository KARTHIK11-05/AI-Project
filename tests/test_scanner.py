"""Task 3.6: scan() orchestration (TRD 10, D53)."""
import ast
import dataclasses
import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import config
from conftest import FakeReader, synthetic_ohlcv
from core.calendar import IST
from core.state import StateStore
from decision.scanner import (CANDIDATE_FIELDS, Candidate, LiveEvent, ScanResult, ScoringKit,
                              live_event, scan)
from decision.smc_confirm import STATUSES, SmcDelta, StatusEffect
from features.funnel import FunnelResult
from models.calibration import Calibration

pytestmark = pytest.mark.phase3

ASOF = date(2026, 11, 13)
NOW = datetime(2026, 11, 13, 16, 0, tzinfo=IST)
TRD_FIELDS = ("ticker", "signal_date", "entry", "stop", "target", "risk_pct", "rr", "p_cal",
              "p_adj", "smc_status", "predicted_roi_pct", "expected_days", "quadrant", "drivers",
              "active_alerts")
GOOD_INFO = {"industry": "Specialty Chemicals", "debtToEquity": 40.0, "trailingPE": 20.0,
             "returnOnEquity": 0.15, "revenueGrowth": 0.1, "earningsGrowth": 0.1,
             "freeCashflow": 1e9}


class FakeModel:
    name = "fake"

    def __init__(self, scores):
        self.scores, self.seen = scores, []

    def predict_proba(self, events):
        self.seen.extend(events["ticker"])
        return pd.Series([self.scores[t] for t in events["ticker"]], index=events.index)


def _pool(n=400):
    rng = np.random.default_rng(0)
    signal = pd.bdate_range("2018-01-01", periods=n)
    label = (rng.uniform(size=n) < 0.4).astype(int)
    return pd.DataFrame({
        "event_id": [f"P{i}.NS:{d.date()}" for i, d in enumerate(signal)], "ticker": "P.NS",
        "signal_date": signal, "exit_date": signal + pd.Timedelta(days=30),
        "setup_type": "support_bounce", "p_raw": rng.uniform(0.2, 0.6, n),
        "p_cal": rng.uniform(0.2, 0.6, n), "p_adj": 0.0, "label": label,
        "r_multiple": np.where(label == 1, 3.0, -1.0), "return_pct": np.where(label == 1, 13.0, -4.5),
        "days_held": rng.integers(3, 50, n)})


def _kit(scores, threshold=0.40):
    zero = SmcDelta(effects=tuple(StatusEffect(s, 100, 0.35, None, None, None, 0.0) for s in STATUSES),
                    n_events=300)
    return ScoringKit(model=FakeModel(scores), model_name="fake", version="v1",
                      calibration=Calibration(x=(0.0, 1.0), y=(0.0, 1.0), n=1000), delta=zero,
                      pool=_pool(), threshold=threshold,
                      medians={"expected_days": 15.0, "predicted_roi_pct": 1.0})


def _event(ticker, *, close=100.0, trigger=99.0, risk=4.5):
    return LiveEvent(ticker=ticker, signal_date=pd.Timestamp(ASOF), close=close, entry=close,
                     stop=close * (1 - risk / 100), target=close * (1 + 3 * risk / 100),
                     risk_pct=risk, trigger_level=trigger, support_low=trigger * 0.97,
                     support_touches=2, features={c: 0.0 for c in config.FEATURE_COLUMNS})


class Setup:
    """Injected funnel, event detector, fundamentals and SMC status for one scan."""

    def __init__(self, events: dict, survivors=None, info=None, status="neutral"):
        self.events = events
        self.survivors = sorted(events) if survivors is None else survivors
        self.info = info or {}
        self.status, self.status_calls, self.fetched = status, [], []
        frames = {t: synthetic_ohlcv(300, seed=i, start="2025-09-01") for i, t in
                  enumerate(sorted(set(self.survivors) | {config.BENCHMARK_TICKER}))}
        self.reader = FakeReader(frames)

    def funnel(self, asof, tickers=None, *, reader=None):
        counts = {"input": len(self.survivors) + 3, "excluded": 1, "stage1": 1, "stage2": 1,
                  "stage3": 0, "stage4": 0, "passed": len(self.survivors)}
        verdicts = pd.DataFrame({"close": 100.0, "rsi": 55.0}, index=pd.Index(self.survivors, name="ticker"))
        return FunnelResult(pd.Timestamp(asof), list(self.survivors), counts, verdicts, {})

    def detect(self, ticker, ohlcv, benchmark, asof):
        return self.events.get(ticker)

    def fetch(self, ticker):
        self.fetched.append(ticker)
        return self.info.get(ticker, GOOD_INFO)

    def status_fn(self, ticker, day, *, ohlcv=None, reader=None):
        self.status_calls.append(ticker)
        return self.status


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def _scan(setup, kit, store, *, asof=ASOF, now=NOW):
    return scan(asof, reader=setup.reader, store=store, fetch=setup.fetch, now=now, kit=kit,
                funnel=setup.funnel, detect=setup.detect, status_fn=setup.status_fn)


@pytest.mark.gate
def test_cap_five(store):
    tickers = [f"T{i}.NS" for i in range(8)]
    setup = Setup({t: _event(t) for t in tickers})
    kit = _kit({t: 0.41 + i / 100 for i, t in enumerate(tickers)})
    result = _scan(setup, kit, store)
    assert isinstance(result, ScanResult) and not result.wait
    assert [c.ticker for c in result.immediate] == tickers[::-1][:config.MAX_CANDIDATES]
    assert [c.p_adj for c in result.immediate] == sorted((c.p_adj for c in result.immediate), reverse=True)
    assert result.stage_counts["over_cap"] == 3 and result.stage_counts["immediate"] == 5


@pytest.mark.gate
def test_wait(store):
    empty = Setup({}, survivors=[])
    result = _scan(empty, _kit({}), store)
    assert result.wait and result.immediate == [] and result.watchlist == []
    counts = result.stage_counts
    assert counts["passed"] == 0 and counts["stage1"] == 1 and counts["stage2"] == 1
    assert counts["immediate"] == 0
    # events that all fail the gate also give Wait, with the gate's rejections counted
    # (another date: the same date and model would be served from the cache, Task 3.7)
    low = Setup({"A.NS": _event("A.NS"), "B.NS": _event("B.NS")})
    result = _scan(low, _kit({"A.NS": 0.2, "B.NS": 0.39}), store, asof=date(2026, 11, 12),
                   now=NOW - timedelta(days=1))
    assert result.wait and result.stage_counts["gate"] == 2
    assert result.stage_counts["gate_probability"] == 2


@pytest.mark.gate
def test_smc_cannot_originate(store):
    """SMC status confirm on a ticker with no event returns nothing: SMC is only asked about
    events the price-action trigger already produced."""
    setup = Setup({}, survivors=["A.NS", "B.NS"], status="confirm")
    kit = _kit({"A.NS": 0.9, "B.NS": 0.9})
    result = _scan(setup, kit, store)
    assert result.wait and result.immediate == [] and result.watchlist == []
    assert setup.status_calls == [] and kit.model.seen == []
    assert result.stage_counts["no_event"] == 2


def test_watchlist_when_more_than_2pct_above_trigger(store):
    pct = config.WATCHLIST_TRIGGER_PCT
    events = {"AT.NS": _event("AT.NS", close=100.0 * (1 + pct / 100), trigger=100.0),
              "UP.NS": _event("UP.NS", close=100.0 * (1 + pct / 100) + 0.01, trigger=100.0)}
    result = _scan(Setup(events), _kit({"AT.NS": 0.5, "UP.NS": 0.6}), store)
    assert [c.ticker for c in result.immediate] == ["AT.NS"]            # exactly 2% is not "more"
    assert [c.ticker for c in result.watchlist] == ["UP.NS"]
    rows = store.query("SELECT * FROM watchlist")
    assert len(rows) == 1 and rows[0]["ticker"] == "UP.NS"
    assert rows[0]["trigger_level"] == pytest.approx(100.0)
    assert rows[0]["stop"] == pytest.approx(result.watchlist[0].stop)
    assert result.stage_counts["watchlist"] == 1


def test_candidate_has_every_field(store):
    setup = Setup({"A.NS": _event("A.NS")})
    store.write_news_event({"id": "n9", "timestamp": (NOW - timedelta(days=5)).isoformat(),
                            "ticker": "A.NS", "category": "corporate action", "state": "developing",
                            "sources": ["x"], "summary": "s", "impact": None,
                            "alerted_at": (NOW - timedelta(days=5)).isoformat()})   # sent (D66)
    result = _scan(setup, _kit({"A.NS": 0.5}), store)
    cand = result.immediate[0]
    assert set(TRD_FIELDS) <= set(CANDIDATE_FIELDS)
    record = cand.to_record()
    assert tuple(record) == CANDIDATE_FIELDS
    assert all(record[f] is not None for f in TRD_FIELDS)
    assert record["signal_date"] == "2026-11-13" and record["smc_status"] == "neutral"
    assert record["rr"] == pytest.approx(3.0) and record["risk_pct"] == pytest.approx(4.5)
    assert record["active_alerts"] == ["n9"]
    assert record["quadrant"] in {"less time, high ROI", "less time, low ROI",
                                  "more time, high ROI", "more time, low ROI"}
    assert record["drivers"]["setup_type"] == "support_bounce"
    assert record["drivers"]["trigger_level"] == pytest.approx(99.0)
    assert record["fundamentals"]["as_of"] == "2026-11-13"
    assert json.loads(json.dumps(record)) == record                    # JSON-safe
    # persisted: one scan row and the full record per candidate
    scans = store.query("SELECT * FROM scans")
    assert len(scans) == 1 and scans[0]["scan_id"] == result.scan_id
    assert scans[0]["model_version"] == "fake/v1" and scans[0]["asof"] == "2026-11-13"
    stored = store.get_json("candidates", "record", scan_id=result.scan_id, ticker="A.NS")
    assert stored == record


def test_vetoes_run_before_model_scoring(store):
    events = {"OK.NS": _event("OK.NS"), "DEBT.NS": _event("DEBT.NS"), "PE.NS": _event("PE.NS")}
    info = {"DEBT.NS": {**GOOD_INFO, "debtToEquity": 450.0}, "PE.NS": {**GOOD_INFO, "trailingPE": 900.0}}
    setup = Setup(events, info=info)
    kit = _kit({t: 0.5 for t in events})
    result = _scan(setup, kit, store)
    assert kit.model.seen == ["OK.NS"]                       # vetoed tickers never reach the model
    assert setup.status_calls == ["OK.NS"]
    assert result.stage_counts["stage5"] == 2 and result.stage_counts["scored"] == 1
    assert [c.ticker for c in result.immediate] == ["OK.NS"]


def test_past_asof_uses_stored_fundamentals_only(store):
    setup = Setup({"A.NS": _event("A.NS")})
    result = _scan(setup, _kit({"A.NS": 0.5}), store, now=NOW + timedelta(days=30))
    assert setup.fetched == []                               # no live fetch for a past date
    assert result.immediate[0].fundamentals["flags"] == ["fundamentals_missing"]


def test_survivor_without_event_is_counted(store):
    setup = Setup({"A.NS": _event("A.NS")}, survivors=["A.NS", "NONE.NS"])
    result = _scan(setup, _kit({"A.NS": 0.5}), store)
    assert [c.ticker for c in result.immediate] == ["A.NS"]
    assert result.stage_counts["no_event"] == 1


def test_scanner_does_not_import_model_libraries():
    """Rule 4: the scanner reaches the model only through the registry."""
    from pathlib import Path
    text = Path("decision/scanner.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
            names |= {f"{node.module}.{a.name}" for a in node.names}
    assert not names & {"xgboost", "torch", "statsforecast", "arch", "sklearn"}
    assert "models.registry.load_model" not in names and "models.contenders" not in text
    assert "load_champion" in text


@pytest.mark.integration
@pytest.mark.usefixtures("research_lake")
def test_live_event_matches_event_table():
    """A live scan sees an event exactly as the event table recorded it: same date, same
    features (GARCH included)."""
    from data.db import get_ohlcv
    from features.events import load_event_table
    from models.volatility import garch_vol_forecast
    events, _ = load_event_table()
    row = events[events.event_id == "GSFC.NS:2017-01-02"].iloc[0]
    day = row.signal_date.date()
    ohlcv = get_ohlcv("GSFC.NS", None, day, day)
    bench = get_ohlcv(config.BENCHMARK_TICKER, None, day, day)
    event = live_event("GSFC.NS", ohlcv, bench, day, vol_forecast=garch_vol_forecast)
    assert event is not None and event.signal_date == row.signal_date
    np.testing.assert_allclose([event.features[c] for c in config.FEATURE_COLUMNS],
                               row[list(config.FEATURE_COLUMNS)].to_numpy(dtype=float),
                               rtol=1e-9, equal_nan=True)
    assert event.risk_pct == pytest.approx(np.clip(event.risk_pct, config.RISK_MIN_PCT, config.RISK_MAX_PCT))
    assert event.close > event.trigger_level >= event.support_low
    # the day before is not an event
    prev = ohlcv.index[-2].date()
    assert live_event("GSFC.NS", ohlcv.loc[:str(prev)], bench.loc[:str(prev)], prev,
                      vol_forecast=garch_vol_forecast) is None


def test_candidate_round_trip():
    cand = Candidate(ticker="A.NS", signal_date="2026-11-13", entry=100.0, stop=95.5, target=113.5,
                     risk_pct=4.5, rr=3.0, p_raw=0.5, p_cal=0.45, p_adj=0.45, smc_status="neutral",
                     predicted_roi_pct=1.2, expected_days=float("nan"), quadrant="more time, high ROI",
                     drivers={}, active_alerts=[], trigger_level=99.0, fundamentals={})
    assert cand.to_record()["expected_days"] is None          # NaN is stored as null


@pytest.mark.integration
def test_real_scan_on_past_date(tmp_path):
    """The real funnel, trigger, champion, calibration, SMC delta, gate and analogs on a
    known event date; fundamentals are faked so no network is used."""
    store = StateStore(tmp_path / "state.sqlite")
    day = date(2017, 1, 2)
    try:
        result = scan(day, tickers=["GSFC.NS", "TCS.NS", "RELIANCE.NS"], store=store,
                      fetch=lambda t: dict(GOOD_INFO), now=datetime(2017, 1, 2, 16, 0, tzinfo=IST))
    finally:
        store.close()
    counts = result.stage_counts
    assert counts["input"] == 3 and counts["events"] >= 1          # GSFC.NS fires that day
    assert counts["events"] == counts["stage5"] + counts["scored"]
    assert counts["scored"] == counts["gate"] + counts["watchlist"] + counts["immediate"] + counts["over_cap"]
    assert result.model_name == "xgb" and result.wait == (not result.immediate)


# --- Task 3.7: scan guard and cache --------------------------------------------------

def test_second_concurrent_scan_refused(store):
    import threading
    from decision.scanner import ScanBusyError
    started, release = threading.Event(), threading.Event()
    setup = Setup({"A.NS": _event("A.NS")})
    slow_funnel = setup.funnel

    def blocking_funnel(asof, tickers=None, *, reader=None):
        started.set()
        assert release.wait(10)
        return slow_funnel(asof, tickers, reader=reader)

    out = {}

    def first():
        out["result"] = scan(ASOF, reader=setup.reader, store=store, fetch=setup.fetch, now=NOW,
                             kit=_kit({"A.NS": 0.5}), funnel=blocking_funnel, detect=setup.detect,
                             status_fn=setup.status_fn)

    worker = threading.Thread(target=first)
    worker.start()
    assert started.wait(10)
    try:
        with pytest.raises(ScanBusyError):
            _scan(Setup({}), _kit({}), store, asof=date(2026, 11, 12))
    finally:
        release.set()
        worker.join(10)
    assert [c.ticker for c in out["result"].immediate] == ["A.NS"]


def test_same_date_and_model_version_served_from_cache(store):
    setup = Setup({"A.NS": _event("A.NS"), "W.NS": _event("W.NS", close=110.0, trigger=100.0)})
    kit = _kit({"A.NS": 0.5, "W.NS": 0.6})
    first = _scan(setup, kit, store)
    assert not first.cached
    calls = len(kit.model.seen)
    again = _scan(Setup({}), kit, store)                    # different inputs, same date and model
    assert again.cached and len(kit.model.seen) == calls     # nothing recomputed
    assert again.scan_id == first.scan_id and again.stage_counts == first.stage_counts
    assert [c.to_record() for c in again.immediate] == [c.to_record() for c in first.immediate]
    assert [c.to_record() for c in again.watchlist] == [c.to_record() for c in first.watchlist]
    assert again.wait == first.wait and len(store.query("SELECT * FROM scans")) == 1


def test_new_model_version_recomputes(store):
    setup = Setup({"A.NS": _event("A.NS")})
    _scan(setup, _kit({"A.NS": 0.5}), store)
    newer = dataclasses.replace(_kit({"A.NS": 0.7}), version="v2")
    result = _scan(setup, newer, store)
    assert not result.cached and result.immediate[0].p_adj == pytest.approx(0.7)
    assert {r["model_version"] for r in store.query("SELECT * FROM scans")} == {"fake/v1", "fake/v2"}
    # another date with the same model is computed too
    other = _scan(Setup({}), _kit({}), store, asof=date(2026, 11, 12))
    assert not other.cached


def test_crashed_scan_releases_guard(store):
    setup = Setup({"A.NS": _event("A.NS")})

    def broken(asof, tickers=None, *, reader=None):
        raise RuntimeError("disk gone")

    with pytest.raises(RuntimeError):
        scan(ASOF, reader=setup.reader, store=store, fetch=setup.fetch, now=NOW,
             kit=_kit({"A.NS": 0.5}), funnel=broken, detect=setup.detect, status_fn=setup.status_fn)
    assert store.query("SELECT * FROM scans") == []          # a failed scan is not cached
    result = _scan(setup, _kit({"A.NS": 0.5}), store)       # the guard was released
    assert not result.cached and [c.ticker for c in result.immediate] == ["A.NS"]
