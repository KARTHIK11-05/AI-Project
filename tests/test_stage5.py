"""Task 3.5: fundamentals snapshots and the Stage 5 vetoes (TRD 7.2, 11.2, 11.4, D16, D52)."""
import ast
from datetime import date, datetime, timedelta, timezone

import pytest

import config
from conftest import repo_python_files
from core.state import StateStore
from data.fundamentals import (EXEMPT_METRIC, METRICS, get_fundamentals, latest_fundamentals,
                               snapshot_from_info)
from decision.vetoes import QUALITY_METRICS, event_veto, stage5

pytestmark = pytest.mark.phase3

NOW = datetime(2026, 11, 17, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
INFO = {"sector": "Energy", "industry": "Oil & Gas Refining & Marketing", "debtToEquity": 44.3,
        "trailingPE": 22.5, "returnOnEquity": 0.088, "revenueGrowth": 0.298,
        "earningsGrowth": 0.407, "freeCashflow": 1.19e11}


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def _snap(**over):
    snap = snapshot_from_info({**INFO, **over})
    return {"as_of": "2026-11-17", **snap}


def _reasons(snap, store, ticker="AAA.NS"):
    return stage5(ticker, snapshot=snap, store=store, now=NOW)


@pytest.mark.parametrize("value, vetoed", [(config.VETO_DE - 0.01, False), (config.VETO_DE, False),
                                           (config.VETO_DE + 0.01, True)])
def test_de_veto_boundary_at_200(store, value, vetoed):
    result = _reasons(_snap(debtToEquity=value), store)
    assert result.vetoed is vetoed
    assert result.reasons == (("debt_to_equity",) if vetoed else ())


@pytest.mark.parametrize("value, vetoed", [(config.VETO_PE - 0.01, False), (config.VETO_PE, False),
                                           (config.VETO_PE + 0.01, True), (-40.0, False)])
def test_pe_veto_boundary_at_150(store, value, vetoed):
    result = _reasons(_snap(trailingPE=value), store)
    assert result.vetoed is vetoed
    assert result.reasons == (("pe",) if vetoed else ())


@pytest.mark.parametrize("industry", ["Banks - Regional", "Banks - Diversified", "Credit Services",
                                      "Mortgage Finance", "Insurance - Life",
                                      "Insurance - Diversified"])
def test_banks_nbfcs_insurers_exempt_from_de_veto(store, industry):
    snap = _snap(sector="Financial Services", industry=industry, debtToEquity=626.8)
    assert snap[EXEMPT_METRIC] == 1.0
    assert not _reasons(snap, store).vetoed
    # the P/E veto still applies to them
    assert _reasons({**snap, "trailing_pe": 400.0}, store).reasons == ("pe",)
    # a non-financial company with the same debt is vetoed
    broker = _snap(sector="Financial Services", industry="Capital Markets", debtToEquity=626.8)
    assert broker[EXEMPT_METRIC] == 0.0 and _reasons(broker, store).reasons == ("debt_to_equity",)


def test_missing_fundamentals_does_not_veto_and_is_flagged(store):
    none = _reasons(None, store)
    assert not none.vetoed and none.flags == ("fundamentals_missing",)
    partial = _reasons(_snap(debtToEquity=None, trailingPE=float("nan"), industry=None), store)
    assert not partial.vetoed
    assert partial.flags == ("debt_to_equity_missing", "pe_missing", "industry_missing")
    # a bank reports no debt-to-equity; that is not worth a flag
    bank = _reasons(_snap(industry="Banks - Regional", debtToEquity=None), store)
    assert bank.flags == ()


def test_quality_figures_shown_not_scored(store):
    result = _reasons(_snap(returnOnEquity=-0.9, revenueGrowth=-0.5, freeCashflow=-1e12), store)
    assert not result.vetoed                                  # quality never rejects
    assert set(result.quality) == set(QUALITY_METRICS)
    assert result.quality["return_on_equity"] == pytest.approx(-0.9)


def test_snapshot_stored_with_as_of(store):
    calls = []

    def fetch(ticker):
        calls.append(ticker)
        return dict(INFO)

    snap = get_fundamentals("AAA.NS", date(2026, 11, 17), store=store, fetch=fetch)
    assert snap["as_of"] == "2026-11-17"
    assert set(snap) == {"as_of", EXEMPT_METRIC, *METRICS}
    rows = store.query("SELECT * FROM fundamentals_snapshots WHERE ticker = 'AAA.NS'")
    assert {r["as_of"] for r in rows} == {"2026-11-17"}
    assert {r["metric"] for r in rows} == {EXEMPT_METRIC, *METRICS}
    # the same day is served from the store; a later day fetches again
    assert get_fundamentals("AAA.NS", date(2026, 11, 17), store=store, fetch=fetch) == snap
    assert calls == ["AAA.NS"]
    later = get_fundamentals("AAA.NS", date(2026, 11, 18), store=store,
                             fetch=lambda t: {**INFO, "trailingPE": 30.0})
    assert later["trailing_pe"] == 30.0
    assert latest_fundamentals("AAA.NS", store=store) == later
    assert latest_fundamentals("AAA.NS", store=store, asof=date(2026, 11, 17)) == snap


def test_failed_fetch_stores_nothing(store):
    def broken(ticker):
        raise ConnectionError("no network")

    assert get_fundamentals("AAA.NS", date(2026, 11, 17), store=store, fetch=broken) is None
    assert get_fundamentals("AAA.NS", date(2026, 11, 17), store=store, fetch=lambda t: {}) is None
    assert store.query("SELECT * FROM fundamentals_snapshots") == []


def _news(store, *, ticker="AAA.NS", hours_ago=10.0, state="confirmed", severity="high", id_="n1"):
    store.write_news_event({
        "id": id_, "timestamp": (NOW - timedelta(hours=hours_ago)).isoformat(), "ticker": ticker,
        "category": "governance or scandal", "state": state, "confidence": "high",
        "sources": ["a", "b"], "summary": "s", "impact": {"severity": severity}})


@pytest.mark.parametrize("severity", ["high", "critical"])
def test_event_veto_rejects_confirmed_high_event_within_72h(store, severity):
    _news(store, severity=severity, hours_ago=config.EVENT_VETO_HOURS - 0.01)
    assert event_veto("AAA.NS", store=store, now=NOW) == ["n1"]
    result = _reasons(_snap(), store)
    assert result.vetoed and result.reasons == ("event",)
    assert event_veto("BBB.NS", store=store, now=NOW) == []


def test_event_veto_ignores_developing_or_older_events(store):
    _news(store, id_="dev", state="developing", severity="critical")
    _news(store, id_="unc", state="unconfirmed", severity="critical")
    _news(store, id_="old", hours_ago=config.EVENT_VETO_HOURS + 0.01)
    _news(store, id_="low", severity="medium")
    _news(store, id_="none", severity=None)
    _news(store, id_="future", hours_ago=-1.0)
    assert event_veto("AAA.NS", store=store, now=NOW) == []
    assert not _reasons(_snap(), store).vetoed


def test_event_veto_needs_aware_now(store):
    with pytest.raises(ValueError, match="timezone"):
        event_veto("AAA.NS", store=store, now=datetime(2026, 11, 17, 10, 0))


def test_fundamentals_never_imported_by_features_models_research():
    """Rule 9 (D9): fundamentals are live-only and never reach training or backtests."""
    offenders = []
    for rel, path in repo_python_files(exclude=("tests/",)):
        if not rel.startswith(("features/", "models/", "research/", "core/")):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            if any(n.startswith(("data.fundamentals", "decision.vetoes")) for n in names):
                offenders.append(rel)
    assert offenders == []


@pytest.mark.network
def test_yahoo_snapshot_real():
    """One real Yahoo call: a bank is exempt and a non-financial company is not."""
    from data.fundamentals import yahoo_info
    bank = snapshot_from_info(yahoo_info("HDFCBANK.NS"))
    it = snapshot_from_info(yahoo_info("TCS.NS"))
    assert bank[EXEMPT_METRIC] == 1.0 and it[EXEMPT_METRIC] == 0.0
    assert it["trailing_pe"] is not None and it["debt_to_equity"] is not None
