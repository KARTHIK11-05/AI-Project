"""Task 4.3: the source verifier rates a story from its sources (TRD 11.1, D57, D59)."""
from __future__ import annotations

import logging
from datetime import datetime

import pytest

import config
from agents import news_eval
from agents import source_verifier as sv
from core.calendar import IST

pytestmark = pytest.mark.phase4

NOW = datetime(2026, 11, 19, 18, 0, tzinfo=IST)
NSE = {"name": "NSE", "tier": 0}
ET = {"name": "Economic Times", "tier": 1}
BS = {"name": "Business Standard", "tier": 1}
MINT = {"name": "Mint", "tier": 2}
TV = {"name": "CNBC-TV18", "tier": 2}
X = {"name": "X", "tier": 3}


def state(*sources):
    return sv.verify(list(sources)).state


# --- Tests named in tasks/todo.md -------------------------------------------------------

def test_official_source_alone_is_confirmed():
    assert state(NSE) == sv.CONFIRMED
    assert state(MINT, NSE) == sv.CONFIRMED
    # an official statement that does not name the company does not count for it
    assert state({"name": "RBI", "tier": 0, "names_company": False}) == sv.UNCONFIRMED
    assert state({"name": "RBI", "tier": 0, "names_company": False}, ET) == sv.DEVELOPING


def test_two_independent_tier1_is_confirmed():
    verdict = sv.verify([ET, BS])
    assert verdict.state == sv.CONFIRMED
    assert verdict.counted == ("Economic Times", "Business Standard")
    assert state(ET, dict(ET)) == sv.DEVELOPING                         # one outlet twice
    assert state(ET, {**BS, "repeats": "Economic Times"}) == sv.DEVELOPING   # a repeat adds nothing
    assert state(ET, {**BS, "note": "own report"}) == sv.CONFIRMED


def test_one_tier1_is_developing():
    assert state(ET) == sv.DEVELOPING
    assert state(ET, X, X) == sv.DEVELOPING
    assert state(ET, MINT) == sv.DEVELOPING


def test_tier2_with_corroboration_is_developing():
    assert state(MINT, TV) == sv.DEVELOPING
    assert state(MINT) == sv.UNCONFIRMED
    assert state(MINT, dict(MINT)) == sv.UNCONFIRMED
    assert state(MINT, {**TV, "repeats": "Mint"}) == sv.UNCONFIRMED


def test_social_only_is_unconfirmed():
    assert state(X) == sv.UNCONFIRMED
    assert state(X, {"name": "Reddit", "tier": 3}, {"name": "Telegram", "tier": 3}) == sv.UNCONFIRMED
    assert state() == sv.UNCONFIRMED


def test_official_denial_downgrades_and_logs_reversal(caplog):
    event = {"id": "e1", "ticker": "INFY.NS", "state": sv.CONFIRMED, "sources": [ET, BS]}
    denial = {"name": "NSE", "tier": 0, "note": "company clarification: no such proposal"}
    with caplog.at_level(logging.WARNING, logger=sv.__name__):
        updated, reversal = sv.apply_denial(event, denial, now=NOW)
    assert updated["state"] == sv.DEVELOPING
    assert updated["sources"] == [ET, BS, {**denial, "denies": True}]
    assert event["state"] == sv.CONFIRMED and event["sources"] == [ET, BS]     # input untouched
    assert reversal == sv.Reversal(event_id="e1", ticker="INFY.NS", from_state=sv.CONFIRMED,
                                   to_state=sv.DEVELOPING, source="NSE", at=NOW.isoformat())
    assert "e1" in caplog.text and "confirmed -> developing" in caplog.text

    # the stored sources give the downgraded state again, and a repeat denial changes nothing
    assert sv.verify(updated["sources"]).state == sv.DEVELOPING
    assert sv.verify(updated["sources"]).denied_by == ("NSE",)
    again, none = sv.apply_denial(updated, denial, now=NOW)
    assert again == updated and none is None

    # developing falls to unconfirmed; unconfirmed stays
    dev = {"id": "e2", "ticker": "INFY.NS", "state": sv.DEVELOPING, "sources": [ET]}
    out, rev = sv.apply_denial(dev, {"name": "Infosys IR", "tier": 0}, now=NOW)
    assert out["state"] == sv.UNCONFIRMED and rev.from_state == sv.DEVELOPING
    low = {"id": "e3", "ticker": "INFY.NS", "state": sv.UNCONFIRMED, "sources": [MINT]}
    out, rev = sv.apply_denial(low, {"name": "NSE", "tier": 0}, now=NOW)
    assert out["state"] == sv.UNCONFIRMED and rev is None

    # only an official source that names the company can deny
    with pytest.raises(ValueError, match="official"):
        sv.apply_denial(event, {"name": "Mint", "tier": 2}, now=NOW)
    with pytest.raises(ValueError, match="official"):
        sv.apply_denial(event, {"name": "SEBI", "tier": 0, "names_company": False}, now=NOW)
    with pytest.raises(ValueError, match="timezone"):
        sv.apply_denial(event, denial, now=datetime(2026, 11, 19, 18, 0))


# --- Further checks ---------------------------------------------------------------------

def test_states_are_config_states_in_falling_order():
    assert (sv.CONFIRMED, sv.DEVELOPING, sv.UNCONFIRMED) == config.NEWS_STATES
    assert sv.downgrade(sv.CONFIRMED) == sv.DEVELOPING
    assert sv.downgrade(sv.UNCONFIRMED) == sv.UNCONFIRMED


def test_verifier_scores_the_labelled_set():
    """The verifier is the written rule, so it must agree with every labelled state."""
    result = news_eval.score(news_eval.load_labelled_set(), sv.predict, fields=("state",))
    assert result.accuracy["state"] == 1.0, result.misses


def test_verifier_runs_from_the_command_line(capsys):
    assert news_eval.main(["--verifier", "agents.source_verifier:predict"]) == 0
    out = capsys.readouterr().out
    assert "Verifier agents.source_verifier:predict" in out and "100.0%" in out


@pytest.mark.parametrize("text,denies", [
    ("Infosys denies report of merger talks", True),
    ("The company said the news is baseless and speculative", True),
    ("Clarification: the media report is factually incorrect", True),
    ("There is no such proposal before the board", True),
    ("Clarification sought from Infosys Limited with respect to news item", False),
    ("Infosys has informed the Exchange regarding clarification on news item", False),
    ("Board approves buyback", False),
    ("Court rejects plea; company to appeal", False),
])
def test_is_denial(text, denies):
    assert sv.is_denial(text) is denies


def test_bad_sources_are_refused():
    with pytest.raises(ValueError, match="tier"):
        sv.verify([{"name": "Mint", "tier": 7}])
    with pytest.raises(ValueError, match="tier"):
        sv.verify([{"name": "Mint", "tier": True}])
    with pytest.raises(ValueError, match="name"):
        sv.verify([{"tier": 1}])


def test_cluster_sources_can_be_verified():
    """news_agent.Cluster.sources() is in the shape the verifier reads."""
    from agents import news_agent as na
    item = lambda outlet, tier, n: na.NewsItem(f"i{n}", outlet, tier, "Infosys buyback", "",
                                               f"https://x.example/{n}", NOW, "https://x.example/f")
    cluster = na.Cluster("c", "INFY.NS", (item("Economic Times", 1, 1), item("Business Standard", 1, 2)))
    assert sv.verify(cluster.sources()).state == sv.CONFIRMED
