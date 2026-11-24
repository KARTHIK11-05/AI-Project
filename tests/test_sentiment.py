"""Task 4.8: FinBERT sentiment log, display-only context on the cards (TRD 11.4, D9, D68).

Feeds and the scorer are fakes; one `slow` test runs the real FinBERT checkpoint.
"""
from __future__ import annotations

import dataclasses
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import config
from agents import sentiment
from conftest import repo_python_files
from core.calendar import IST
from core.state import StateStore
from decision.scanner import scan
from test_news_ingest import fake_fetch
from test_news_pipeline import FEEDS, NAMES, pages, story
from test_scanner import Setup, _event, _kit

pytestmark = pytest.mark.phase4

NOW = datetime(2026, 11, 20, 15, 0, tzinfo=IST)
TICKERS = ["ACME.NS", "BOLT.NS"]
VERSION = "fake-finbert@0"


def constant(score):
    def scorer(texts):
        return [score] * len(texts)
    return scorer


def news():
    return pages(et=[story("ACME.NS", "profit jumps 40% on record orders", 1),
                     story("ACME.NS", "wins export contract", 2),
                     story("BOLT.NS", "shares crash after fraud probe", 3)])


def log(store, scorer, now=NOW, page_map=None):
    return sentiment.log_sentiment(TICKERS, store=store, now=now, feeds=FEEDS,
                                   fetch=fake_fetch(page_map or news()), names=NAMES,
                                   scorer=scorer, model_version=VERSION)


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


def test_sentiment_logged_with_timestamp_and_model_version(store):
    by_headline = {"Acme Corp profit jumps 40% on record orders": 0.8,
                   "Acme Corp wins export contract": 0.4,
                   "Bolt Industries shares crash after fraud probe": -0.9}
    written = log(store, lambda texts: [by_headline[t] for t in texts])
    assert written == {"ACME.NS": 2, "BOLT.NS": 1}
    rows = store.query("SELECT * FROM sentiment_log ORDER BY ticker, source")
    assert [(r["ticker"], r["source"], r["score"]) for r in rows] == [
        ("ACME.NS", "Acme Corp profit jumps 40% on record orders", 0.8),
        ("ACME.NS", "Acme Corp wins export contract", 0.4),
        ("BOLT.NS", "Bolt Industries shares crash after fraud probe", -0.9)]
    for r in rows:
        stamp = datetime.fromisoformat(r["timestamp"])
        assert stamp.tzinfo is not None and stamp == NOW
        assert r["model_version"] == VERSION

    card = sentiment.card_sentiment("ACME.NS", store=store, now=NOW + timedelta(hours=1))
    assert card.available and card.n == 2 and card.score == pytest.approx(0.6)
    assert card.model_version == VERSION and card.as_of == NOW.isoformat()
    # a later run scoring the same headlines again does not count them twice
    log(store, lambda texts: [by_headline[t] for t in texts], now=NOW + timedelta(hours=2))
    again = sentiment.card_sentiment("ACME.NS", store=store, now=NOW + timedelta(hours=3))
    assert again.n == 2 and again.score == pytest.approx(0.6)
    assert again.as_of == (NOW + timedelta(hours=2)).isoformat()


def test_sentiment_does_not_change_p_adj_or_ranking(tmp_path):
    def run(name, score):
        store = StateStore(tmp_path / f"{name}.sqlite")
        log(store, constant(score))
        setup = Setup({t: _event(t) for t in TICKERS})
        result = scan(NOW.date(), reader=setup.reader, store=store, fetch=setup.fetch, now=NOW,
                      kit=_kit({"ACME.NS": 0.60, "BOLT.NS": 0.55}), funnel=setup.funnel,
                      detect=setup.detect, status_fn=setup.status_fn)
        cards = [sentiment.attach_sentiment(c.to_record(), store=store, now=NOW)
                 for c in result.immediate + result.watchlist]
        store.close()
        return result, cards

    good, good_cards = run("positive", 1.0)
    bad, bad_cards = run("negative", -1.0)
    records = lambda r: [c.to_record() for c in r.immediate + r.watchlist]
    assert records(good) == records(bad)
    assert good.stage_counts == bad.stage_counts and good.wait == bad.wait
    assert [c["ticker"] for c in good_cards] == ["ACME.NS", "BOLT.NS"]
    strip = lambda cards: [{k: v for k, v in c.items() if k != "sentiment"} for c in cards]
    assert strip(good_cards) == strip(bad_cards) == records(good)
    assert {c["sentiment"]["score"] for c in good_cards} == {1.0}
    assert {c["sentiment"]["score"] for c in bad_cards} == {-1.0}


def test_sentiment_not_imported_by_features_models_research():
    """Rule 9 (D9): the sentiment log never reaches training, labels, backtests or the score.
    No file in features/, models/, research/, core/, data/ or decision/ imports the sentiment
    agent or reads its table; only the sentiment agent imports the FinBERT scorer."""
    banned = re.compile(r"agents\.sentiment|agents import [^\n]*\bsentiment\b|sentiment_log")
    hits = []
    for rel, path in repo_python_files():
        source = path.read_text(encoding="utf-8")
        if rel.split("/")[0] in ("features", "models", "research", "data", "decision") or \
                (rel.startswith("core/") and rel != "core/state.py"):
            if banned.search(source):
                hits.append(rel)
        if "sentiment_model" in source and rel not in ("agents/sentiment.py",
                                                      "models/sentiment_model.py") \
                and not rel.startswith("tests/"):
            hits.append(f"{rel} imports the scorer")
    assert hits == []


def test_sentiment_missing_is_shown_as_unavailable(store, caplog):
    none = sentiment.card_sentiment("ACME.NS", store=store, now=NOW)
    assert not none.available and none.score is None and none.n == 0
    assert none.to_record()["label"] == sentiment.UNAVAILABLE

    log(store, constant(0.5))                                   # old: past the window
    later = NOW + timedelta(hours=config.SENTIMENT_WINDOW_HOURS, minutes=1)
    assert not sentiment.card_sentiment("ACME.NS", store=store, now=later).available
    assert sentiment.card_sentiment("ACME.NS", store=store,
                                    now=NOW + timedelta(hours=1)).to_record()["label"] == "positive"

    def broken(texts):
        raise RuntimeError("checkpoint missing")
    fresh = StateStore(store.path.parent / "fresh.sqlite")
    assert log(fresh, broken) == {"ACME.NS": 0, "BOLT.NS": 0}   # logged, and the scan goes on
    assert "checkpoint missing" in caplog.text
    card = sentiment.attach_sentiment({"ticker": "ACME.NS"}, store=fresh, now=NOW)
    assert card["sentiment"]["label"] == sentiment.UNAVAILABLE
    fresh.close()


@pytest.mark.parametrize("score, label", [(0.6, "positive"), (-0.6, "negative"), (0.05, "neutral"),
                                          (config.SENTIMENT_NEUTRAL_BAND, "neutral")])
def test_sentiment_label_from_score(score, label):
    card = sentiment.Sentiment("X.NS", True, score, 1, VERSION, NOW.isoformat())
    assert card.to_record()["label"] == label


@pytest.mark.slow
def test_real_finbert_on_three_headlines():
    from models.sentiment_model import finbert_scorer, model_version
    scores = finbert_scorer()(["Acme Corp profit jumps 40% on record orders",
                               "Acme Corp shares crash after fraud probe",
                               "Acme Corp board meeting on 5 December"])
    assert scores[0] > 0.5 and scores[1] < -0.5 and abs(scores[2]) < 0.2
    assert all(-1.0 <= s <= 1.0 for s in scores)
    assert model_version() == f"{config.FINBERT_MODEL}@{config.FINBERT_REVISION[:7]}"
