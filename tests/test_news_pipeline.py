"""Task 4.6: one news cycle, alerts and guardrails (TRD 11.1, 11.3, D65).

Feeds, prices and the LLM are fakes; the store is a fresh SQLite file per test.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

import config
from agents import event_classifier, impact_assessor, news_agent as na, source_verifier
from core.calendar import IST
from core.state import StateStore
from test_config import _assert_config_error, _replace_assignment
from test_news_ingest import fake_fetch, rss

pytestmark = pytest.mark.phase4

NOW = datetime(2026, 11, 20, 15, 0, tzinfo=IST)
ET = na.Feed("Economic Times", 1, "https://et.example/companies.rss")
BS = na.Feed("Business Standard", 1, "https://bs.example/companies.rss")
MINT = na.Feed("Mint", 2, "https://mint.example/companies.rss")
NSE = na.Feed("NSE", 0, "https://nse.example/announcements.xml")
FEEDS = (NSE, ET, BS, MINT)
TICKERS = ["ACME.NS", "BOLT.NS", "CRUX.NS", "DUNE.NS"]
NAMES = {"ACME.NS": ("acme corp",), "BOLT.NS": ("bolt industries",),
         "CRUX.NS": ("crux pharma",), "DUNE.NS": ("dune motors",)}
NAME = {"ACME.NS": "Acme Corp", "BOLT.NS": "Bolt Industries", "CRUX.NS": "Crux Pharma",
        "DUNE.NS": "Dune Motors"}


def rfc(hours_ago: float, now: datetime = NOW) -> str:
    return (now - timedelta(hours=hours_ago)).strftime("%a, %d %b %Y %H:%M:%S +0530")


def flat_reader(ticker, start, end, asof):
    """Every ticker, benchmark included, flat at 100 on business days up to `end`."""
    if pd.Timestamp(end) > pd.Timestamp(asof):
        raise AssertionError("read past the as-of date")
    idx = pd.bdate_range("2025-01-01", pd.Timestamp(end), name="date")
    return pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                         "volume": 1000}, index=idx)


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    for ticker in TICKERS[:2]:                              # held
        s.write_position({"trade_id": f"T-{ticker}", "ticker": ticker, "entry_date": "2026-11-02",
                          "entry": 100.0, "stop": 95.0, "target": 110.0, "status": "open",
                          "model_version": "xgb/v1"})
    for ticker in TICKERS[2:]:                              # watched
        s.write_watchlist({"ticker": ticker, "trigger_level": 50.0, "stop": 45.0,
                           "status": na.WATCHING})
    return s


def pages(**by_feed):
    """Feed url -> RSS page; feeds not given carry nothing."""
    out = {f.url: rss() for f in FEEDS}
    for feed, items in by_feed.items():
        out[{"nse": NSE, "et": ET, "bs": BS, "mint": MINT}[feed].url] = rss(*items)
    return out


def cycle(store, page_map, now=NOW, **kw):
    kw.setdefault("llm", None)
    kw.setdefault("reader", flat_reader)
    kw.setdefault("labelled", [])
    return na.run_cycle(store=store, now=now, feeds=FEEDS, fetch=fake_fetch(page_map),
                        names=NAMES, **kw)


def story(ticker, text, n, hours_ago=1.0):
    return (f"{NAME[ticker]} {text}", f"{NAME[ticker]} said on the matter.",
            f"https://news.example/{ticker}/{n}", rfc(hours_ago))


def rows(store):
    out = store.query("SELECT * FROM news_events ORDER BY id")
    for r in out:
        for col in ("sources", "impact"):
            if isinstance(r[col], str):
                r[col] = json.loads(r[col])
    return out


def confirmed_pages():
    """One story per ticker, each carried by two tier 1 outlets: confirmed."""
    return pages(et=[story(t, "CEO resigns with immediate effect", i) for i, t in enumerate(TICKERS)],
                 bs=[story(t, "CEO resigns with immediate effect", i + 10) for i, t in enumerate(TICKERS)])


# --- The task's tests ---------------------------------------------------------------------

@pytest.mark.gate
def test_news_no_position_write(store):
    """The four news modules neither import nor call any positions writer, and a run of the
    pipeline leaves the positions table byte-identical."""
    writer = StateStore.WRITERS["positions"]
    for module in (na, source_verifier, event_classifier, impact_assessor):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert writer not in source, module.__name__
        assert not re.search(r"(INSERT|UPDATE|DELETE|REPLACE)\b[^\n]*positions", source, re.IGNORECASE)

    def dump():
        conn = sqlite3.connect(store.path)
        try:
            return "\n".join(conn.iterdump())
        finally:
            conn.close()

    def positions():
        return [line for line in dump().splitlines() if "positions" in line]

    before = positions()
    result = cycle(store, confirmed_pages())
    assert result.written                                  # the cycle did write news events
    assert positions() == before


def test_alert_record_has_all_fields(store):
    cycle(store, confirmed_pages())
    alerts = na.alerts(store)
    assert alerts
    for alert in alerts:
        record = alert.to_record()
        assert set(na.ALERT_FIELDS) <= set(record)
        assert {"timestamp", "ticker", "category", "state", "confidence", "sources", "summary",
                "impact", "suggested_action"} <= set(record)
        assert datetime.fromisoformat(record["timestamp"]).tzinfo is not None
        assert record["state"] in config.NEWS_STATES and record["category"] in config.NEWS_CATEGORIES
        assert record["sources"] and all({"name", "tier"} <= set(s) for s in record["sources"])
        assert record["impact"]["severity"] in config.NEWS_SEVERITIES
        assert record["confidence"] == record["impact"]["confidence"]
        assert record["summary"] and NAME[record["ticker"]].split()[0] in record["summary"]


def test_suggested_action_is_always_review(store):
    cycle(store, confirmed_pages())
    cycle(store, pages(nse=[story("ACME.NS", "plant shut after fire, production halted", 50)]),
          now=NOW + timedelta(hours=1))
    alerts = na.alerts(store, unseen_only=False)
    assert len(alerts) >= 2
    assert {a.suggested_action for a in alerts} == {"review"}
    assert na.SUGGESTED_ACTION == "review"
    source = Path(na.__file__).read_text(encoding="utf-8").lower()
    for word in ("buy", "sell", "exit the", "close the position"):
        assert not re.search(rf"\b{word}\b", source), word


def test_rate_limit_per_ticker_and_total(store, monkeypatch):
    monkeypatch.setattr(config, "NEWS_ALERT_MAX_PER_TICKER", 2)
    monkeypatch.setattr(config, "NEWS_ALERT_MAX_TOTAL", 5)
    texts = ["CEO resigns", "factory fire halts output", "chairman passes away suddenly",
             "statutory auditor quits citing concerns", "court rules against company"]
    acme = [story("ACME.NS", t, i) for i, t in enumerate(texts)]
    others = [story(t, "CFO resigns", 20 + i) for i, t in enumerate(TICKERS[1:])]
    result = cycle(store, pages(nse=acme + others))       # all official: confirmed
    assert len(result.written) == 8
    alerted = na.alerts(store)
    per_ticker = pd.Series([a.ticker for a in alerted]).value_counts()
    assert per_ticker["ACME.NS"] == 2 and per_ticker.max() <= 2
    assert len(alerted) == 5
    assert len(result.alerted) == 5 and len(result.held_back) == 3

    # the next cycle inside the window adds nothing; after it, held-back alerts go out
    assert cycle(store, pages(), now=NOW + timedelta(hours=1)).alerted == ()
    later = cycle(store, pages(), now=NOW + timedelta(hours=config.NEWS_ALERT_WINDOW_HOURS, minutes=1))
    assert len(later.alerted) == 2                          # ACME's per-ticker limit again
    assert len(na.alerts(store, unseen_only=False)) == 7


def test_duplicate_alert_not_repeated(store):
    first = cycle(store, confirmed_pages())
    assert len(first.alerted) == len(TICKERS)
    again = cycle(store, confirmed_pages(), now=NOW + timedelta(minutes=5))
    assert again.alerted == () and again.written == ()      # same story, same sources: untouched
    assert len(na.alerts(store)) == len(TICKERS)
    assert {r["id"] for r in rows(store)} == set(first.written)


def test_rising_state_alerts_again(store):
    one = pages(et=[story("ACME.NS", "CEO resigns with immediate effect", 1)])
    cycle(store, one)
    (row,) = rows(store)
    assert row["state"] == "developing"
    na.acknowledge(store, row["id"])
    assert na.alerts(store) == []
    two = pages(et=[story("ACME.NS", "CEO resigns with immediate effect", 1)],
                bs=[story("ACME.NS", "CEO resigns with immediate effect", 2)])
    result = cycle(store, two, now=NOW + timedelta(minutes=5))
    assert result.alerted == (row["id"],)
    (alert,) = na.alerts(store)
    assert alert.state == "confirmed" and not alert.acknowledged


def test_alert_unseen_until_acknowledged(store):
    cycle(store, confirmed_pages())
    unseen = na.alerts(store)
    assert len(unseen) == len(TICKERS) and not any(a.acknowledged for a in unseen)
    na.acknowledge(store, unseen[0].id)
    assert [a.id for a in na.alerts(store)] == [a.id for a in unseen[1:]]
    seen = {a.id: a for a in na.alerts(store, unseen_only=False)}
    assert seen[unseen[0].id].acknowledged
    # a later cycle carrying the same story keeps it acknowledged
    cycle(store, confirmed_pages(), now=NOW + timedelta(minutes=5))
    assert unseen[0].id not in {a.id for a in na.alerts(store)}
    with pytest.raises(KeyError):
        na.acknowledge(store, "no-such-event")


def test_cycle_survives_one_bad_item(store, monkeypatch):
    real = event_classifier.classify

    def classify(headline, summary="", *, llm=None):
        if "Bolt" in headline:
            raise RuntimeError("bad item")
        return real(headline, summary, llm=llm)

    monkeypatch.setattr(event_classifier, "classify", classify)
    result = cycle(store, confirmed_pages())
    assert [t for t in result.errors] and len(result.errors) == 1
    assert "bad item" in result.errors[0][1]
    assert {r["ticker"] for r in rows(store)} == set(TICKERS) - {"BOLT.NS"}


# --- Further rules ------------------------------------------------------------------------

def test_unconfirmed_story_is_stored_without_estimate_or_alert(store):
    result = cycle(store, pages(mint=[story("CRUX.NS", "said to explore stake sale", 1)]))
    (row,) = rows(store)
    assert (row["state"], row["impact"], row["confidence"]) == ("unconfirmed", None, None)
    assert result.alerted == () and na.alerts(store) == []


def test_routine_story_is_stored_but_not_alerted(store):
    result = cycle(store, pages(nse=[story("BOLT.NS", "declares interim dividend", 1)]))
    (row,) = rows(store)
    assert (row["state"], row["impact"]["severity"]) == ("confirmed", "low")
    assert result.alerted == () and result.held_back == () and na.alerts(store) == []


def test_only_tracked_tickers_are_linked(store):
    page = pages(nse=[("Zeta Ltd CEO resigns", "x", "https://news.example/z", rfc(1))])
    result = cycle(store, page)
    assert result.written == () and rows(store) == []
    assert result.tickers == tuple(sorted(TICKERS))


def test_official_denial_downgrades_a_press_story(store):
    cycle(store, confirmed_pages())                        # ACME confirmed by two tier 1 outlets
    acme = next(r for r in rows(store) if r["ticker"] == "ACME.NS")
    denial = pages(nse=[("Acme Corp denies CEO resignation report", "The report is baseless.",
                         "https://nse.example/acme-denial", rfc(0.5, NOW + timedelta(hours=1)))])
    result = cycle(store, denial, now=NOW + timedelta(hours=1))
    assert [(r.event_id, r.from_state, r.to_state) for r in result.reversals] == \
        [(acme["id"], "confirmed", "developing")]
    after = next(r for r in rows(store) if r["id"] == acme["id"])
    assert after["state"] == "developing"
    assert any(s.get("denies") for s in after["sources"])
    # the press story carried again, now by a third outlet too, keeps its denial
    more = confirmed_pages()
    more[MINT.url] = rss(story("ACME.NS", "CEO resigns with immediate effect", 30))
    result = cycle(store, more, now=NOW + timedelta(hours=2))
    assert acme["id"] in result.written
    after = next(r for r in rows(store) if r["id"] == acme["id"])
    assert "Mint" in {s["name"] for s in after["sources"]}
    assert after["state"] == "developing"


def test_written_rows_feed_the_event_veto(store):
    from decision.vetoes import event_veto
    cycle(store, pages(nse=[story("DUNE.NS", "regulator cancels licence of main business", 1)]))
    (row,) = rows(store)
    assert row["state"] == "confirmed"
    expected = [row["id"]] if row["impact"]["severity"] in ("high", "critical") else []
    assert event_veto("DUNE.NS", store=store, now=NOW) == expected


def test_old_database_gains_the_new_column(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE news_events (id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, "
                 "ticker TEXT NOT NULL, category TEXT NOT NULL, state TEXT NOT NULL, "
                 "confidence TEXT, sources TEXT NOT NULL, summary TEXT NOT NULL, impact TEXT, "
                 "acknowledged INTEGER NOT NULL DEFAULT 0)")
    conn.commit()
    conn.close()
    store = StateStore(path)
    assert "alerted_at" in {r["name"] for r in store.query("SELECT name FROM pragma_table_info('news_events')")}


@pytest.mark.parametrize("name,bad", [
    ("NEWS_ALERT_STATES", "('confirmed', 'rumour')"),
    ("NEWS_ALERT_MIN_SEVERITY", "'severe'"),
    ("NEWS_ALERT_WINDOW_HOURS", "0"),
    ("NEWS_ALERT_MAX_PER_TICKER", "0"),
    ("NEWS_ALERT_MAX_TOTAL", "1"),
])
def test_alert_parameters_validated(tmp_path, name, bad):
    _assert_config_error(tmp_path, _replace_assignment(name, bad), name)


@pytest.mark.network
def test_live_cycle_writes_sensible_rows(tmp_path):
    """Checkpoint 4A: one cycle against the real feeds, Ollama and the price lake, into a
    fresh store that watches large, often-reported companies."""
    store = StateStore(tmp_path / "state.sqlite")
    for ticker in ("RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "SBIN.NS",
                   "BHARTIARTL.NS", "ITC.NS", "LT.NS", "TATASTEEL.NS", "ADANIENT.NS", "WIPRO.NS"):
        store.write_watchlist({"ticker": ticker, "trigger_level": 1.0, "stop": 0.5,
                               "status": na.WATCHING})
    result = na.run_cycle(store=store)
    assert result.errors == ()
    assert len(result.failures) < len(config.NEWS_FEEDS)
    for r in rows(store):
        assert r["category"] in config.NEWS_CATEGORIES and r["state"] in config.NEWS_STATES
        assert datetime.fromisoformat(r["timestamp"]).tzinfo is not None
        assert r["sources"] and r["summary"]
        if r["state"] == "unconfirmed":
            assert r["impact"] is None
        else:
            assert r["impact"]["severity"] in config.NEWS_SEVERITIES
            assert r["impact"]["band"] in impact_assessor.band_labels()
    assert set(result.alerted) <= {r["id"] for r in rows(store)}
