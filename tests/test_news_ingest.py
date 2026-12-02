"""Task 4.2: news ingestion, entity linking and de-duplication (TRD 11.1, D58)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import config
from agents import news_agent as na
from core.calendar import IST
from core.state import StateStore
from test_config import SOURCE, _assert_config_error

pytestmark = pytest.mark.phase4

NOW = datetime(2026, 11, 19, 18, 0, tzinfo=IST)
ET_MARKETS = na.Feed("Economic Times", 1, "https://et.example/markets.rss")
ET_COMPANIES = na.Feed("Economic Times", 1, "https://et.example/companies.rss")
BS = na.Feed("Business Standard", 1, "https://bs.example/companies.rss")
MINT = na.Feed("Mint", 2, "https://mint.example/companies.rss")
NSE = na.Feed("NSE", 0, "https://nse.example/announcements.xml")

UNIVERSE = pd.DataFrame({
    "ticker": ["TATAMOTORS.NS", "INFY.NS", "ITC.NS", "WIPRO.NS"],
    "nse_symbol": ["TATAMOTORS", "INFY", "ITC", "WIPRO"],
    "bse_symbol": ["TATAMOTORS", "INFY", "ITC", "WIPRO"],
    "name": ["Tata Motors Limited", "Infosys Limited", "ITC Limited", "Wipro Limited"],
})


def rss(*items: tuple[str, str, str, str | None]) -> str:
    """An RSS 2.0 document; each item is (title, description, link, pubDate or None)."""
    body = []
    for title, description, link, pub in items:
        date_tag = f"<pubDate>{pub}</pubDate>" if pub else ""
        body.append(f"<item><title>{title}</title><link>{link}</link>"
                    f"<description><![CDATA[{description}]]></description>{date_tag}</item>")
    return ('<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>'
            f"<title>test</title>{''.join(body)}</channel></rss>")


def rfc(hours_ago: float) -> str:
    """An RFC 822 date `hours_ago` before NOW, written in IST as Indian feeds do."""
    return (NOW - timedelta(hours=hours_ago)).strftime("%a, %d %b %Y %H:%M:%S +0530")


def fake_fetch(pages: dict[str, object]):
    """A stand-in for the network: url -> page text, or an exception to raise."""
    def fetch(feed: na.Feed) -> str:
        page = pages[feed.url]
        if isinstance(page, Exception):
            raise page
        return page
    return fetch


def names() -> dict[str, tuple[str, ...]]:
    return na.ticker_names(list(UNIVERSE["ticker"]), universe=UNIVERSE)


# --- Tests named in tasks/todo.md -------------------------------------------------------

def test_source_tier_assigned_from_config():
    """Every configured feed becomes a Feed with its configured outlet and tier, and each
    item takes the tier of the feed it came from, whatever its text says."""
    feeds = na.feed_list()
    assert [(f.outlet, f.tier, f.url) for f in feeds] == [tuple(f) for f in config.NEWS_FEEDS]
    assert {f.tier for f in feeds} <= set(range(len(config.NEWS_SOURCE_TIERS)))

    page = rss(("Official: Infosys board approves buyback", "Exchange filing says so",
                "https://x.example/1", rfc(1)))
    result = na.fetch_feeds(feeds, fetch=lambda feed: page, now=NOW)
    assert not result.failures
    by_url = {f.url: f for f in feeds}
    assert len(result.items) == len({f.outlet for f in feeds})     # one per outlet (same link)
    for item in result.items:
        feed_tiers = {f.tier for f in feeds if f.outlet == item.outlet}
        assert feed_tiers == {item.tier}
        assert item.tier == by_url[item.feed_url].tier


def test_entity_linking_limited_to_holdings_and_watchlist(tmp_path):
    store = StateStore(tmp_path / "state.sqlite")
    common = {"entry_date": "2026-11-02", "entry": 100.0, "stop": 95.0, "target": 115.0,
              "model_version": "xgb/v1"}
    store.write_position({"trade_id": "t1", "ticker": "TATAMOTORS.NS", "status": "open", **common})
    store.write_position({"trade_id": "t2", "ticker": "WIPRO.NS", "status": "closed", **common})
    store.write_watchlist({"ticker": "INFY.NS", "trigger_level": 1500.0, "stop": 1440.0,
                           "status": "watching"})
    store.write_watchlist({"ticker": "ITC.NS", "trigger_level": 400.0, "stop": 380.0,
                           "status": "dropped"})
    tracked = na.tracked_tickers(store)
    assert tracked == ["INFY.NS", "TATAMOTORS.NS"]

    page = rss(
        ("Tata Motors recalls 10,000 vehicles", "", "https://et.example/a", rfc(1)),
        ("Infosys wins large deal", "", "https://et.example/b", rfc(1)),
        ("Wipro and ITC shares slip", "", "https://et.example/c", rfc(1)),
        ("ITCH.IO raises funds; Infosysx is not a company", "", "https://et.example/d", rfc(1)),
        ("Market wrap", "INFY and TATAMOTORS led the gainers", "https://et.example/e", rfc(1)),
    )
    result = na.ingest(tracked, feeds=[ET_MARKETS], fetch=fake_fetch({ET_MARKETS.url: page}),
                       names=names(), now=NOW)
    linked = {(c.ticker, c.headline) for c in result.clusters}
    assert linked == {("TATAMOTORS.NS", "Tata Motors recalls 10,000 vehicles"),
                      ("INFY.NS", "Infosys wins large deal"),
                      ("INFY.NS", "Market wrap"), ("TATAMOTORS.NS", "Market wrap")}
    assert result.n_items == 5 and result.n_linked == 3

    item = next(c.items[0] for c in result.clusters if c.headline.startswith("Tata Motors recalls"))
    assert na.link_tickers(item, names()) == ("TATAMOTORS.NS",)
    assert na.link_tickers(item, {}) == ()


def test_near_duplicate_stories_cluster():
    pages = {
        ET_MARKETS.url: rss(
            ("Tata Motors Q2 profit falls 20%", "", "https://et.example/q2", rfc(5)),
            ("Tata Motors launches new electric SUV", "", "https://et.example/ev", rfc(4)),
            ("Tata Motors Q2 net profit falls 20% YoY", "", "https://et.example/q2-later", rfc(-25)),
        ),
        ET_COMPANIES.url: rss(       # the same ET story in a second ET feed is one item
            ("Tata Motors Q2 profit falls 20%", "", "https://et.example/q2", rfc(5)),
        ),
        BS.url: rss(
            ("Tata Motors Q2 net profit falls 20% YoY", "", "https://bs.example/q2", rfc(3)),
        ),
    }
    feeds = [ET_MARKETS, ET_COMPANIES, BS]
    now = NOW + timedelta(hours=26)
    result = na.ingest(["TATAMOTORS.NS"], feeds=feeds, fetch=fake_fetch(pages), names=names(),
                       now=now)
    assert result.n_items == 4
    clusters = [[(i.outlet, i.link) for i in c.items] for c in result.clusters]
    assert clusters == [
        [("Economic Times", "https://et.example/q2"), ("Business Standard", "https://bs.example/q2")],
        [("Economic Times", "https://et.example/ev")],
        [("Economic Times", "https://et.example/q2-later")],    # past NEWS_DUPLICATE_HOURS
    ]
    first = result.clusters[0]
    assert first.headline == "Tata Motors Q2 profit falls 20%"
    assert first.first_seen == NOW - timedelta(hours=5)
    assert len({c.id for c in result.clusters}) == 3

    assert na.similarity("Tata Motors Q2 profit falls 20%",
                         "Tata Motors Q2 net profit falls 20% YoY") >= config.NEWS_DUPLICATE_SIMILARITY
    assert na.similarity("Tata Motors Q2 profit falls 20%",
                         "Tata Motors launches new electric SUV") < config.NEWS_DUPLICATE_SIMILARITY


def test_corroboration_counts_independent_outlets_only():
    """One per outlet; a story crediting another outlet counts for that outlet, not its own."""
    title = "Infosys board approves Rs 18,000 crore buyback"
    pages = {
        ET_MARKETS.url: rss((title, "", "https://et.example/1", rfc(4))),
        ET_COMPANIES.url: rss((title + " at premium", "", "https://et.example/2", rfc(3))),
        BS.url: rss((title, "Bengaluru, Nov 19 (PTI) The board of Infosys...",
                     "https://bs.example/1", rfc(2))),
        MINT.url: rss((title, "The buyback was approved, according to Business Standard.",
                       "https://mint.example/1", rfc(1))),
    }
    result = na.ingest(["INFY.NS"], feeds=[ET_MARKETS, ET_COMPANIES, BS, MINT],
                       fetch=fake_fetch(pages), names=names(), now=NOW)
    (cluster,) = result.clusters
    assert len(cluster.items) == 4
    assert cluster.sources() == [
        {"name": "Economic Times", "tier": 1},
        {"name": "Business Standard", "tier": 1, "repeats": "PTI"},
        {"name": "Mint", "tier": 2, "repeats": "Business Standard"},
        {"name": "PTI", "tier": 1, "note": "credited by Business Standard"},
    ]
    assert cluster.outlets == ("Economic Times", "PTI")
    assert cluster.corroboration == 2

    assert na.credited_outlet("Shares rose 3% (Reuters)", "Mint") == "Reuters"
    assert na.credited_outlet("Bloomberg reported on Tuesday", "Mint") == "Bloomberg"
    assert na.credited_outlet("Economic Times reported", "Economic Times") is None
    assert na.credited_outlet("A plain story", "Mint") is None
    assert na.credited_outlet("NSE said the filing was late", "Mint") is None   # official: own feed only


def test_feed_failure_does_not_stop_other_feeds():
    pages = {
        ET_MARKETS.url: ConnectionError("timed out"),
        BS.url: "<html>this is not a feed</html>",
        MINT.url: rss(("Infosys wins large deal", "", "https://mint.example/1", rfc(1))),
    }
    result = na.ingest(["INFY.NS"], feeds=[ET_MARKETS, BS, MINT], fetch=fake_fetch(pages),
                       names=names(), now=NOW)
    assert [(c.ticker, c.headline) for c in result.clusters] == [("INFY.NS", "Infosys wins large deal")]
    assert [(f.outlet, f.url) for f in result.failures] == [
        ("Economic Times", ET_MARKETS.url), ("Business Standard", BS.url)]
    assert "timed out" in result.failures[0].reason
    assert "no items" in result.failures[1].reason


# --- Further checks ---------------------------------------------------------------------

def test_dates_parsed_and_old_items_dropped():
    page = rss(
        ("Tata Motors Limited", "Tata Motors Limited has informed the Exchange about a board meeting",
         "https://nse.example/1", "19-Nov-2026 17:30:00"),          # NSE's format, IST
        ("Tata Motors names new CFO", "", "https://nse.example/2", None),          # no date
        ("Tata Motors old story", "", "https://nse.example/3",
         rfc(config.NEWS_MAX_AGE_HOURS + 1)),
        ("Tata Motors story at the age limit", "", "https://nse.example/4",
         rfc(config.NEWS_MAX_AGE_HOURS)),
        ("", "no title", "https://nse.example/5", rfc(1)),
    )
    result = na.fetch_feeds([NSE], fetch=lambda f: page, now=NOW)
    published = {i.title: i.published for i in result.items}
    assert published == {
        "Tata Motors Limited": datetime(2026, 11, 19, 17, 30, tzinfo=IST),
        "Tata Motors names new CFO": NOW,
        "Tata Motors story at the age limit": NOW - timedelta(hours=config.NEWS_MAX_AGE_HOURS),
    }
    assert all(i.published.tzinfo is not None for i in result.items)
    assert result.dropped_old == 1


def test_summary_is_plain_text():
    page = rss(("Infosys &amp; Wipro rally", '<img src="x.png"/><p>Shares <b>rose</b> 3%&nbsp;today</p>',
                "https://mint.example/1", rfc(1)))
    (item,) = na.fetch_feeds([MINT], fetch=lambda f: page, now=NOW).items
    assert item.title == "Infosys & Wipro rally"
    assert item.summary == "Shares rose 3% today"


def test_ticker_names_from_universe():
    got = names()
    assert got["TATAMOTORS.NS"] == ("tata motors", "TATAMOTORS")
    assert got["ITC.NS"] == ("itc", "ITC")
    got = na.ticker_names(["NEWCO.NS"], universe=UNIVERSE)
    assert got == {"NEWCO.NS": ("NEWCO",)}          # not in the universe: its symbol only
    india = pd.DataFrame({"ticker": ["MARUTI.NS", "SBIN.NS", "LT.NS"],
                          "nse_symbol": ["MARUTI", "SBIN", "LT"], "bse_symbol": ["", "SBIN", "LT"],
                          "name": ["Maruti Suzuki India Limited", "State Bank of India",
                                   "Larsen & Toubro Limited"]})
    got = na.ticker_names(["MARUTI.NS", "SBIN.NS", "LT.NS"], universe=india)
    assert got == {"MARUTI.NS": ("maruti suzuki india", "maruti suzuki", "MARUTI"),
                   "SBIN.NS": ("state bank of india", "SBIN"),          # never "state bank of"
                   "LT.NS": ("larsen and toubro", "L&T")}               # "LT" is too short; "L&T" from NEWS_NAME_ALIASES (D90)


def test_ingest_is_deterministic():
    pages = {
        ET_MARKETS.url: rss(("Tata Motors Q2 profit falls 20%", "", "https://et.example/q2", rfc(5)),
                            ("Infosys wins large deal", "", "https://et.example/i", rfc(2))),
        BS.url: rss(("Tata Motors Q2 net profit falls 20% YoY", "", "https://bs.example/q2", rfc(3))),
    }
    a = na.ingest(["TATAMOTORS.NS", "INFY.NS"], feeds=[ET_MARKETS, BS], fetch=fake_fetch(pages),
                  names=names(), now=NOW)
    b = na.ingest(["INFY.NS", "TATAMOTORS.NS"], feeds=[BS, ET_MARKETS], fetch=fake_fetch(pages),
                  names=names(), now=NOW)
    assert a.clusters == b.clusters
    assert [c.ticker for c in a.clusters] == ["TATAMOTORS.NS", "INFY.NS"]


def test_now_must_carry_a_timezone():
    with pytest.raises(ValueError, match="timezone"):
        na.fetch_feeds([MINT], fetch=lambda f: rss(), now=datetime(2026, 11, 19, 18, 0))


@pytest.mark.parametrize("value", [
    "(('NSE', 0, 'http://insecure.example/feed'),)",                    # not https
    "(('NSE', 4, 'https://nse.example/feed'),)",                        # tier out of range
    "(('NSE', 0, 'https://a.example/feed'), ('NSE', 1, 'https://b.example/feed'))",  # two tiers
    "(('NSE', 0, 'https://a.example/feed'), ('BSE', 0, 'https://a.example/feed'))",  # same url
    "()",
])
def test_news_feeds_validated(tmp_path, value):
    source = SOURCE.replace("\nvalidate(globals())", f"\nNEWS_FEEDS = {value}\nvalidate(globals())")
    assert source != SOURCE
    _assert_config_error(tmp_path, source, "NEWS_FEEDS")


def test_credited_outlets_validated(tmp_path):
    source = SOURCE.replace("\nvalidate(globals())",
                            "\nNEWS_CREDITED_OUTLETS = (('NSE', 1),)\nvalidate(globals())")
    _assert_config_error(tmp_path, source, "NEWS_CREDITED_OUTLETS")


@pytest.mark.network
def test_live_feeds_respond():
    """Every configured feed answers with current items (Checkpoint 4A)."""
    result = na.fetch_feeds(na.feed_list(), now=datetime.now(timezone.utc))
    assert not result.failures, result.failures
    assert {i.outlet for i in result.items} == {f.outlet for f in na.feed_list()}
