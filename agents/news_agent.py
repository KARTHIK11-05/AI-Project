"""News ingestion: feeds, entity linking and de-duplication (Task 4.2, TRD 11.1, D58).

Each feed in `config.NEWS_FEEDS` names its outlet and trust tier; every item read from it
takes that tier. Items are linked only to the tickers the system holds (open positions)
or watches (watchlist rows still "watching"), by company name or exchange symbol. Items
about one ticker whose headlines are near-identical (word overlap at least
`NEWS_DUPLICATE_SIMILARITY`, within `NEWS_DUPLICATE_HOURS` of the story's first item) form
one cluster, and a cluster's sources count each outlet once. A story that credits another
outlet ("(PTI)", "according to Reuters") repeats it: the credited outlet is the source and
the carrier adds nothing (TRD 11.1, D57). The verifier (Task 4.3) rates the cluster from
`Cluster.sources()`, which has the same shape as the labelled set's sources.

Network access sits behind `fetch` (default `http_fetch`); a feed that fails or returns no
items is recorded in `FetchResult.failures` and the other feeds carry on.

The cycle that classifies, verifies and writes `news_events` is added in Task 4.6. This
module reads the `positions` table and never writes it (TRD 11.3).
"""
from __future__ import annotations

import calendar as _calendar
import hashlib
import html
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import pandas as pd

import config
from core.calendar import IST
from data.build_universe import HTTP_HEADERS, read_universe

WATCHING = "watching"                 # the watchlist status the scanner writes
# trailing words dropped from a listed name to get the name a headline uses
_NAME_SUFFIXES = ("limited", "ltd", "l", "inc", "plc")
_NAME_COUNTRY = "india"               # "Maruti Suzuki India" is also "Maruti Suzuki"
# words ignored when comparing headlines
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or says said the to "
    "was were will with after amid over new".split())
# feeds that give a date without a zone (NSE: "19-Nov-2026 18:39:25") give it in IST
_NAIVE_DATE_FORMATS = ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%Y-%m-%d %H:%M:%S")
_CREDIT_PATTERNS = (r"\({name}\)", r"\baccording to {name}\b", r"\breported by {name}\b",
                    r"\bciting {name}\b", r"\b{name} reported\b", r"\b{name} said\b")


@dataclass(frozen=True)
class Feed:
    outlet: str
    tier: int
    url: str


@dataclass(frozen=True)
class FeedFailure:
    outlet: str
    url: str
    reason: str


@dataclass(frozen=True)
class NewsItem:
    id: str
    outlet: str
    tier: int
    title: str
    summary: str
    link: str
    published: datetime               # timezone-aware; the fetch time when the feed gives none
    feed_url: str
    repeats: str | None = None        # the outlet this story credits, if any

    @property
    def text(self) -> str:
        return f"{self.title} {self.summary}".strip()


@dataclass(frozen=True)
class FetchResult:
    items: tuple[NewsItem, ...]
    failures: tuple[FeedFailure, ...]
    dropped_old: int                  # items older than NEWS_MAX_AGE_HOURS


@dataclass(frozen=True)
class Cluster:
    """One story about one ticker: near-identical items, oldest first."""
    id: str
    ticker: str
    items: tuple[NewsItem, ...]

    @property
    def headline(self) -> str:
        return self.items[0].title

    @property
    def first_seen(self) -> datetime:
        return self.items[0].published

    def sources(self) -> list[dict]:
        """One entry per outlet, in order of first appearance: {name, tier}, plus `repeats`
        when every item from that outlet credits another. Each credited outlet that has no
        item of its own follows as {name, tier, note: "credited by <outlet>"}."""
        tiers = outlet_tiers()
        own: dict[str, dict] = {}
        for item in self.items:
            entry = own.setdefault(item.outlet, {"name": item.outlet, "tier": item.tier,
                                                 "repeats": item.repeats})
            if item.repeats is None:
                entry["repeats"] = None
        out = [{k: v for k, v in e.items() if v is not None} for e in own.values()]
        credited = [(e["repeats"], e["name"]) for e in own.values() if e["repeats"]]
        for name, carrier in credited:
            if name not in own and name not in {s["name"] for s in out}:
                out.append({"name": name, "tier": tiers[name], "note": f"credited by {carrier}"})
        return out

    @property
    def outlets(self) -> tuple[str, ...]:
        """The independent outlets behind the story: sources that do not repeat another."""
        return tuple(s["name"] for s in self.sources() if "repeats" not in s)

    @property
    def corroboration(self) -> int:
        return len(self.outlets)


@dataclass(frozen=True)
class IngestResult:
    clusters: tuple[Cluster, ...]
    failures: tuple[FeedFailure, ...]
    n_items: int                      # items read, after de-duplicating links and the age cut
    n_linked: int                     # ... of which named at least one tracked ticker


Fetch = Callable[[Feed], "str | bytes"]


# --- Feeds --------------------------------------------------------------------------------

def feed_list() -> tuple[Feed, ...]:
    return tuple(Feed(outlet, tier, url) for outlet, tier, url in config.NEWS_FEEDS)


def outlet_tiers() -> dict[str, int]:
    """Tier of every outlet the system knows: those with feeds and those stories credit."""
    tiers = {outlet: tier for outlet, tier, _ in config.NEWS_FEEDS}
    tiers.update(dict(config.NEWS_CREDITED_OUTLETS))
    return tiers


def http_fetch(feed: Feed) -> bytes:
    import requests

    resp = requests.get(feed.url, headers=HTTP_HEADERS, timeout=config.NEWS_FETCH_TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.content


def fetch_feeds(feeds: Sequence[Feed] | None = None, *, fetch: Fetch | None = None,
                now: datetime | None = None) -> FetchResult:
    """Read every feed. One that raises or yields no items is recorded and skipped. Items
    older than NEWS_MAX_AGE_HOURS are dropped, and an outlet's item that two of its feeds
    carry (same link) is kept once."""
    import feedparser

    feeds = feed_list() if feeds is None else tuple(feeds)
    fetch = http_fetch if fetch is None else fetch
    now = _aware(now)
    oldest = now - timedelta(hours=config.NEWS_MAX_AGE_HOURS)
    items: list[NewsItem] = []
    failures: list[FeedFailure] = []
    dropped = 0
    for feed in feeds:
        try:
            parsed = feedparser.parse(fetch(feed))
            entries = list(parsed.entries)
            if not entries:
                reason = f"no items ({parsed.get('bozo_exception', 'empty feed')})"
                failures.append(FeedFailure(feed.outlet, feed.url, reason))
                continue
        except Exception as exc:          # noqa: BLE001 - one bad feed must not stop the rest
            failures.append(FeedFailure(feed.outlet, feed.url, f"{type(exc).__name__}: {exc}"))
            continue
        for entry in entries:
            item = _item(feed, entry, now)
            if item is None:
                continue
            if item.published < oldest:
                dropped += 1
                continue
            items.append(item)
    items.sort(key=lambda i: (i.published, i.outlet, i.link, i.feed_url))
    seen: set[tuple[str, str]] = set()
    unique = []
    for item in items:
        if (item.outlet, item.link) not in seen:
            seen.add((item.outlet, item.link))
            unique.append(item)
    return FetchResult(tuple(unique), tuple(failures), dropped)


def _aware(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(IST)
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    return now


def _item(feed: Feed, entry: Mapping, now: datetime) -> NewsItem | None:
    title = _plain(entry.get("title", ""))
    if not title:
        return None
    summary = _plain(entry.get("summary", ""))
    link = str(entry.get("link", "")).strip()
    published = _published(entry) or now
    key = f"{feed.outlet}|{link or title}"
    return NewsItem(id=hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], outlet=feed.outlet,
                    tier=feed.tier, title=title, summary=summary, link=link,
                    published=published, feed_url=feed.url,
                    repeats=credited_outlet(f"{title} {summary}", feed.outlet))


def _plain(text: object) -> str:
    """Tags removed, entities decoded, whitespace collapsed."""
    text = re.sub(r"<[^>]*>", " ", str(text or ""))
    text = html.unescape(text).replace("\xa0", " ")
    return " ".join(text.split())


def _published(entry: Mapping) -> datetime | None:
    get = lambda key: dict.get(entry, key)      # noqa: E731 - plain reads, no feedparser aliasing
    parsed = get("published_parsed") or get("updated_parsed")
    if parsed:
        return datetime.fromtimestamp(_calendar.timegm(parsed), tz=timezone.utc).astimezone(IST)
    raw = str(get("published") or get("updated") or "").strip()
    for fmt in _NAIVE_DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=IST)
        except ValueError:
            continue
    return None


def credited_outlet(text: str, outlet: str) -> str | None:
    """The first known press or wire outlet, other than `outlet`, that `text` credits for
    the story. Official sources (tier 0) are never taken from a story's word: they count
    only through their own feed."""
    best: tuple[int, str] | None = None
    for name, tier in outlet_tiers().items():
        if name == outlet or tier == 0:
            continue
        for pattern in _CREDIT_PATTERNS:
            m = re.search(pattern.format(name=re.escape(name)), text, flags=re.IGNORECASE)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), name)
    return None if best is None else best[1]


# --- Entity linking -----------------------------------------------------------------------

def tracked_tickers(store) -> list[str]:
    """Held (open positions) and watched (watchlist rows still watching) tickers."""
    rows = store.query("SELECT ticker FROM positions WHERE status = 'open'")
    rows += store.query("SELECT ticker FROM watchlist WHERE status = ?", (WATCHING,))
    return sorted({r["ticker"] for r in rows})


def ticker_names(tickers: Iterable[str], *, universe: pd.DataFrame | Path | None = None
                 ) -> dict[str, tuple[str, ...]]:
    """Per ticker, the names a story may use: the listed name without its legal suffix
    (and without a trailing "India"), lower case, then the exchange symbols at least
    NEWS_MIN_SYMBOL_LENGTH long. A ticker missing from the universe gets its symbol."""
    if not isinstance(universe, pd.DataFrame):
        universe = read_universe(universe)
    rows = {r["ticker"]: r for r in universe.to_dict("records")}
    out: dict[str, tuple[str, ...]] = {}
    for ticker in tickers:
        row = rows.get(ticker)
        names: list[str] = []
        symbols = [ticker.rsplit(".", 1)[0]]
        if row is not None:
            words = _words(row.get("name", ""))
            while words and words[-1] in _NAME_SUFFIXES:
                words.pop()
            if words:
                names.append(" ".join(words))
            if len(words) > 2 and words[-1] == _NAME_COUNTRY and words[-2] not in _STOPWORDS:
                names.append(" ".join(words[:-1]))
            symbols = [row.get("nse_symbol", ""), row.get("bse_symbol", "")]
        for s in symbols:
            s = str(s or "").strip()
            if len(s) >= config.NEWS_MIN_SYMBOL_LENGTH and s not in names:
                names.append(s)
        out[ticker] = tuple(dict.fromkeys(names))
    return out


def link_tickers(item: NewsItem, names: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """Tickers whose name appears in the item as whole words (any case), or whose symbol
    appears as a whole word in capitals, in `names` order."""
    text = item.text
    words = f" {' '.join(_words(text))} "
    linked = []
    for ticker, variants in names.items():
        for v in variants:
            hit = (re.search(rf"(?<![A-Za-z0-9]){re.escape(v)}(?![A-Za-z0-9])", text)
                   if v.isupper() else f" {v} " in words)
            if hit:
                linked.append(ticker)
                break
    return tuple(linked)


def _words(text: object) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower().replace("&", " and "))


# --- De-duplication -----------------------------------------------------------------------

def similarity(a: str, b: str) -> float:
    """Jaccard overlap of two headlines' words, common words ignored."""
    wa = set(_words(a)) - _STOPWORDS
    wb = set(_words(b)) - _STOPWORDS
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def cluster_stories(linked: Iterable[tuple[NewsItem, str]]) -> tuple[Cluster, ...]:
    """Single-link clustering per ticker, oldest item first: an item joins the first open
    story of its ticker that began at most NEWS_DUPLICATE_HOURS before it and holds a
    headline at least NEWS_DUPLICATE_SIMILARITY alike; otherwise it starts a story."""
    window = timedelta(hours=config.NEWS_DUPLICATE_HOURS)
    stories: list[tuple[str, list[NewsItem]]] = []
    for item, ticker in sorted(linked, key=lambda p: (p[0].published, p[0].outlet, p[0].id, p[1])):
        for t, members in stories:
            if (t == ticker and item.published - members[0].published <= window
                    and any(similarity(item.title, m.title) >= config.NEWS_DUPLICATE_SIMILARITY
                            for m in members)):
                members.append(item)
                break
        else:
            stories.append((ticker, [item]))
    clusters = [Cluster(hashlib.sha256(f"{t}|{m[0].id}".encode("utf-8")).hexdigest()[:16],
                        t, tuple(m)) for t, m in stories]
    return tuple(sorted(clusters, key=lambda c: (c.first_seen, c.ticker, c.id)))


def ingest(tickers: Iterable[str], *, feeds: Sequence[Feed] | None = None,
           fetch: Fetch | None = None, names: Mapping[str, Sequence[str]] | None = None,
           now: datetime | None = None) -> IngestResult:
    """Read the feeds, link items to `tickers` only and cluster them into stories."""
    tickers = sorted(set(tickers))
    if names is None:
        names = ticker_names(tickers)
    names = {t: tuple(names.get(t) or ticker_names([t], universe=_EMPTY_UNIVERSE)[t])
             for t in tickers}
    fetched = fetch_feeds(feeds, fetch=fetch, now=now)
    linked = [(item, ticker) for item in fetched.items for ticker in link_tickers(item, names)]
    return IngestResult(cluster_stories(linked), fetched.failures, len(fetched.items),
                        len({item.id for item, _ in linked}))


_EMPTY_UNIVERSE = pd.DataFrame(columns=["ticker", "nse_symbol", "bse_symbol", "name"])
