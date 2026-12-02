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

`run_cycle` (Task 4.6, D65) classifies, verifies and assesses each new or changed story,
stores it in `news_events`, applies official denials and sends the alerts that are due
within the rate limits; `alerts` and `acknowledge` serve the dashboard. This module reads
the `positions` table and never writes it (TRD 11.3).

    python -m agents.news_agent cycle [--trial | --db PATH] [--tickers T,...] [--log PATH]

runs one cycle and appends a line to the cycle log (Task 4.10, D71); `--trial` is the
live run: `NEWS_TRIAL_TICKERS` in its own store under `NEWS_TRIAL_DIR`.
"""
from __future__ import annotations

import calendar as _calendar
import functools
import hashlib
import html
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import pandas as pd

import config
from agents import event_classifier, impact_assessor, source_verifier
from core.calendar import IST
from data.build_universe import HTTP_HEADERS, read_universe

log = logging.getLogger(__name__)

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
    NEWS_MIN_SYMBOL_LENGTH long, then the short names in NEWS_NAME_ALIASES ("L&T", D90).
    A ticker missing from the universe gets its symbol."""
    aliases = dict(config.NEWS_NAME_ALIASES)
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
        names += [a.strip() for a in aliases.get(ticker, ())]
        out[ticker] = tuple(dict.fromkeys(names))
    return out


def link_tickers(item: NewsItem, names: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """Tickers named in the item's headline or description (see `named`), in `names` order."""
    return tuple(ticker for ticker, variants in names.items() if named(item.text, variants))


def named(text: str, variants: Sequence[str]) -> bool:
    """A name appears in the text as whole words (any case), or a name in capitals (a symbol,
    "L&T") appears as written."""
    words = f" {' '.join(_words(text))} "
    for v in variants:
        if (re.search(rf"(?<![A-Za-z0-9]){re.escape(v)}(?![A-Za-z0-9])", text)
                if v.isupper() else f" {' '.join(_words(v))} " in words):
            return True
    return False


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
    names = _names_for(tickers, names)
    fetched = fetch_feeds(feeds, fetch=fetch, now=now)
    linked = [(item, ticker) for item in fetched.items for ticker in link_tickers(item, names)]
    return IngestResult(cluster_stories(linked), fetched.failures, len(fetched.items),
                        len({item.id for item, _ in linked}))


_EMPTY_UNIVERSE = pd.DataFrame(columns=["ticker", "nse_symbol", "bse_symbol", "name"])


def _names_for(tickers: Sequence[str], names: Mapping[str, Sequence[str]] | None
               ) -> dict[str, tuple[str, ...]]:
    """Each ticker's names: those given, else from the universe, else its symbol."""
    if names is None:
        names = ticker_names(tickers)
    return {t: tuple(names.get(t) or ticker_names([t], universe=_EMPTY_UNIVERSE)[t]) for t in tickers}


# --- The cycle: classify, verify, assess, store, alert (Task 4.6, D65) ---------------------

SUGGESTED_ACTION = "review"           # an alert never instructs a trade (TRD 11.1)
ALERT_FIELDS = ("id", "timestamp", "ticker", "category", "state", "confidence", "sources",
                "summary", "impact", "suggested_action", "alerted_at", "acknowledged")
# unconfirmed 0, developing 1, confirmed 2
_STATE_RANK = {s: i for i, s in enumerate(reversed(source_verifier.STATES))}


@dataclass(frozen=True)
class Alert:
    id: str
    timestamp: str                    # the story's first item, ISO in IST
    ticker: str
    category: str
    state: str
    confidence: str | None
    sources: list
    summary: str
    impact: dict | None
    alerted_at: str
    acknowledged: bool
    suggested_action: str = SUGGESTED_ACTION

    def to_record(self) -> dict:
        return {f: getattr(self, f) for f in ALERT_FIELDS}


@dataclass(frozen=True)
class CycleResult:
    tickers: tuple[str, ...]
    written: tuple[str, ...]          # news_events ids added or changed this cycle
    alerted: tuple[str, ...]
    held_back: tuple[str, ...]        # due an alert but over a rate limit; they wait
    reversals: tuple[source_verifier.Reversal, ...]
    errors: tuple[tuple[str, str], ...]   # (story id, reason) for stories that failed
    failures: tuple[FeedFailure, ...]


def run_cycle(*, store, now: datetime | None = None, feeds: Sequence[Feed] | None = None,
              fetch: Fetch | None = None, names: Mapping[str, Sequence[str]] | None = None,
              llm=event_classifier.ollama_llm, reader=None,
              labelled: Sequence[Mapping] | None = None,
              tickers: Iterable[str] | None = None) -> CycleResult:
    """One news cycle for the tracked tickers (or `tickers`, as the live run names them,
    D71): ingest, classify, verify, assess, store in news_events, apply official denials,
    then send the alerts that are due within the rate limits. A story that fails is logged
    and skipped; the rest carry on."""
    now = _aware(now)
    tickers = tuple(sorted(set(tickers))) if tickers is not None else tuple(tracked_tickers(store))
    if not tickers:
        return CycleResult((), (), (), (), (), (), ())
    names = _names_for(tickers, names)
    ingested = ingest(tickers, feeds=feeds, fetch=fetch, names=names, now=now)
    stored = {r["id"]: r for r in _rows(store)}
    moves = _analog_moves(store, now, reader, labelled) if ingested.clusters else ()
    written, errors, reversals = [], [], []
    for cluster in ingested.clusters:
        try:
            row = _story_row(cluster, stored, moves=moves, llm=llm, now=now)
            if row is None:
                continue                              # known story, same sources
            store.write_news_event(row)
            stored[row["id"]] = row
            written.append(row["id"])
            for updated, reversal in _denials(cluster, row, stored, moves=moves, now=now):
                store.write_news_event(updated)
                stored[updated["id"]] = updated
                written.append(updated["id"])
                reversals.append(reversal)
        except Exception as exc:                      # one bad story must not stop the cycle
            log.exception("news story %s (%s) failed", cluster.id, cluster.ticker)
            errors.append((cluster.id, f"{type(exc).__name__}: {exc}"))
    alerted, held_back = _send_alerts(store, now, names=names)
    return CycleResult(tickers, tuple(dict.fromkeys(written)), alerted, held_back,
                       tuple(reversals), tuple(errors), ingested.failures)


def alerts(store, *, unseen_only: bool = True) -> list[Alert]:
    """Alerts sent, oldest first; by default only those not yet acknowledged."""
    out = [Alert(id=r["id"], timestamp=r["timestamp"], ticker=r["ticker"], category=r["category"],
                 state=r["state"], confidence=r["confidence"], sources=r["sources"],
                 summary=r["summary"], impact=r["impact"], alerted_at=r["alerted_at"],
                 acknowledged=bool(r["acknowledged"]))
           for r in _rows(store) if r["alerted_at"] and not (unseen_only and r["acknowledged"])]
    return sorted(out, key=lambda a: (a.alerted_at, a.timestamp, a.id))


def acknowledge(store, event_id: str) -> None:
    """Marks an alert seen (from the dashboard). KeyError for an unknown id."""
    rows = {r["id"]: r for r in _rows(store)}
    if event_id not in rows:
        raise KeyError(event_id)
    store.write_news_event({**rows[event_id], "acknowledged": 1})


def summarise(cluster: Cluster, classification, state: str) -> str:
    """The alert's summary, written from the labels; of the story it quotes only the
    headline, with the outlets that carried it."""
    outlets = ", ".join(s["name"] for s in cluster.sources())
    return (f"{state.capitalize()} {classification.category} story on {cluster.ticker}, "
            f"rated {classification.severity}. {outlets}: \"{cluster.headline}\"")


def _rows(store) -> list[dict]:
    rows = store.query("SELECT * FROM news_events ORDER BY timestamp, id")
    for r in rows:
        for col in ("sources", "impact"):
            if isinstance(r[col], str):
                r[col] = json.loads(r[col])
    return rows


def _analog_moves(store, now: datetime, reader, labelled):
    try:
        library = impact_assessor.past_events(store=store, labelled=labelled)
        return impact_assessor.analog_moves(library, asof=now.astimezone(IST).date(), reader=reader)
    except Exception:
        log.exception("analog moves unavailable; impact estimates have no analogs this cycle")
        return ()


def _with_links(cluster: Cluster) -> list[dict]:
    """The cluster's sources, each outlet with the links of its own items (so a later cycle
    finds the same story again however its items are ordered)."""
    links: dict[str, set[str]] = {}
    for item in cluster.items:
        links.setdefault(item.outlet, set()).add(item.link)
    return [{**s, "links": sorted(links[s["name"]])} if s["name"] in links else s
            for s in cluster.sources()]


def _links(row: Mapping) -> set[str]:
    return {link for s in row["sources"] for link in s.get("links", ())}


def _core(sources: Sequence[Mapping]) -> list[tuple]:
    return sorted((s["name"], s["tier"], s.get("repeats") or "") for s in sources if not s.get("denies"))


def _story_row(cluster: Cluster, stored: Mapping[str, dict], *, moves, llm, now) -> dict | None:
    sources = _with_links(cluster)
    links = {item.link for item in cluster.items}
    known = sorted((r for r in stored.values() if r["ticker"] == cluster.ticker and links & _links(r)),
                   key=lambda r: (r["timestamp"], r["id"]))
    previous = known[0] if known else None
    if previous is not None:
        if _core(previous["sources"]) == _core(sources):
            return None
        names_now = {s["name"] for s in sources}
        sources += [s for s in previous["sources"] if s.get("denies") and s["name"] not in names_now]
    event_id = previous["id"] if previous else cluster.id
    c = event_classifier.classify(cluster.headline, cluster.items[0].summary, llm=llm)
    state = source_verifier.verify(sources).state
    impact = impact_assessor.assess({"id": event_id, "category": c.category, "severity": c.severity,
                                     "state": state}, asof=now.astimezone(IST).date(), moves=moves)
    rose = previous is not None and _STATE_RANK[state] > _STATE_RANK[previous["state"]]
    keep = previous is not None and not rose
    return {"id": event_id,
            "timestamp": previous["timestamp"] if previous else cluster.first_seen.astimezone(IST).isoformat(),
            "ticker": cluster.ticker, "category": c.category, "state": state,
            "confidence": impact.confidence if impact else None, "sources": sources,
            "summary": summarise(cluster, c, state),
            "impact": impact.to_record() if impact else None,
            "acknowledged": previous["acknowledged"] if keep else 0,
            "alerted_at": previous["alerted_at"] if keep else None}


def _denials(cluster: Cluster, row: Mapping, stored: Mapping[str, dict], *, moves, now):
    """An official item that denies a report lowers the ticker's recent stories that no
    official source reported (TRD 11.1, D59, D65)."""
    official = [i for i in cluster.items if i.tier == source_verifier.OFFICIAL
                and source_verifier.is_denial(i.text)]
    if not official:
        return []
    oldest = now - timedelta(hours=config.NEWS_MAX_AGE_HOURS)
    out = []
    for target in sorted(stored.values(), key=lambda r: (r["timestamp"], r["id"])):
        if (target["ticker"] != cluster.ticker or target["id"] == row["id"]
                or target["state"] == source_verifier.UNCONFIRMED
                or datetime.fromisoformat(target["timestamp"]) < oldest
                or any(s["tier"] == source_verifier.OFFICIAL and not s.get("denies")
                       for s in target["sources"])):
            continue
        event = {"id": target["id"], "ticker": target["ticker"], "state": target["state"],
                 "sources": target["sources"]}
        updated, reversal = source_verifier.apply_denial(
            event, {"name": official[0].outlet, "tier": source_verifier.OFFICIAL}, now=now)
        if reversal is None:
            continue
        impact = None
        severity = (target["impact"] or {}).get("severity")
        if updated["state"] != source_verifier.UNCONFIRMED and severity:
            impact = impact_assessor.assess({"id": target["id"], "category": target["category"],
                                             "severity": severity, "state": updated["state"]},
                                            asof=now.astimezone(IST).date(), moves=moves)
        out.append(({**target, "state": updated["state"], "sources": updated["sources"],
                     "confidence": impact.confidence if impact else None,
                     "impact": impact.to_record() if impact else None},
                    reversal))
    return out


@functools.lru_cache(maxsize=1)
def _name_word_counts() -> dict[str, int]:
    """How many listed names use each word (suffixes dropped); empty if the universe cannot
    be read, so every word of a name then counts as distinctive."""
    try:
        universe = read_universe()
    except Exception:
        log.warning("universe unreadable: every word of a name counts in headlines")
        return {}
    counts: dict[str, int] = {}
    for name in universe["name"]:
        words = _words(name)
        while words and words[-1] in _NAME_SUFFIXES:
            words.pop()
        for w in set(words):
            counts[w] = counts.get(w, 0) + 1
    return counts


def in_headline(headline: str, variants: Sequence[str]) -> bool:
    """The headline names the stock (D90): one of its names, or a distinctive word of a name
    (at least 3 letters, used by at most NEWS_HEADLINE_WORD_MAX_NAMES listed names:
    "Reliance", "HDFC"), or the capitals of a name of three or more words ("SBI")."""
    if named(headline, variants):
        return True
    counts = _name_word_counts()
    short: list[str] = []
    for v in variants:
        if v.isupper():
            continue
        words = [w for w in _words(v) if w not in _STOPWORDS]
        short += [w for w in words if len(w) >= 3
                  and counts.get(w, 0) <= config.NEWS_HEADLINE_WORD_MAX_NAMES]
        if len(words) >= 3:
            short.append("".join(w[0] for w in words).upper())
    return named(headline, short)


_QUOTED = re.compile(r': "(.*)"\s*$', re.S)


def headline_of(row: Mapping) -> str:
    """The headline a stored story's summary quotes (`summarise` ends with it)."""
    m = _QUOTED.search(row.get("summary") or "")
    return m.group(1) if m else (row.get("summary") or "")


def _story_words(text: str, variants: Sequence[str]) -> set[str]:
    own = {w for v in variants for w in _words(v)}
    return set(_words(text)) - _STOPWORDS - own


def alert_block(row: Mapping, sent: Iterable[Mapping], names: Mapping[str, Sequence[str]]
                ) -> str | None:
    """Why a story otherwise due an alert stays stored only (D90), or None. `sent` holds the
    alerts already sent; `names` the stock names (none known: the headline is not checked).
    In order: the headline does not name the stock (a passing mention in the description);
    the headline is a broker's view or list (NEWS_VIEW_PATTERNS); an alert was sent on the
    stock for a story first seen within NEWS_REPEAT_HOURS whose headline, the stock's own
    names left out, shares at least NEWS_REPEAT_SIMILARITY of its words (a reworded repeat)."""
    head = headline_of(row)
    variants = tuple(names.get(row["ticker"], ()))
    if variants and not in_headline(head, variants):
        return "named only in the description"
    if any(re.search(p, head, re.IGNORECASE) for p in config.NEWS_VIEW_PATTERNS):
        return "a broker view or list"
    when = datetime.fromisoformat(row["timestamp"])
    window = timedelta(hours=config.NEWS_REPEAT_HOURS)
    mine = _story_words(head, variants)
    for other in sorted(sent, key=lambda r: (r["timestamp"], r["id"])):
        if (other["ticker"] != row["ticker"]
                or abs(datetime.fromisoformat(other["timestamp"]) - when) > window):
            continue
        theirs = _story_words(headline_of(other), variants)
        if mine | theirs and len(mine & theirs) / len(mine | theirs) >= config.NEWS_REPEAT_SIMILARITY:
            return f"a repeat of {other['id']}"
    return None


def _send_alerts(store, now: datetime, *, names: Mapping[str, Sequence[str]] | None = None
                 ) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Alerts every stored story that is due (an alert state, rated at least
    NEWS_ALERT_MIN_SEVERITY, not yet alerted, at most NEWS_MAX_AGE_HOURS old) and not held by
    `alert_block`, most serious first, while the per-ticker and total limits over the last
    NEWS_ALERT_WINDOW_HOURS allow; the rest wait for a later cycle."""
    rows = _rows(store)
    sent = [r for r in rows if r["alerted_at"]]
    since = now - timedelta(hours=config.NEWS_ALERT_WINDOW_HOURS)
    recent = [r for r in rows if r["alerted_at"] and datetime.fromisoformat(r["alerted_at"]) > since]
    per_ticker: dict[str, int] = {}
    for r in recent:
        per_ticker[r["ticker"]] = per_ticker.get(r["ticker"], 0) + 1
    total = len(recent)
    oldest = now - timedelta(hours=config.NEWS_MAX_AGE_HOURS)
    severity_rank = {s: i for i, s in enumerate(config.NEWS_SEVERITIES)}
    floor = severity_rank[config.NEWS_ALERT_MIN_SEVERITY]
    due = [r for r in rows if not r["alerted_at"] and r["state"] in config.NEWS_ALERT_STATES
           and severity_rank.get((r["impact"] or {}).get("severity"), -1) >= floor
           and datetime.fromisoformat(r["timestamp"]) >= oldest]
    due.sort(key=lambda r: (-_STATE_RANK[r["state"]],
                            -severity_rank.get((r["impact"] or {}).get("severity"), -1),
                            r["timestamp"], r["id"]))
    alerted, held_back = [], []
    for r in due:
        if alert_block(r, sent, names or {}) is not None:
            continue                                  # stored, never alerted (D90)
        if (per_ticker.get(r["ticker"], 0) < config.NEWS_ALERT_MAX_PER_TICKER
                and total < config.NEWS_ALERT_MAX_TOTAL):
            store.write_news_event({**r, "alerted_at": now.isoformat(), "acknowledged": 0})
            sent.append({**r, "alerted_at": now.isoformat()})
            per_ticker[r["ticker"]] = per_ticker.get(r["ticker"], 0) + 1
            total += 1
            alerted.append(r["id"])
        else:
            held_back.append(r["id"])
    return tuple(alerted), tuple(held_back)


# --- Command line (Task 4.10, D71) --------------------------------------------------------

HEARTBEAT = "news_agent"


def cycle_record(result: CycleResult | None, *, at: datetime, seconds: float,
                 error: str | None = None) -> dict:
    """One line of the cycle log: counts, the feeds that failed, and a crash if any."""
    r = result or CycleResult((), (), (), (), (), (), ())
    return {"at": at.isoformat(), "tickers": len(r.tickers), "written": len(r.written),
            "alerted": len(r.alerted), "held_back": len(r.held_back), "errors": len(r.errors),
            "failures": sorted({f.outlet for f in r.failures}), "seconds": round(seconds, 1),
            **({"crash": error} if error else {})}


def main(argv: Sequence[str] | None = None) -> int:
    """python -m agents.news_agent cycle [--trial | --db PATH] [--tickers T,...] [--log PATH]"""
    import argparse

    from core.state import StateStore

    parser = argparse.ArgumentParser(prog="python -m agents.news_agent",
                                     description="Run one news cycle.")
    parser.add_argument("command", choices=["cycle"])
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--trial", action="store_true",
                       help="the live run: NEWS_TRIAL_TICKERS in NEWS_TRIAL_DIR/state.sqlite")
    where.add_argument("--db", type=Path, help="state file (default: the system's state.sqlite)")
    parser.add_argument("--tickers", help="comma-separated tickers (default: held and watched)")
    parser.add_argument("--log", type=Path, help="append one JSON line per cycle to this file")
    args = parser.parse_args(argv)
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()] if args.tickers else None
    db, log_path = args.db, args.log
    if args.trial:
        db = config.NEWS_TRIAL_DIR / "state.sqlite"
        log_path = log_path or config.NEWS_TRIAL_DIR / "cycles.jsonl"
        tickers = tickers or list(config.NEWS_TRIAL_TICKERS)
    at, start = datetime.now(IST), time.perf_counter()
    store = StateStore(db)
    result, error = None, None
    try:
        result = run_cycle(store=store, tickers=tickers)
    except Exception as exc:                          # logged and recorded; the next cycle retries
        log.exception("news cycle failed")
        error = f"{type(exc).__name__}: {exc}"
    try:
        record = cycle_record(result, at=at, seconds=time.perf_counter() - start, error=error)
        problems = ([f"feeds failed: {', '.join(record['failures'])}"] if record["failures"] else [])
        problems += [f"{record['errors']} stories failed"] if record["errors"] else []
        problems += [f"cycle failed: {error}"] if error else []
        store.write_heartbeat(HEARTBEAT, last_error="; ".join(problems) or None, at=at.isoformat())
    finally:
        store.close()
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record, sort_keys=True))
    return 1 if error else 0


if __name__ == "__main__":
    raise SystemExit(main())
