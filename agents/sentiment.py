"""FinBERT sentiment log (TRD 11.4, Task 4.8, D9, D68): display-only context on the cards.

`log_sentiment` reads the feeds for the given tickers (the news agent's ingestion), scores
each story's headline and writes one `sentiment_log` row per headline: the ticker, the time
it was scored, the headline as `source`, the score (-1 to +1) and the model version.
`card_sentiment` is what a card shows: the mean score of the distinct headlines logged on the
ticker in the last `SENTIMENT_WINDOW_HOURS`, or "unavailable".

Sentiment carries no backtest claim. It never enters training, labels, backtests, the gate
or the ranking; nothing in features/, models/, research/, data/ or decision/ reads it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Iterable, Mapping, Sequence

import config
from agents.news_agent import Feed, Fetch, ingest
from core.calendar import IST

log = logging.getLogger(__name__)

UNAVAILABLE = "unavailable"
Scorer = Callable[[Sequence[str]], list[float]]


@dataclass(frozen=True)
class Sentiment:
    ticker: str
    available: bool
    score: float | None           # mean over the distinct headlines; None when unavailable
    n: int                        # headlines behind the score
    model_version: str | None
    as_of: str | None             # when the latest of them was scored

    @property
    def label(self) -> str:
        if not self.available:
            return UNAVAILABLE
        if abs(self.score) <= config.SENTIMENT_NEUTRAL_BAND:
            return "neutral"
        return "positive" if self.score > 0 else "negative"

    def to_record(self) -> dict:
        return {"score": self.score, "label": self.label, "n": self.n,
                "model_version": self.model_version, "as_of": self.as_of}


def default_scorer() -> tuple[Scorer, str]:
    from models.sentiment_model import finbert_scorer, model_version
    return finbert_scorer(), model_version()


def log_sentiment(tickers: Iterable[str], *, store, now: datetime | None = None,
                  feeds: Sequence[Feed] | None = None, fetch: Fetch | None = None,
                  names: Mapping[str, Sequence[str]] | None = None,
                  scorer: Scorer | None = None, model_version: str | None = None) -> dict[str, int]:
    """Scores the tickers' current headlines and logs them; returns rows written per ticker.
    A scorer that fails is logged and writes nothing, so a card shows "unavailable"."""
    now = now or datetime.now(IST)
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    tickers = sorted(set(tickers))
    written = {t: 0 for t in tickers}
    if not tickers:
        return written
    if scorer is None:
        scorer, model_version = default_scorer()
    if not model_version:
        raise ValueError("model_version is required with a custom scorer")
    clusters = ingest(tickers, feeds=feeds, fetch=fetch, names=names, now=now).clusters
    pairs = sorted({(c.ticker, c.headline) for c in clusters})
    if not pairs:
        return written
    try:
        scores = scorer([h for _, h in pairs])
        if len(scores) != len(pairs):
            raise ValueError(f"{len(scores)} scores for {len(pairs)} headlines")
    except Exception:
        log.exception("sentiment scoring failed for %d headlines", len(pairs))
        return written
    for (ticker, headline), score in zip(pairs, scores):
        store.write_sentiment(ticker=ticker, timestamp=now.isoformat(), source=headline,
                              score=float(score), model_version=model_version)
        written[ticker] += 1
    return written


def card_sentiment(ticker: str, *, store, now: datetime) -> Sentiment:
    """The card's sentiment on `ticker` at `now`: each headline's latest score in the window,
    averaged; unavailable when there is none."""
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    start = now - timedelta(hours=config.SENTIMENT_WINDOW_HOURS)
    latest: dict[str, tuple[datetime, float, str]] = {}
    for r in store.query("SELECT timestamp, source, score, model_version FROM sentiment_log "
                         "WHERE ticker = ?", (ticker,)):
        stamp = datetime.fromisoformat(r["timestamp"])
        if stamp.tzinfo is None or not start <= stamp <= now:
            continue
        if r["source"] not in latest or stamp >= latest[r["source"]][0]:
            latest[r["source"]] = (stamp, float(r["score"]), r["model_version"])
    if not latest:
        return Sentiment(ticker, False, None, 0, None, None)
    newest = max(latest.values(), key=lambda v: v[0])
    mean = sum(v[1] for v in latest.values()) / len(latest)
    return Sentiment(ticker, True, round(mean, 4), len(latest), newest[2], newest[0].isoformat())


def attach_sentiment(record: Mapping, *, store, now: datetime) -> dict:
    """A candidate record with its card sentiment added under "sentiment"; every other field
    is returned unchanged."""
    return {**record, "sentiment": card_sentiment(record["ticker"], store=store, now=now).to_record()}
