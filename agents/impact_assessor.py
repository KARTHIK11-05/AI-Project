"""The impact assessor: what past news like this did to stock prices (Task 4.5, TRD 11.1, D63).

An estimate needs a Developing or Confirmed event; an Unconfirmed one gets none. It rests on
analogs, past news events of the same category and severity:

- the labelled set's events that were Developing or Confirmed, each on its first listed
  ticker (the one its labels rate), and
- the Developing and Confirmed events the system has stored in `news_events`.

An analog's move is the stock's return minus `BENCHMARK_TICKER`'s, in percent, from the
last close before the news date to the close `NEWS_IMPACT_HORIZON_DAYS` trading days
later; an analog on the benchmark itself (market-wide news) takes the benchmark's own
return. Prices come only through the guarded reader (`data.db.get_ohlcv` by default) with
the assessment's as-of date, and an analog counts only when its window closed by then.

Matching takes the same category and severity; with fewer than `NEWS_IMPACT_MIN_ANALOGS`
of those it widens to the same category. The `NEWS_IMPACT_MAX_ANALOGS` most recent are
kept (newest first, ties by id). The estimate is labels only, never a figure:

    direction   up or down when at least NEWS_IMPACT_AGREEMENT of the analogs moved that
                way, otherwise mixed; unknown with no analogs
    band        the median absolute move placed between the NEWS_IMPACT_BANDS_PCT edges
    confidence  low with fewer than NEWS_IMPACT_MIN_ANALOGS analogs or no direction; high
                for a Confirmed event with at least NEWS_IMPACT_HIGH_ANALOGS analogs of the
                same severity; medium otherwise

The analogs it rests on are listed with their moves.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

import config
from core.calendar import IST
from data.db import get_ohlcv

log = logging.getLogger(__name__)

ESTIMATED_STATES = ("confirmed", "developing")
UNKNOWN = "unknown"
LABELLED, STORED = "labelled", "stored"
SAME_SEVERITY, SAME_CATEGORY, NO_MATCH = "category and severity", "category", "none"

Reader = Callable[..., pd.DataFrame]


@dataclass(frozen=True)
class PastEvent:
    id: str
    ticker: str
    date: date
    category: str
    severity: str
    origin: str                   # labelled | stored


@dataclass(frozen=True)
class AnalogMove:
    id: str
    ticker: str
    date: date
    category: str
    severity: str
    origin: str
    resolved_on: date             # the window's last close
    excess_return_pct: float      # against BENCHMARK_TICKER, over NEWS_IMPACT_HORIZON_DAYS

    def to_record(self) -> dict:
        r = asdict(self)
        r["date"], r["resolved_on"] = self.date.isoformat(), self.resolved_on.isoformat()
        r["excess_return_pct"] = round(self.excess_return_pct, 2)
        return r


@dataclass(frozen=True)
class Impact:
    direction: str                # up | down | mixed | unknown
    band: str                     # one of band_labels()
    confidence: str               # low | medium | high
    category: str
    severity: str
    match: str                    # category and severity | category | none
    horizon_days: int
    analogs: tuple[AnalogMove, ...]

    def to_record(self) -> dict:
        """JSON-ready, for the `impact` column of news_events."""
        r = {k: v for k, v in asdict(self).items() if k != "analogs"}
        r["analogs"] = [a.to_record() for a in self.analogs]
        return r


def band_labels() -> tuple[str, ...]:
    edges = config.NEWS_IMPACT_BANDS_PCT
    labels = [f"under {_pct(edges[0])}"]
    labels += [f"{_num(lo)}-{_pct(hi)}" for lo, hi in zip(edges, edges[1:])]
    labels.append(f"over {_pct(edges[-1])}")
    return tuple(labels) + (UNKNOWN,)


def band_of(abs_move_pct: float) -> str:
    labels, edges = band_labels(), config.NEWS_IMPACT_BANDS_PCT
    return labels[int(np.searchsorted(edges, abs_move_pct, side="right"))]


def past_events(*, store=None, labelled: Sequence[Mapping] | None = None) -> tuple[PastEvent, ...]:
    """The analog library: labelled-set events (default: the frozen set), then stored rows,
    each oldest first. Unconfirmed events are left out."""
    if labelled is None:
        from agents.news_eval import load_labelled_set
        labelled = load_labelled_set()
    found = [PastEvent(id=e["id"], ticker=e["tickers"][0], date=date.fromisoformat(e["date"]),
                       category=e["category"], severity=e["severity"], origin=LABELLED)
             for e in labelled if e["state"] in ESTIMATED_STATES]
    found.sort(key=lambda p: (p.date, p.id))
    stored = []
    if store is not None:
        rows = store.query("SELECT id, timestamp, ticker, category, state, impact FROM news_events")
        for row in rows:
            impact = row["impact"]
            if isinstance(impact, str):
                impact = json.loads(impact)
            severity = impact.get("severity") if isinstance(impact, dict) else None
            if row["state"] not in ESTIMATED_STATES or severity not in config.NEWS_SEVERITIES:
                continue
            day = datetime.fromisoformat(row["timestamp"]).astimezone(IST).date()
            stored.append(PastEvent(id=row["id"], ticker=row["ticker"], date=day,
                                    category=row["category"], severity=severity, origin=STORED))
    stored.sort(key=lambda p: (p.date, p.id))
    return tuple(found + stored)


def analog_moves(events: Iterable[PastEvent], *, asof: date,
                 reader: Reader | None = None) -> tuple[AnalogMove, ...]:
    """Each past event's move whose window closed by `asof`. A ticker without usable prices
    is skipped; a read past `asof` raises, as the guarded reader does."""
    read = reader or get_ohlcv
    asof = pd.Timestamp(asof).date()
    events = [e for e in events if e.date < asof]
    if not events:
        return ()
    bench = read(config.BENCHMARK_TICKER, None, asof, asof)["close"]
    cache: dict[str, pd.Series | None] = {}
    moves = []
    for e in events:
        if e.date >= asof:
            continue
        if e.ticker not in cache:
            try:
                cache[e.ticker] = read(e.ticker, None, asof, asof)["close"]
            except LookupError as exc:                 # not in the lake, or quarantined
                log.info("no prices for analog %s (%s): %s", e.id, e.ticker, exc)
                cache[e.ticker] = None
        move = _move(e, cache[e.ticker], bench)
        if move is not None:
            moves.append(move)
    return tuple(moves)


def assess(event: Mapping, *, asof: date, moves: Sequence[AnalogMove]) -> Impact | None:
    """The impact estimate for `event` (category, severity, state, optional id), or None for
    an Unconfirmed event."""
    if event["state"] not in ESTIMATED_STATES:
        return None
    category, severity = event["category"], event["severity"]
    asof = pd.Timestamp(asof).date()
    usable = [m for m in moves if m.resolved_on <= asof and m.id != event.get("id")
              and m.category == category]
    chosen = [m for m in usable if m.severity == severity]
    match = SAME_SEVERITY
    if len(chosen) < config.NEWS_IMPACT_MIN_ANALOGS:
        chosen, match = usable, SAME_CATEGORY
    if not chosen:
        match = NO_MATCH
    chosen = sorted(sorted(chosen, key=lambda m: m.id), key=lambda m: m.date,
                    reverse=True)[:config.NEWS_IMPACT_MAX_ANALOGS]     # newest first, ties by id
    if not chosen:
        return Impact(UNKNOWN, UNKNOWN, "low", category, severity, match,
                      config.NEWS_IMPACT_HORIZON_DAYS, ())

    returns = np.array([m.excess_return_pct for m in chosen])
    n = len(returns)
    if (returns > 0).sum() >= config.NEWS_IMPACT_AGREEMENT * n:
        direction = "up"
    elif (returns < 0).sum() >= config.NEWS_IMPACT_AGREEMENT * n:
        direction = "down"
    else:
        direction = "mixed"
    if n < config.NEWS_IMPACT_MIN_ANALOGS or direction == "mixed":
        confidence = "low"
    elif (event["state"] == "confirmed" and match == SAME_SEVERITY
          and n >= config.NEWS_IMPACT_HIGH_ANALOGS):
        confidence = "high"
    else:
        confidence = "medium"
    return Impact(direction, band_of(float(np.median(np.abs(returns)))), confidence, category,
                  severity, match, config.NEWS_IMPACT_HORIZON_DAYS, tuple(chosen))


def _move(e: PastEvent, closes: pd.Series | None, bench: pd.Series) -> AnalogMove | None:
    if closes is None:
        return None
    news_day = pd.Timestamp(e.date)
    base = int(closes.index.searchsorted(news_day, side="left")) - 1
    end = base + config.NEWS_IMPACT_HORIZON_DAYS
    if base < 0 or end >= len(closes):
        return None
    t0, t1 = closes.index[base], closes.index[end]
    if t0 not in bench.index or t1 not in bench.index:
        return None
    stock = closes.iloc[end] / closes.iloc[base] - 1
    market = 0.0 if e.ticker == config.BENCHMARK_TICKER else bench.loc[t1] / bench.loc[t0] - 1
    return AnalogMove(id=e.id, ticker=e.ticker, date=e.date, category=e.category,
                      severity=e.severity, origin=e.origin, resolved_on=t1.date(),
                      excess_return_pct=float((stock - market) * 100))


def _num(x: float) -> str:
    return f"{x:g}"


def _pct(x: float) -> str:
    return f"{x:g}%"
