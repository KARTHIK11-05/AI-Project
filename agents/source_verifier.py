"""The source verifier: a story's state from its sources (Task 4.3, TRD 11.1, D57, D59).

Sources are in the labelled set's shape, which is also `news_agent.Cluster.sources()`:
`name`, `tier` (position in `config.NEWS_SOURCE_TIERS`), and optional `note`, `repeats`,
`names_company` and `denies`. Only sources that report the event themselves count, one
per outlet at its best tier: a source that `repeats` another outlet adds nothing, and an
official source with `names_company: false` does not count for the company.

    confirmed    a tier 0 source, or NEWS_CONFIRM_MIN_SOURCES tier 1 sources
    developing   a tier 1 source, or NEWS_DEVELOPING_MIN_SOURCES sources of tier 2 or better
    unconfirmed  anything less

An official source (tier 0, naming the company) marked `denies` does not count towards
the state; instead it lowers the state NEWS_DENIAL_LEVELS levels, however many official
sources deny. `apply_denial` adds such a source to a stored event and logs the reversal,
so the stored sources always give the stored state again.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Sequence

import config

log = logging.getLogger(__name__)

CONFIRMED, DEVELOPING, UNCONFIRMED = "confirmed", "developing", "unconfirmed"   # falling order
STATES = (CONFIRMED, DEVELOPING, UNCONFIRMED)
OFFICIAL, PRESS, OTHER_PRESS = 0, 1, 2     # tier positions in config.NEWS_SOURCE_TIERS

# explicit denials only: an exchange asking for a clarification is not one
_DENIAL_PATTERNS = (r"\bden(y|ies|ied|ying|ial)\b", r"\bbaseless\b", r"\bfactually incorrect\b",
                    r"\buntrue\b", r"\bnot true\b", r"\bspeculative\b", r"\bno such\b",
                    r"\bfalse (report|news|claim)", r"\bunfounded\b")


@dataclass(frozen=True)
class Verdict:
    state: str
    counted: tuple[str, ...]          # outlets that counted, in order
    denied_by: tuple[str, ...]        # official sources that deny the story


@dataclass(frozen=True)
class Reversal:
    event_id: str
    ticker: str
    from_state: str
    to_state: str
    source: str
    at: str                           # ISO time with its offset


def verify(sources: Sequence[Mapping]) -> Verdict:
    best: dict[str, int] = {}
    denied: list[str] = []
    for s in sources:
        name, tier = _checked(s)
        if s.get("repeats") or not s.get("names_company", True):
            continue
        if s.get("denies"):
            if tier == OFFICIAL and name not in denied:
                denied.append(name)
            continue
        best[name] = min(tier, best.get(name, tier))
    tiers = list(best.values())
    if (OFFICIAL in tiers
            or sum(t <= PRESS for t in tiers) >= config.NEWS_CONFIRM_MIN_SOURCES):
        state = CONFIRMED
    elif PRESS in tiers or sum(t <= OTHER_PRESS for t in tiers) >= config.NEWS_DEVELOPING_MIN_SOURCES:
        state = DEVELOPING
    else:
        state = UNCONFIRMED
    if denied:
        state = downgrade(state, config.NEWS_DENIAL_LEVELS)
    return Verdict(state, tuple(best), tuple(denied))


def downgrade(state: str, levels: int = 1) -> str:
    return STATES[min(STATES.index(state) + levels, len(STATES) - 1)]


def is_denial(text: str) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in _DENIAL_PATTERNS)


def apply_denial(event: Mapping, denial: Mapping, *, now: datetime) -> tuple[dict, Reversal | None]:
    """`event` (id, ticker, state, sources) with the official `denial` added to its
    sources and its state re-derived. Returns the new event and the reversal, or None
    when the state does not change (already denied, or already unconfirmed)."""
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    name, tier = _checked(denial)
    if tier != OFFICIAL or not denial.get("names_company", True):
        raise ValueError(f"only an official source naming the company can deny, not {name!r}")
    sources = [dict(s) for s in event["sources"]]
    if not any(s.get("denies") and s["name"] == name for s in sources):
        sources.append({**denial, "denies": True})
    new_state = verify(sources).state
    updated = {**event, "sources": sources, "state": new_state}
    if new_state == event["state"]:
        return updated, None
    reversal = Reversal(event_id=event["id"], ticker=event["ticker"], from_state=event["state"],
                        to_state=new_state, source=name, at=now.isoformat())
    log.warning("news event %s (%s) reversed by %s: %s -> %s", reversal.event_id,
                reversal.ticker, name, reversal.from_state, reversal.to_state)
    return updated, reversal


def predict(event: Mapping) -> dict:
    """The verifier as a news_eval predictor: python -m agents.news_eval --verifier
    agents.source_verifier:predict"""
    return {"state": verify(event["sources"]).state}


def _checked(source: Mapping) -> tuple[str, int]:
    name, tier = source.get("name"), source.get("tier")
    if not isinstance(name, str) or not name:
        raise ValueError(f"source without a name: {dict(source)!r}")
    if isinstance(tier, bool) or not isinstance(tier, int) or not 0 <= tier < len(config.NEWS_SOURCE_TIERS):
        raise ValueError(f"source {name!r} has tier {tier!r}; expected 0-{len(config.NEWS_SOURCE_TIERS) - 1}")
    return name, tier
