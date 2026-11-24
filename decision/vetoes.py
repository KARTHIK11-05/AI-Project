"""Stage 5 vetoes, live scans only (TRD 7.2, 11.2, 11.4, Task 3.5, D16, D52).

A funnel survivor is rejected when its debt-to-equity is above `VETO_DE` (Yahoo's percent
figure; banks, NBFCs and insurers exempt), its P/E is above `VETO_PE`, or a Confirmed news
event rated high or critical on it is less than `EVENT_VETO_HOURS` old. Missing
fundamentals never veto; they are flagged. Quality figures (growth, ROE, debt, free cash
flow) are returned for display and never scored.

The event veto reads `news_events`, written by the Phase 4 news pipeline: `state` is
"confirmed", the rating is `impact["severity"]`, and `timestamp` is an ISO time with its
offset. A card's active alerts are the ticker's rows the pipeline sent as alerts
(`alerted_at` set) and nobody has acknowledged yet (D66); stored rows never sent are not
alerts.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import config

QUALITY_METRICS = ("revenue_growth", "earnings_growth", "return_on_equity", "debt_to_equity",
                   "free_cashflow")
VETO_REASONS = ("debt_to_equity", "pe", "event")
CONFIRMED = "confirmed"
VETO_SEVERITIES = ("high", "critical")


@dataclass(frozen=True)
class VetoResult:
    ticker: str
    vetoed: bool
    reasons: tuple[str, ...]                  # from VETO_REASONS, in that order
    flags: tuple[str, ...]                    # missing data, shown on the card
    quality: dict = field(default_factory=dict)
    events: tuple[str, ...] = ()              # news_events ids behind an event veto


def _value(snapshot: dict, metric: str) -> float | None:
    v = snapshot.get(metric)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def fundamentals_veto(snapshot: dict | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(reasons, flags) from one snapshot (see `data.fundamentals`)."""
    if snapshot is None:
        return (), ("fundamentals_missing",)
    reasons, flags = [], []
    de, pe = _value(snapshot, "debt_to_equity"), _value(snapshot, "trailing_pe")
    exempt = _value(snapshot, "financial_exempt")
    if exempt != 1.0:
        if de is None:
            flags.append("debt_to_equity_missing")
        elif de > config.VETO_DE:
            reasons.append("debt_to_equity")
    if pe is None:
        flags.append("pe_missing")
    elif pe > config.VETO_PE:
        reasons.append("pe")
    if exempt is None:
        flags.append("industry_missing")
    return tuple(reasons), tuple(flags)


def event_veto(ticker: str, *, store, now: datetime) -> list[str]:
    """Ids of Confirmed high or critical events on `ticker` in the `EVENT_VETO_HOURS`
    before `now`, oldest first."""
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    start = now - timedelta(hours=config.EVENT_VETO_HOURS)
    rows = store.query("SELECT id, timestamp, state, impact FROM news_events WHERE ticker = ?",
                       (ticker,))
    hits = []
    for row in rows:
        if str(row["state"]).lower() != CONFIRMED:
            continue
        stamp = datetime.fromisoformat(row["timestamp"])
        if stamp.tzinfo is None or not start <= stamp <= now:
            continue
        impact = row["impact"]
        if isinstance(impact, str):
            impact = json.loads(impact)
        if isinstance(impact, dict) and impact.get("severity") in VETO_SEVERITIES:
            hits.append((stamp, row["id"]))
    return [i for _, i in sorted(hits)]


def active_alerts(ticker: str, *, store) -> list[str]:
    """Ids of the alerts sent on `ticker` and not yet acknowledged, oldest first."""
    rows = store.query("SELECT id FROM news_events WHERE ticker = ? AND alerted_at IS NOT NULL "
                       "AND acknowledged = 0 ORDER BY timestamp, id", (ticker,))
    return [r["id"] for r in rows]


def stage5(ticker: str, *, snapshot: dict | None, store, now: datetime) -> VetoResult:
    reasons, flags = fundamentals_veto(snapshot)
    events = event_veto(ticker, store=store, now=now)
    if events:
        reasons = reasons + ("event",)
    quality = {m: (None if snapshot is None else _value(snapshot, m)) for m in QUALITY_METRICS}
    return VetoResult(ticker=ticker, vetoed=bool(reasons), reasons=reasons, flags=flags,
                      quality=quality, events=tuple(events))
