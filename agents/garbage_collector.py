"""Monthly garbage collection (Task 5.5, TRD 12.4, D77).

Drops what has stopped being useful and keeps every record the system learns or reports
from:

- **expired news**: Unconfirmed stories that never alerted, first seen more than
  `GC_NEWS_EXPIRE_DAYS` ago (Developing and Confirmed ones stay: they are the impact
  assessor's analogs, D63);
- **duplicate news**: a second row of the same story (same ticker and headline, first seen
  within `NEWS_DUPLICATE_HOURS` of the kept row), which happens when a story's links change
  between cycles; the alerted copy is kept, else the earliest;
- **old scan caches**: scans created more than `GC_SCAN_CACHE_DAYS` ago, with their
  candidates.

Closed trades, the learning log, alerts and retrain rows are never deleted;
`StateStore.prune_news_events` refuses an alert.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import config
from agents.alert_volume import headline


@dataclass(frozen=True)
class GcResult:
    news_dropped: tuple[str, ...]
    scans_dropped: tuple[str, ...]


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text)


def expired_news(rows, now: datetime) -> list[str]:
    cutoff = now - timedelta(days=config.GC_NEWS_EXPIRE_DAYS)
    return [r["id"] for r in rows if r["state"] == "unconfirmed" and not r["alerted_at"]
            and _when(r["timestamp"]) < cutoff]


def duplicate_news(rows) -> list[str]:
    window = timedelta(hours=config.NEWS_DUPLICATE_HOURS)
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["ticker"], headline(r).strip().lower()), []).append(r)
    dropped = []
    for group in groups.values():
        group.sort(key=lambda r: (not r["alerted_at"], _when(r["timestamp"]), r["id"]))
        kept = [group[0]]
        for r in group[1:]:
            same = any(abs(_when(r["timestamp"]) - _when(k["timestamp"])) <= window for k in kept)
            if same and not r["alerted_at"]:
                dropped.append(r["id"])
            else:
                kept.append(r)
    return dropped


def collect(*, store, now: datetime) -> GcResult:
    rows = store.query("SELECT id, timestamp, ticker, state, summary, alerted_at FROM news_events "
                       "ORDER BY timestamp, id")
    drop = sorted(set(expired_news(rows, now)) | set(duplicate_news(rows)))
    store.prune_news_events(drop)
    cutoff = (now - timedelta(days=config.GC_SCAN_CACHE_DAYS)).isoformat()
    old = [r["scan_id"] for r in store.query("SELECT scan_id, created_at FROM scans ORDER BY scan_id")
           if _when(r["created_at"]) < _when(cutoff)]
    store.prune_scans(old)
    return GcResult(tuple(drop), tuple(old))
