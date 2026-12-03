"""Live fundamentals snapshots (TRD 11.4, Task 3.5, D9, D52).

Fundamentals are live-only: Yahoo gives only today's values, so they never enter features,
labels, training or backtests (rule 9). A snapshot per ticker is stored in
`fundamentals_snapshots` with `as_of` set to the fetch date; from the first fetch onward these rows build
a genuine point-in-time history.

The table holds numbers only, so the industry is stored as `financial_exempt`: 1.0 when
Yahoo's industry is one of `FINANCIAL_EXEMPT_INDUSTRIES` (banks, NBFCs, insurers; D16),
0.0 for any other industry and empty when Yahoo gives none.

The fetch function is injectable; the default calls Yahoo and needs the network.
"""
from __future__ import annotations

import math
from datetime import date
from typing import Callable, Mapping

import config

# stored metric -> Yahoo `info` key
METRICS = {"debt_to_equity": "debtToEquity", "trailing_pe": "trailingPE",
           "return_on_equity": "returnOnEquity", "revenue_growth": "revenueGrowth",
           "earnings_growth": "earningsGrowth", "free_cashflow": "freeCashflow"}
EXEMPT_METRIC = "financial_exempt"


def yahoo_info(ticker: str) -> dict:
    """Yahoo's `info` mapping for one ticker (network)."""
    import yfinance as yf
    return dict(yf.Ticker(ticker).info or {})


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def snapshot_from_info(info: Mapping) -> dict[str, float | None]:
    """The stored metrics from one Yahoo `info` mapping; missing or non-numeric values are
    None."""
    snap = {metric: _number(info.get(key)) for metric, key in METRICS.items()}
    industry = info.get("industry")
    if isinstance(industry, str) and industry.strip():
        snap[EXEMPT_METRIC] = 1.0 if industry in config.FINANCIAL_EXEMPT_INDUSTRIES else 0.0
    else:
        snap[EXEMPT_METRIC] = None
    return snap


def _default_store():
    from core.state import StateStore
    return StateStore()


def _rows_to_snapshot(rows: list[dict], as_of: str) -> dict:
    snap = {metric: None for metric in (*METRICS, EXEMPT_METRIC)}
    snap.update({r["metric"]: r["value"] for r in rows if r["as_of"] == as_of})
    return {"as_of": as_of, **snap}


def latest_fundamentals(ticker: str, *, store=None, asof: date | None = None) -> dict | None:
    """The newest stored snapshot of `ticker`, on or before `asof` when given: `as_of` plus
    every metric. None when there is none."""
    store = store or _default_store()
    sql = "SELECT as_of, metric, value FROM fundamentals_snapshots WHERE ticker = ?"
    params: tuple = (ticker,)
    if asof is not None:
        sql += " AND as_of <= ?"
        params += (date.fromisoformat(str(asof)[:10]).isoformat(),)
    rows = store.query(sql, params)
    if not rows:
        return None
    return _rows_to_snapshot(rows, max(r["as_of"] for r in rows))


def get_fundamentals(ticker: str, as_of: date, *, store=None,
                     fetch: Callable[[str], Mapping] | None = None) -> dict | None:
    """The snapshot of `ticker` for the fetch date `as_of`: served from the store when that
    day's snapshot exists, otherwise fetched and stored. None when the fetch fails or
    returns nothing usable; nothing is stored then."""
    store = store or _default_store()
    day = date.fromisoformat(str(as_of)[:10]).isoformat()
    rows = store.query("SELECT as_of, metric, value FROM fundamentals_snapshots "
                       "WHERE ticker = ? AND as_of = ?", (ticker, day))
    if rows:
        return _rows_to_snapshot(rows, day)
    try:
        info = (fetch or yahoo_info)(ticker)
    except Exception:                       # a failed fetch must not stop the scan
        return None
    snap = snapshot_from_info(info or {})
    if all(v is None for v in snap.values()):
        return None
    store.write_fundamentals([(ticker, day, metric, value) for metric, value in sorted(snap.items())])
    return {"as_of": day, **snap}
