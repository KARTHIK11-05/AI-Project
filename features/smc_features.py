"""SMC/ICT features (TRD 7.1): fair value gaps, order blocks, liquidity sweeps, structure
breaks (BOS/CHoCH) and premium/discount position.

These only confirm or downgrade an event that price action has already produced (PRD
section 3); no function here produces events. Like the price-action features, each item is
dated at the bar where it becomes known, and the list functions take an `asof` date that
filters the full-series result, including later fills and breaks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from core.trade_rule import wilder_atr

FVG_COLUMNS = ["kind", "first_bar", "confirmed_at", "bottom", "top", "filled_at"]
OB_COLUMNS = ["kind", "ob_bar", "confirmed_at", "bottom", "top", "broken_at"]


def _first_after(mask: np.ndarray, i: int) -> int | None:
    hits = np.flatnonzero(mask[i + 1:])
    return i + 1 + int(hits[0]) if len(hits) else None


def _frame(rows, columns, date_cols) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=columns)
    for col in date_cols:
        out[col] = pd.to_datetime(out[col])
    out[["bottom", "top"]] = out[["bottom", "top"]].astype(float)
    return out.sort_values(["confirmed_at", "kind"], kind="stable").reset_index(drop=True)


def _asof(frame: pd.DataFrame, asof, later: str) -> pd.DataFrame:
    """Rows confirmed by `asof`, with the `later` date (fill or break) blanked if after it."""
    if asof is None:
        return frame
    asof = pd.Timestamp(asof)
    out = frame[frame["confirmed_at"] <= asof].reset_index(drop=True)
    out.loc[out[later] > asof, later] = pd.NaT
    return out


def fair_value_gaps(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame:
    """Three-bar fair value gaps: kind, first_bar, confirmed_at, bottom, top, filled_at.

    Bullish: bar i's low is above bar i-2's high; the gap runs from that high (bottom) to
    that low (top). Bearish mirrors it. The gap must be at least FVG_MIN_GAP_PCT of bar i-1's
    close. It is known at the close of bar i. It is filled at the first later bar that trades
    through it: a low at or below the bottom (bullish), a high at or above the top (bearish).
    """
    idx = ohlcv.index
    h, l, c = (ohlcv[col].to_numpy(dtype=float) for col in ("high", "low", "close"))
    rows = []
    for i in range(2, len(ohlcv)):
        for kind, bottom, top in (("bullish", h[i - 2], l[i]), ("bearish", h[i], l[i - 2])):
            if top > bottom and (top - bottom) / c[i - 1] * 100 >= config.FVG_MIN_GAP_PCT:
                j = _first_after(l <= bottom if kind == "bullish" else h >= top, i)
                rows.append((kind, idx[i - 2], idx[i], bottom, top,
                             idx[j] if j is not None else pd.NaT))
    return _asof(_frame(rows, FVG_COLUMNS, ["first_bar", "confirmed_at", "filled_at"]),
                 asof, "filled_at")


def order_blocks(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame:
    """Order blocks: kind, ob_bar, confirmed_at, bottom, top, broken_at.

    An impulse is a candle whose body is at least OB_IMPULSE_ATR x the ATR(14) of the bar
    before it. A bullish order block is the last bearish candle in the OB_LOOKBACK_BARS bars
    before a bullish impulse; its range (low to high) is the block, known at the impulse's
    close. Bearish mirrors it. A block found by several impulses is kept once, at the first.
    It is broken at the first later close beyond it: below the bottom (bullish), above the
    top (bearish).
    """
    idx = ohlcv.index
    o, h, l, c = (ohlcv[col].to_numpy(dtype=float) for col in ("open", "high", "low", "close"))
    atr = wilder_atr(ohlcv).to_numpy()
    rows, seen = [], set()
    for j in range(1, len(ohlcv)):
        if np.isnan(atr[j - 1]):
            continue
        body = c[j] - o[j]
        if abs(body) < config.OB_IMPULSE_ATR * atr[j - 1]:
            continue
        kind = "bullish" if body > 0 else "bearish"
        for m in range(j - 1, max(j - 1 - config.OB_LOOKBACK_BARS, -1), -1):
            if (c[m] < o[m]) if kind == "bullish" else (c[m] > o[m]):
                if (kind, m) not in seen:
                    seen.add((kind, m))
                    broken = _first_after(c < l[m] if kind == "bullish" else c > h[m], j)
                    rows.append((kind, idx[m], idx[j], l[m], h[m],
                                 idx[broken] if broken is not None else pd.NaT))
                break
    return _asof(_frame(rows, OB_COLUMNS, ["ob_bar", "confirmed_at", "broken_at"]),
                 asof, "broken_at")
