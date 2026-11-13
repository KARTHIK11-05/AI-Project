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
from data.db import get_ohlcv
from features.price_action import find_swings

FVG_COLUMNS = ["kind", "first_bar", "confirmed_at", "bottom", "top", "filled_at"]
OB_COLUMNS = ["kind", "ob_bar", "confirmed_at", "bottom", "top", "broken_at"]
SWEEP_COLUMNS = ["kind", "swing_bar", "confirmed_at", "level"]
BREAK_COLUMNS = ["kind", "direction", "swing_bar", "confirmed_at", "level"]
STATUSES = ("confirm", "neutral", "conflict")


def _first_after(mask: np.ndarray, i: int) -> int | None:
    hits = np.flatnonzero(mask[i + 1:])
    return i + 1 + int(hits[0]) if len(hits) else None


def _frame(rows, columns, date_cols) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=columns)
    for col in date_cols:
        out[col] = pd.to_datetime(out[col])
    prices = [col for col in ("bottom", "top", "level") if col in out]
    out[prices] = out[prices].astype(float)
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


# --- Liquidity sweeps, structure breaks, premium/discount ----------------------------------

def _latest_swing(ohlcv: pd.DataFrame, swings: pd.DataFrame, kind: str,
                  before: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per bar, the price and swing bar of the latest confirmed swing of `kind`: confirmed at
    or before that bar, or strictly before it when `before` is set (for events on that bar)."""
    own = swings[swings["kind"] == kind].set_index("confirmed_at")
    price = own["price"].reindex(ohlcv.index).ffill()
    bar = pd.Series(own["swing_bar"].to_numpy(), index=own.index).reindex(ohlcv.index).ffill()
    if before:
        price, bar = price.shift(1), bar.shift(1)
    return price.to_numpy(dtype=float), bar.to_numpy()


def liquidity_sweeps(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame:
    """Liquidity sweeps: kind, swing_bar, confirmed_at, level.

    Bullish: a bar's low goes below the latest swing low confirmed before that bar, and the
    bar closes back above it. Bearish mirrors it on swing highs. A swing can be swept only
    while intact: the first sweep, or the first close beyond it (a break), uses it up. The
    sweep is known at that bar's close.
    """
    swings = find_swings(ohlcv)
    idx = ohlcv.index
    h, l, c = (ohlcv[col].to_numpy(dtype=float) for col in ("high", "low", "close"))
    rows = []
    for kind, swing_kind in (("bullish", "low"), ("bearish", "high")):
        level, bar = _latest_swing(ohlcv, swings, swing_kind, before=True)
        used = set()
        for j in range(len(ohlcv)):
            if np.isnan(level[j]) or bar[j] in used:
                continue
            if kind == "bullish":
                wick, closed_beyond = l[j] < level[j], c[j] < level[j]
            else:
                wick, closed_beyond = h[j] > level[j], c[j] > level[j]
            if closed_beyond:
                used.add(bar[j])
            elif wick and c[j] != level[j]:
                used.add(bar[j])
                rows.append((kind, bar[j], idx[j], level[j]))
    out = _frame(rows, SWEEP_COLUMNS, ["swing_bar", "confirmed_at"])
    return out if asof is None else out[out["confirmed_at"] <= pd.Timestamp(asof)].reset_index(drop=True)


def structure_breaks(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame:
    """Breaks of structure: kind ("bos" or "choch"), direction, swing_bar, confirmed_at, level.

    An up break is a close above the latest swing high confirmed before that bar; a down
    break is a close below the latest confirmed swing low. Each swing is broken once. A break
    in the same direction as the previous break (or the first break) is a BOS; the first
    break against it is a CHoCH (change of character).
    """
    swings = find_swings(ohlcv)
    idx = ohlcv.index
    c = ohlcv["close"].to_numpy(dtype=float)
    high_level, high_bar = _latest_swing(ohlcv, swings, "high", before=True)
    low_level, low_bar = _latest_swing(ohlcv, swings, "low", before=True)
    rows, broken, last = [], set(), None
    for j in range(len(ohlcv)):
        for direction, level, bar, beyond in (("up", high_level, high_bar, c[j] > high_level[j]),
                                              ("down", low_level, low_bar, c[j] < low_level[j])):
            if beyond and (direction, bar[j]) not in broken:
                broken.add((direction, bar[j]))
                kind = "choch" if last is not None and last != direction else "bos"
                rows.append((kind, direction, bar[j], idx[j], level[j]))
                last = direction
                break
    out = _frame(rows, BREAK_COLUMNS, ["swing_bar", "confirmed_at"])
    return out if asof is None else out[out["confirmed_at"] <= pd.Timestamp(asof)].reset_index(drop=True)


def premium_discount(ohlcv: pd.DataFrame) -> pd.Series:
    """Per date, where the close sits in the range from the latest confirmed swing low (0) to
    the latest confirmed swing high (1). Below SMC_EQUILIBRIUM is discount, above is premium.
    NaN until both swings exist, or when the swing high is not above the swing low."""
    swings = find_swings(ohlcv)
    high, _ = _latest_swing(ohlcv, swings, "high", before=False)
    low, _ = _latest_swing(ohlcv, swings, "low", before=False)
    close = ohlcv["close"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        pos = np.where(high > low, (close - low) / (high - low), np.nan)
    return pd.Series(pos, index=ohlcv.index, name="pd_position")


# --- Confirmation status of an existing event ----------------------------------------------

def _inside_active(frame: pd.DataFrame, open_col: str, price: float) -> set[str]:
    live = frame[frame[open_col].isna() & (frame["bottom"] <= price) & (price <= frame["top"])]
    return set(live["kind"])


def _score(ohlcv: pd.DataFrame) -> int:
    """Bullish minus bearish evidence at the last bar of `ohlcv`, one point for each of:
    the direction of the latest structure break; a sweep in the last SMC_RECENT_BARS bars;
    discount or premium; the close inside an unfilled gap or an unbroken order block."""
    score = 0
    breaks = structure_breaks(ohlcv)
    if len(breaks):
        score += 1 if breaks["direction"].iloc[-1] == "up" else -1
    sweeps = liquidity_sweeps(ohlcv)
    recent = sweeps[sweeps["confirmed_at"] >= ohlcv.index[max(len(ohlcv) - config.SMC_RECENT_BARS, 0)]]
    score += int("bullish" in set(recent["kind"])) - int("bearish" in set(recent["kind"]))
    pos = premium_discount(ohlcv).iloc[-1]
    if not np.isnan(pos) and pos != config.SMC_EQUILIBRIUM:
        score += 1 if pos < config.SMC_EQUILIBRIUM else -1
    close = float(ohlcv["close"].iloc[-1])
    inside = (_inside_active(fair_value_gaps(ohlcv), "filled_at", close)
              | _inside_active(order_blocks(ohlcv), "broken_at", close))
    score += int("bullish" in inside) - int("bearish" in inside)
    return score


def smc_status(ticker: str, date, *, ohlcv: pd.DataFrame | None = None, reader=None) -> str:
    """"confirm", "neutral" or "conflict" for an event that already exists on `date`.

    It rates an event; it never creates one (PRD section 3). Prices are read through
    `get_ohlcv` with asof = `date` unless `ohlcv` is given, which is cut at `date`. The score
    (see `_score`) confirms at SMC_CONFIRM_SCORE or above and conflicts at SMC_CONFLICT_SCORE
    or below.
    """
    day = pd.Timestamp(date)
    if ohlcv is None:
        ohlcv = (reader or get_ohlcv)(ticker, None, day.date(), day.date())
    ohlcv = ohlcv.loc[:day]
    if ohlcv.empty:
        return "neutral"
    score = _score(ohlcv)
    if score >= config.SMC_CONFIRM_SCORE:
        return "confirm"
    if score <= config.SMC_CONFLICT_SCORE:
        return "conflict"
    return "neutral"
