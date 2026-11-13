"""Price-action features (TRD 7.1): swings, support and resistance zones, candle patterns
and trend state.

Every feature is dated when it becomes known, never when it formed. A swing high at bar i
needs the `SWING_BARS` bars after it, so it is known only at the close of bar i + k; using
the swing bar as the date is the most common hidden lookahead in price-action code.

Two shapes of public function (see `features.FEATURE_FUNCTIONS`):
- list functions (`find_swings`, `find_zones`) return what is known at the end of the
  data; their `asof` argument filters the full-series result to what was known at that date.
- frame functions (`candle_patterns`, `trend_state`, `zone_features`) return one row per
  date, and each row uses only the data up to that date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import config

SWING_COLUMNS = ["kind", "swing_bar", "confirmed_at", "price"]


def _upto(frame: pd.DataFrame, column: str, asof) -> pd.DataFrame:
    if asof is None:
        return frame
    return frame[frame[column] <= pd.Timestamp(asof)].reset_index(drop=True)


def find_swings(ohlcv: pd.DataFrame, asof=None, bars: int | None = None) -> pd.DataFrame:
    """Swing highs and lows, one row each: kind ("high" or "low"), swing_bar, confirmed_at
    and price.

    A swing high at bar i has a high above each of the k bars before it and at least as high
    as each of the k bars after it, so a flat double top gives one swing, at its first bar.
    Swing lows mirror this. `confirmed_at` is bar i + k: the first close at which the swing
    is known. Rows are sorted by confirmed_at, highs before lows on the same date.
    """
    k = config.SWING_BARS if bars is None else bars
    n = len(ohlcv)
    rows = []
    if n >= 2 * k + 1:
        for kind, col, sign in (("high", "high", 1.0), ("low", "low", -1.0)):
            v = sign * ohlcv[col].to_numpy(dtype=float)    # lows are found as highs of -low
            windows = sliding_window_view(v, k)             # windows[j] = v[j : j + k]
            centre = v[k: n - k]
            left = windows[: n - 2 * k].max(axis=1)         # v[i-k : i]
            right = windows[k + 1: n - k + 1].max(axis=1)   # v[i+1 : i+k+1]
            for i in np.flatnonzero((centre > left) & (centre >= right)) + k:
                rows.append((kind, ohlcv.index[i], ohlcv.index[i + k], sign * v[i]))
    swings = pd.DataFrame(rows, columns=SWING_COLUMNS)
    swings["swing_bar"] = pd.to_datetime(swings["swing_bar"])
    swings["confirmed_at"] = pd.to_datetime(swings["confirmed_at"])
    swings["price"] = swings["price"].astype(float)
    swings = swings.sort_values(["confirmed_at", "kind"], kind="stable").reset_index(drop=True)
    return _upto(swings, "confirmed_at", asof)


# --- Support and resistance zones -----------------------------------------------------

ZONE_COLUMNS = ["kind", "low", "high", "touches", "known_at", "last_touch_at"]
ZONE_FEATURE_COLUMNS = ["support_low", "support_high", "support_touches",
                        "resistance_low", "resistance_high", "resistance_touches"]


class _Zones:
    """Clusters swings one at a time, in confirmation order.

    A swing joins the zone whose centre (the mean of its members' prices) is nearest, if
    that centre is within ZONE_TOLERANCE_PCT of the swing's price; otherwise it starts a new
    zone. Zones never merge, so adding a swing never changes an earlier assignment.
    """

    def __init__(self) -> None:
        self.prices: list[list[float]] = []
        self.dates: list[list[pd.Timestamp]] = []

    def add(self, price: float, confirmed_at: pd.Timestamp) -> None:
        if self.prices:
            centres = np.array([np.mean(p) for p in self.prices])
            dist = np.abs(centres - price) / centres * 100
            best = int(np.argmin(dist))                     # ties go to the older zone
            if dist[best] <= config.ZONE_TOLERANCE_PCT:
                self.prices[best].append(price)
                self.dates[best].append(confirmed_at)
                return
        self.prices.append([price])
        self.dates.append([confirmed_at])

    def known(self) -> list[int]:
        return [z for z, p in enumerate(self.prices) if len(p) >= config.ZONE_MIN_TOUCHES]


def find_zones(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame:
    """Support and resistance zones known at `asof` (default: the last date), sorted by price.

    Built from confirmed swings only (`find_swings` with the same `asof`). A zone exists
    once ZONE_MIN_TOUCHES swings have joined it; `known_at` is the confirmation date of that
    swing. `low` and `high` are the lowest and highest member prices, `touches` the number
    of members. `kind` is "support" when the zone's midpoint is below the close at `asof`,
    otherwise "resistance", so a broken zone changes role as it does on a chart.
    """
    swings = find_swings(ohlcv, asof=asof)
    zones = _Zones()
    for price, when in zip(swings["price"], swings["confirmed_at"]):
        zones.add(price, when)
    close = ohlcv["close"].loc[: pd.Timestamp(asof)] if asof is not None else ohlcv["close"]
    last_close = float(close.iloc[-1]) if len(close) else np.nan
    m = config.ZONE_MIN_TOUCHES
    rows = []
    for z in zones.known():
        lo, hi = min(zones.prices[z]), max(zones.prices[z])
        kind = "support" if (lo + hi) / 2 < last_close else "resistance"
        rows.append((kind, lo, hi, len(zones.prices[z]), zones.dates[z][m - 1],
                     zones.dates[z][-1]))
    out = pd.DataFrame(rows, columns=ZONE_COLUMNS)
    for col in ("known_at", "last_touch_at"):
        out[col] = pd.to_datetime(out[col])
    out = out.astype({"low": float, "high": float, "touches": int})
    return out.sort_values(["low", "high"], kind="stable").reset_index(drop=True)


def zone_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """For each date, the nearest known support below the close and resistance above it.

    Uses the same zones as `find_zones(ohlcv, asof=date)`: support is the known zone with
    the highest midpoint below the close, resistance the one with the lowest midpoint at or
    above it. Columns are NaN when there is no such zone.
    """
    swings = find_swings(ohlcv)
    by_date = swings.groupby("confirmed_at", sort=True)["price"].apply(list).to_dict()
    closes = ohlcv["close"].to_numpy(dtype=float)
    out = np.full((len(ohlcv), len(ZONE_FEATURE_COLUMNS)), np.nan)
    zones = _Zones()
    lows = highs = mids = touches = np.empty(0)
    for i, day in enumerate(ohlcv.index):
        if day in by_date:
            for price in by_date[day]:
                zones.add(price, day)
            known = zones.known()
            lows = np.array([min(zones.prices[z]) for z in known])
            highs = np.array([max(zones.prices[z]) for z in known])
            touches = np.array([len(zones.prices[z]) for z in known], dtype=float)
            mids = (lows + highs) / 2
        if not len(mids):
            continue
        below = np.flatnonzero(mids < closes[i])
        if len(below):
            j = below[np.argmax(mids[below])]
            out[i, 0:3] = lows[j], highs[j], touches[j]
        above = np.flatnonzero(mids >= closes[i])
        if len(above):
            j = above[np.argmin(mids[above])]
            out[i, 3:6] = lows[j], highs[j], touches[j]
    return pd.DataFrame(out, index=ohlcv.index, columns=ZONE_FEATURE_COLUMNS)


# --- Candlestick patterns ---------------------------------------------------------------

def _anatomy(ohlcv: pd.DataFrame) -> dict[str, pd.Series]:
    o, h, l, c = (ohlcv[col].astype(float) for col in ("open", "high", "low", "close"))
    body = (c - o).abs()
    rng = h - l
    return {"o": o, "c": c, "body": body, "bull": c > o, "bear": c < o,
            "upper": h - np.maximum(o, c), "lower": np.minimum(o, c) - l,
            "long": (rng > 0) & (body >= config.CANDLE_LONG_BODY * rng)}


def _hammer(a):
    return (a["body"] > 0) & (a["lower"] >= config.CANDLE_WICK_MULTIPLE * a["body"]) & (a["upper"] <= a["body"])


def _shooting_star(a):
    return (a["body"] > 0) & (a["upper"] >= config.CANDLE_WICK_MULTIPLE * a["body"]) & (a["lower"] <= a["body"])


def _engulfing(a, bullish: bool):
    o, c, body = a["o"], a["c"], a["body"]
    o1, c1, body1 = o.shift(1), c.shift(1), body.shift(1)
    if bullish:
        covers = (o <= c1) & (c >= o1)
        turn = a["bear"].shift(1, fill_value=False) & a["bull"]
    else:
        covers = (o >= c1) & (c <= o1)
        turn = a["bull"].shift(1, fill_value=False) & a["bear"]
    return turn & a["long"] & covers & (body > body1)


def _star(a, bullish: bool):
    o2, c2, body2 = a["o"].shift(2), a["c"].shift(2), a["body"].shift(2)
    first = (a["bear"] if bullish else a["bull"]).shift(2, fill_value=False)
    first &= a["long"].shift(2, fill_value=False)
    small = a["body"].shift(1) <= config.CANDLE_STAR_BODY * body2
    third = (a["bull"] if bullish else a["bear"]) & a["long"]
    past_mid = a["c"] > (o2 + c2) / 2 if bullish else a["c"] < (o2 + c2) / 2
    return first & small & third & past_mid


_PATTERNS = {
    "hammer": _hammer,
    "shooting_star": _shooting_star,
    "bullish_engulfing": lambda a: _engulfing(a, True),
    "bearish_engulfing": lambda a: _engulfing(a, False),
    "morning_star": lambda a: _star(a, True),
    "evening_star": lambda a: _star(a, False),
}


def candle_patterns(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """One 0/1 column per pattern in config.CANDLE_PATTERNS, flagged on the pattern's last bar.

    Body = |close - open|, range = high - low; a "long" candle has body >= CANDLE_LONG_BODY
    x range.
    - hammer: lower wick >= CANDLE_WICK_MULTIPLE x body, upper wick <= body, body > 0.
      shooting_star mirrors it.
    - bullish_engulfing: a bearish candle, then a long bullish one whose body covers it
      (open <= previous close, close >= previous open) and is larger. bearish mirrors it.
    - morning_star: a long bearish candle, a star whose body is at most CANDLE_STAR_BODY of
      the first body, then a long bullish candle closing above the first body's midpoint.
      evening_star mirrors it.
    """
    unknown = set(config.CANDLE_PATTERNS) - set(_PATTERNS)
    if unknown:
        raise ValueError(f"no detector for pattern(s): {sorted(unknown)}")
    a = _anatomy(ohlcv)
    return pd.DataFrame({name: _PATTERNS[name](a).fillna(False).astype("int8")
                         for name in config.CANDLE_PATTERNS}, index=ohlcv.index)


# --- Trend state ------------------------------------------------------------------------

TREND_STATES = ("up", "down", "sideways")


def trend_state(ohlcv: pd.DataFrame) -> pd.Series:
    """"up", "down" or "sideways" per date, from the last two confirmed swing highs and lows.

    Up needs a higher high and a higher low; down needs a lower high and a lower low;
    anything else, including fewer than two confirmed swings of either kind, is sideways.
    """
    swings = find_swings(ohlcv)

    def step(kind: str) -> pd.Series:
        prices = swings[swings["kind"] == kind].set_index("confirmed_at")["price"]
        return np.sign(prices.diff()).reindex(ohlcv.index).ffill()

    highs, lows = step("high"), step("low")
    trend = pd.Series("sideways", index=ohlcv.index, name="trend", dtype=object)
    trend[(highs > 0) & (lows > 0)] = "up"
    trend[(highs < 0) & (lows < 0)] = "down"
    return trend


# --- The event trigger (TRD 7.3, D26) ---------------------------------------------------

def support_bounce(ohlcv: pd.DataFrame) -> pd.Series:
    """True on the bar that confirms a bounce off support: the price-action trigger.

    On day t, with the nearest known support zone below the close (`zone_features`):
    - touch: a low in the last TRIGGER_TOUCH_BARS bars, t included, came within
      ZONE_TOLERANCE_PCT above the zone's top (or went below it);
    - held: no close in those bars fell below the zone's bottom;
    - confirmed: t closed above its open, above the day before's close and above the zone.
    The uptrend comes from funnel stage 2, so it is not repeated here.
    """
    zones = zone_features(ohlcv)
    bars = config.TRIGGER_TOUCH_BARS
    close = ohlcv["close"]
    touched = (ohlcv["low"].rolling(bars, min_periods=bars).min()
               <= zones["support_high"] * (1 + config.ZONE_TOLERANCE_PCT / 100))
    held = close.rolling(bars, min_periods=bars).min() >= zones["support_low"]
    confirmed = ((close > ohlcv["open"]) & (close > close.shift(1))
                 & (close > zones["support_high"]))
    return (touched & held & confirmed).astype(bool).rename("support_bounce")
