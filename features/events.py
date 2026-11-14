"""The event table every model trains and tests on (TRD 7.3, 14; D26).

An event is a ticker-date that passes funnel stages 1-4 (`features.funnel`) and shows the
price-action trigger, a confirmed support bounce (`price_action.support_bounce`). After an
event the ticker's next `EVENT_COOLOFF_DAYS` trading days cannot produce another, counted
from the last event kept, so the same dates are chosen however much later data exists.

Each row holds the event's identity and regime, its indicator vector at the signal date
(`config.FEATURE_COLUMNS`) and its trade from `core.trade_rule.simulate_trade`: the label
(1 only on target), R multiple, days held and the trade's other fields. Only resolved
trades (target, stop or timeout) enter the table; an event whose trade is still open at
the as-of date is left out until the data resolves it.

The table is saved as Parquet with a content hash in its metadata, so a result can always
be tied to the exact events it used. `load_event_table` refuses a file whose rows no longer
match the stored hash.

The GARCH feature needs a model fit, which only `models/` may do: the caller passes
`models.volatility.garch_vol_forecast` as `vol_forecast`, as for `indicator_vector`.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config
from core.trade_rule import simulate_trade
from data.db import QuarantinedTickerError, UnknownTickerError, get_ohlcv, lake_tickers
from features.funnel import funnel_frame
from features.ml_features import VolForecast, indicator_vector
from features.price_action import support_bounce

LABELLED_OUTCOMES = ("target", "stop", "timeout")
TRADE_COLUMNS = ("label", "r_multiple", "days_held", "outcome", "entry_date", "exit_date",
                 "risk_pct", "return_pct")
EVENT_COLUMNS = ("event_id", "ticker", "signal_date", "regime",
                 *config.FEATURE_COLUMNS, *TRADE_COLUMNS)
HASH_KEY, CONFIG_HASH_KEY = b"event_table_hash", b"config_hash"


class EventTableError(Exception):
    """A saved event table does not match its stored hash."""


def select_events(passed: pd.Series, trigger: pd.Series) -> pd.DatetimeIndex:
    """Dates where the funnel passed and the trigger fired, keeping a date only if it is more
    than EVENT_COOLOFF_DAYS trading days after the last date kept."""
    if not passed.index.equals(trigger.index):
        raise ValueError("passed and trigger must cover the same dates")
    candidates = np.flatnonzero(passed.to_numpy(dtype=bool) & trigger.to_numpy(dtype=bool))
    kept: list[int] = []
    for i in candidates:
        if not kept or i - kept[-1] > config.EVENT_COOLOFF_DAYS:
            kept.append(int(i))
    return pd.DatetimeIndex(passed.index[kept])


def regime_of(dates) -> np.ndarray:
    """The regime name for each date: the last of config.REGIMES starting on or before it."""
    days = pd.DatetimeIndex(pd.to_datetime(dates))
    starts = pd.DatetimeIndex([pd.Timestamp(start) for _, start in config.REGIMES])
    pos = starts.searchsorted(days, side="right") - 1
    if (pos < 0).any():
        first = days[pos < 0][0].date()
        raise ValueError(f"{first} is before the first regime ({config.REGIMES[0][1]})")
    names = np.array([name for name, _ in config.REGIMES], dtype=object)
    return names[pos]


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=_DTYPES.get(c, "float64")) for c in EVENT_COLUMNS})


_DTYPES = {"event_id": object, "ticker": object, "signal_date": "datetime64[ns]",
           "regime": object, "outcome": object, "entry_date": "datetime64[ns]",
           "exit_date": "datetime64[ns]"}


def ticker_events(ticker: str, ohlcv: pd.DataFrame, benchmark: pd.DataFrame, *,
                  vol_forecast: VolForecast | None = None) -> pd.DataFrame:
    """Every event of one ticker in `ohlcv`, resolved or not (unresolved label is NaN)."""
    dates = select_events(funnel_frame(ohlcv, benchmark)["passed"], support_bounce(ohlcv))
    if not len(dates):
        return _empty()
    features = indicator_vector(ohlcv, vol_forecast=vol_forecast, garch_dates=dates).loc[dates]
    trades = [simulate_trade(ohlcv, day) for day in dates]
    out = pd.DataFrame({
        "event_id": [f"{ticker}:{day:%Y-%m-%d}" for day in dates],
        "ticker": ticker,
        "signal_date": dates,
        "regime": regime_of(dates),
    })
    out = pd.concat([out, features.reset_index(drop=True)], axis=1)
    out["label"] = [float(t.outcome == "target") if t.outcome in LABELLED_OUTCOMES else np.nan
                    for t in trades]
    for column in TRADE_COLUMNS[1:]:
        out[column] = [getattr(t, column) for t in trades]
    out = out.astype({c: t for c, t in _DTYPES.items()})
    # numeric even when every trade is still open (all None), so tickers combine cleanly
    out = out.astype({c: "float64" for c in ("r_multiple", "days_held", "risk_pct", "return_pct")})
    return out[list(EVENT_COLUMNS)]


def build_event_table(tickers: list[str] | None = None, *, asof=None, reader=None,
                      vol_forecast: VolForecast | None = None) -> pd.DataFrame:
    """The labelled event table for `tickers` (default: the lake except the benchmark),
    from prices read through `get_ohlcv` with `asof` (default today). Quarantined or missing
    tickers are skipped. Rows are sorted by signal date, then ticker."""
    read = reader or get_ohlcv
    day = pd.Timestamp(asof if asof is not None else date.today()).normalize().date()
    if tickers is None:
        tickers = [t for t in lake_tickers() if t != config.BENCHMARK_TICKER]
    benchmark = read(config.BENCHMARK_TICKER, None, day, day)
    parts = []
    for ticker in sorted(set(tickers)):
        try:
            ohlcv = read(ticker, None, day, day)
        except (QuarantinedTickerError, UnknownTickerError):
            continue
        parts.append(ticker_events(ticker, ohlcv, benchmark, vol_forecast=vol_forecast))
    parts = [p for p in parts if len(p)]
    events = pd.concat(parts, ignore_index=True) if parts else _empty()
    labelled = events[events["outcome"].isin(LABELLED_OUTCOMES)]
    labelled = labelled.astype({"label": "int64", "days_held": "int64"})
    return (labelled.sort_values(["signal_date", "ticker"], kind="stable")
            .reset_index(drop=True)[list(EVENT_COLUMNS)])


def event_table_hash(events: pd.DataFrame) -> str:
    """SHA-256 of the table's columns, dtypes and every value, in row order."""
    digest = hashlib.sha256()
    digest.update(json.dumps([[c, str(t)] for c, t in events.dtypes.items()]).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(events, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def save_event_table(events: pd.DataFrame, path: Path | None = None) -> str:
    """Writes the table as Parquet with its hash and the config hash; returns the hash."""
    path = Path(path if path is not None else config.EVENTS_PATH)
    digest = event_table_hash(events)
    table = pa.Table.from_pandas(events, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta.update({HASH_KEY: digest.encode(), CONFIG_HASH_KEY: config.config_hash().encode()})
    pq.write_table(table.replace_schema_metadata(meta), path)
    return digest


def load_event_table(path: Path | None = None) -> tuple[pd.DataFrame, str]:
    """The saved table and its hash; raises EventTableError if the rows do not match it."""
    path = Path(path if path is not None else config.EVENTS_PATH)
    table = pq.read_table(path)
    stored = (table.schema.metadata or {}).get(HASH_KEY, b"").decode()
    events = table.to_pandas()
    actual = event_table_hash(events)
    if actual != stored:
        raise EventTableError(f"{path}: content hash {actual[:12]} does not match the "
                              f"stored hash {stored[:12] or '(none)'}")
    return events, stored
