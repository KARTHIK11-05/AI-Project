"""Paper trades and the position monitor (Task 5.1, TRD 12.2, rules 3 and 6, D73).

`take_paper_trade` records a candidate the owner took as an open paper position: the
planned levels from the scan, the candidate as scored, the scan and the champion version.
No order is placed and nothing is sized (rule 3, D17).

`check_positions` replays every open position through `core.trade_rule.replay_trade` on
the prices known at `now` and writes what the rule says: still open (with the rule's own
entry, stop and target once the entry bar exists) or closed with its exit, outcome and R.
The monitor holds no exit logic of its own (rule 6), so a paper trade ends exactly as the
backtest's label would. `run_once` is one thread cycle: it pauses while the system is
DOWNLOADING or under MAINTENANCE, runs only when `due` (NSE hours, and once after the
close), and always writes the heartbeat. There is no cap on the number of positions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Callable, Mapping

import pandas as pd

import config
from agents import learning
from core.calendar import IST, NSECalendar
from core.state import SystemStatus
from core.trade_rule import OPEN, TradeResult, replay_trade

log = logging.getLogger(__name__)

HEARTBEAT = "position_monitor"
PAUSED = (SystemStatus.DOWNLOADING.value, SystemStatus.MAINTENANCE.value)
Reader = Callable[[str, date | None, date, date], pd.DataFrame]


@dataclass(frozen=True)
class MonitorResult:
    checked: tuple[str, ...]                  # trade ids replayed this cycle
    closed: tuple[str, ...]                   # closed this cycle
    errors: tuple[tuple[str, str], ...]       # (trade id, reason); the others carry on


def default_reader() -> Reader:
    from data.db import get_ohlcv
    return get_ohlcv


def market_calendar(*, reader: Reader | None = None, today: date | None = None) -> NSECalendar:
    """NSE trading days: the benchmark's history in the lake, weekdays after it."""
    today = today or datetime.now(IST).date()
    reader = reader or default_reader()
    return NSECalendar(reader(config.BENCHMARK_TICKER, None, today, today).index)


def trade_id(ticker: str, signal_date: str) -> str:
    return f"{ticker}@{signal_date}"


def take_paper_trade(candidate: Mapping, *, store, model_version: str, scan_id: str | None = None,
                     calendar: NSECalendar | None = None) -> str:
    """Opens a paper position for a candidate record (`Candidate.to_record()`). It enters at
    the next trading day's open, as the trade rule does; until that bar exists the position
    carries the scan's planned levels. ValueError if this candidate was already taken."""
    ticker, signal = candidate["ticker"], str(candidate["signal_date"])[:10]
    tid = trade_id(ticker, signal)
    if store.query("SELECT 1 FROM positions WHERE trade_id = ?", (tid,)):
        raise ValueError(f"{tid} was already taken as a paper trade")
    calendar = calendar or market_calendar()
    entry_date = calendar.add_trading_days(date.fromisoformat(signal), 1)
    store.write_position({
        "trade_id": tid, "ticker": ticker, "entry_date": entry_date.isoformat(),
        "entry": float(candidate["entry"]), "stop": float(candidate["stop"]),
        "target": float(candidate["target"]), "status": "open", "outcome": OPEN,
        "model_version": model_version, "signal_date": signal, "scan_id": scan_id,
        "candidate_record": dict(candidate), "risk_pct": candidate.get("risk_pct")})
    return tid


def _iso(ts) -> str | None:
    return None if ts is None else pd.Timestamp(ts).date().isoformat()


def _update(row: Mapping, result: TradeResult, now: datetime) -> dict:
    """The position as the trade rule leaves it."""
    out = {**row, "checked_at": now.isoformat(), "outcome": result.outcome}
    if result.entry is not None:                  # the entry bar exists: the rule's levels
        out.update(entry_date=_iso(result.entry_date), entry=result.entry, stop=result.stop,
                   target=result.target, risk_pct=result.risk_pct)
    if result.outcome != OPEN:                    # target, stop, timeout or no_trade
        out.update(status="closed", exit_date=_iso(result.exit_date), exit_price=result.exit_price,
                   r_multiple=result.r_multiple, return_pct=result.return_pct,
                   days_held=result.days_held)
    return out


def check_positions(*, store, now: datetime, reader: Reader | None = None) -> MonitorResult:
    """Replays every open position on the prices known at `now` and writes the result.
    A position whose prices cannot be read is listed in `errors`; the rest carry on."""
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    reader = reader or default_reader()
    asof = now.astimezone(IST).date()
    rows = store.query("SELECT * FROM positions WHERE status = 'open' ORDER BY trade_id")
    checked, closed, errors = [], [], []
    for row in rows:
        tid = row["trade_id"]
        try:
            ohlcv = reader(row["ticker"], None, asof, asof)
            signal = pd.Timestamp(row["signal_date"])
            if signal not in ohlcv.index:
                raise ValueError(f"no bar on the signal date {signal.date()}")
            result = replay_trade(ohlcv, signal)
            record = _update(row, result, now)
            record["candidate_record"] = store.get_json("positions", "candidate_record", trade_id=tid)
            store.write_position(record)
            checked.append(tid)
            if record["status"] == "closed":
                learning.record_closure(store, record)
                closed.append(tid)
        except Exception as exc:                  # one bad position must not stop the others
            log.exception("position %s (%s) could not be checked", tid, row["ticker"])
            errors.append((tid, f"{row['ticker']}: {type(exc).__name__}: {exc}"))
    return MonitorResult(tuple(checked), tuple(closed), tuple(errors))


def _close_time() -> time:
    hh, mm = config.MARKET_CLOSE.split(":")
    return time(int(hh), int(mm))


def due(now: datetime, *, last_run: datetime | None, calendar: NSECalendar) -> bool:
    """True in NSE hours, and once after the close on a trading day (TRD 12.2)."""
    if calendar.is_market_open(now):
        return True
    local = now.astimezone(IST)
    if not calendar.is_trading_day(local.date()) or local.time() <= _close_time():
        return False
    close = datetime.combine(local.date(), _close_time(), IST)
    return last_run is None or last_run.astimezone(IST) <= close


def paused(store) -> bool:
    status = store.get_system_status()
    return bool(status) and status["status"] in PAUSED


def run_once(*, store, now: datetime | None = None, reader: Reader | None = None,
             calendar: NSECalendar | None = None, last_run: datetime | None = None
             ) -> MonitorResult | None:
    """One monitor cycle: None when paused or not due. The heartbeat is written either way;
    its `last_error` lists the positions that could not be checked."""
    now = now or datetime.now(IST)
    result = None
    if not paused(store):
        calendar = calendar or market_calendar(reader=reader, today=now.astimezone(IST).date())
        if due(now, last_run=last_run, calendar=calendar):
            result = check_positions(store=store, now=now, reader=reader)
            if result.closed:
                try:                              # TRD 12.3: a drift check after each closure
                    learning.check_drift(store=store, now=now)
                except Exception:
                    log.exception("drift check failed")
    error = "; ".join(reason for _, reason in result.errors) if result and result.errors else None
    store.write_heartbeat(HEARTBEAT, last_error=error, at=now.isoformat())
    return result
