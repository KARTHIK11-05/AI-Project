"""The on-demand scan (TRD 10, Tasks 3.6-3.7, D53).

`scan(asof)` runs the six steps on one date:

1. Funnel stages 1-4 (`features.funnel.run_funnel`), then the price-action trigger: a
   survivor is an event only when `live_event` finds that the event-table rule (funnel pass,
   support bounce, cool-off) selects `asof` itself. Its features are the event table's.
2. Stage 5 vetoes (`decision.vetoes.stage5`) on events only, before any model runs.
3. Stage 6: the champion's raw score, loaded only through `models.registry`; calibration;
   the SMC/ICT status of the event and `p_adj`.
4. The gate (`decision.gate.check_gate`) on the trade levels.
5. Analogs, predicted ROI%, expected days and the quadrant (`decision.analogs`).
6. Rank by `p_adj` (ties by ticker); a passer whose close is more than
   `WATCHLIST_TRIGGER_PCT` above its trigger level, the top of the support zone it bounced
   from, goes to the watchlist with that level stored; the top `MAX_CANDIDATES` of the
   rest are Immediate. No Immediate candidate means Wait.

Trade levels on a card are the trade rule's, as if entered at the `asof` close: the next
open is not known yet. Fundamentals are fetched live only when `asof` is the current date;
a past date uses the snapshot stored on or before it, or none. The scan, its candidates and
its watchlist entries are written to `state.sqlite`.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import config
from core.calendar import IST
from core.trade_rule import simulate_trade
from data.db import QuarantinedTickerError, UnknownTickerError, get_ohlcv
from data.fundamentals import get_fundamentals, latest_fundamentals
from data.quality_checker import SURVIVORSHIP_NOTE
from decision.analogs import POOL_FILE, SETUP_TYPE, estimate, find_analogs, quadrant
from decision.gate import GATE_CHECKS, check_gate, trade_measures
from decision.smc_confirm import DELTA_FILE, SmcDelta
from decision.vetoes import active_alerts, event_veto, stage5
from features.events import regime_of, select_events
from features.funnel import MEASURE_COLUMNS, funnel_frame, run_funnel
from features.ml_features import indicator_vector
from features.price_action import support_bounce, zone_features
from features.smc_features import smc_status
from models import registry
from models.calibration import Calibration

CANDIDATE_FIELDS = ("ticker", "signal_date", "entry", "stop", "target", "risk_pct", "rr",
                    "p_raw", "p_cal", "p_adj", "smc_status", "predicted_roi_pct",
                    "expected_days", "quadrant", "drivers", "active_alerts", "trigger_level",
                    "fundamentals")
IMMEDIATE, WATCHLIST = "immediate", "watchlist"
# printed with every scan and in the reports (PRD 4, D9)
OVERLAY_NOTE = ("Sentiment and fundamentals are live-only context: they carry no backtest claim, "
                "because free sources give no point-in-time history (D9).")
SCAN_STAGES = ("funnel", "trigger", "stage5", "score", "save")   # timed parts of a scan
_GUARD = threading.Lock()         # one scan at a time in this process (TRD 10 scan guard)


class ScanBusyError(RuntimeError):
    """A scan is already running."""


@dataclass(frozen=True)
class LiveEvent:
    ticker: str
    signal_date: pd.Timestamp
    close: float
    entry: float
    stop: float
    target: float
    risk_pct: float
    trigger_level: float          # top of the support zone the bounce came off
    support_low: float
    support_touches: int
    features: dict                # FEATURE_COLUMNS -> value


@dataclass(frozen=True)
class Candidate:
    ticker: str
    signal_date: str
    entry: float
    stop: float
    target: float
    risk_pct: float
    rr: float
    p_raw: float
    p_cal: float
    p_adj: float
    smc_status: str
    predicted_roi_pct: float
    expected_days: float
    quadrant: str
    drivers: dict
    active_alerts: list
    trigger_level: float
    fundamentals: dict

    def to_record(self) -> dict:
        """The candidate as JSON-safe values, in CANDIDATE_FIELDS order; NaN becomes None."""
        return {f: _json_safe(getattr(self, f)) for f in CANDIDATE_FIELDS}


@dataclass(frozen=True)
class ScanResult:
    scan_id: str
    asof: str
    immediate: list               # Candidate, at most MAX_CANDIDATES, best first
    watchlist: list               # Candidate
    wait: bool
    stage_counts: dict
    model_name: str
    model_version: str
    cached: bool = False          # served from the scans table, not recomputed
    seconds: dict = field(default_factory=dict)   # wall time per stage (SCAN_STAGES); empty when cached
    note: str = OVERLAY_NOTE      # shown with the scan: sentiment and fundamentals carry no backtest claim


@dataclass(frozen=True)
class ScoringKit:
    """The champion and everything Phase 3 measured for it."""
    model: object
    model_name: str
    version: str
    calibration: Calibration
    delta: SmcDelta
    pool: pd.DataFrame
    threshold: float
    medians: dict


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()[:10]
    return value


def load_kit(registry_root: Path | None = None) -> ScoringKit:
    """The champion, its calibration, SMC delta, analog pool, threshold and medians."""
    root = Path(registry_root or config.REGISTRY_DIR)
    champion = registry.read_champion(root=registry_root)
    if champion.calibration_path is None or champion.threshold is None \
            or champion.quadrant_medians is None:
        raise registry.RegistryError("champion.json is incomplete; run the Phase 3 commands "
                                     "(fold_runs calibrate, decision.smc_confirm, decision.analogs)")
    folder = root / champion.model_name / champion.version
    return ScoringKit(model=registry.load_champion(root=registry_root),
                      model_name=champion.model_name, version=champion.version,
                      calibration=Calibration.load(root / champion.calibration_path),
                      delta=SmcDelta.load(folder / DELTA_FILE),
                      pool=pd.read_parquet(folder / POOL_FILE),
                      threshold=champion.threshold, medians=dict(champion.quadrant_medians))


def last_trading_day(reader=None) -> date:
    """The latest trading day in the lake: the benchmark's last bar (the dashboard's scan date)."""
    today = datetime.now(IST).date()
    return (reader or get_ohlcv)(config.BENCHMARK_TICKER, None, today, today).index[-1].date()


def planned_levels(ohlcv: pd.DataFrame, signal_date) -> dict | None:
    """The trade rule's levels as if entered at the signal close: `simulate_trade` on the
    data plus one flat bar at that close. None when the rule takes no trade."""
    day = pd.Timestamp(signal_date)
    close = float(ohlcv.loc[day, "close"])
    cut = ohlcv.loc[:day]
    flat = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 0},
                        index=pd.DatetimeIndex([day + pd.Timedelta(days=1)], name=cut.index.name))
    trade = simulate_trade(pd.concat([cut, flat]), day)
    if trade.entry is None:
        return None
    return {"entry": trade.entry, "stop": trade.stop, "target": trade.target,
            "risk_pct": trade.risk_pct}


def live_event(ticker: str, ohlcv: pd.DataFrame, benchmark: pd.DataFrame, asof, *,
               vol_forecast=None) -> LiveEvent | None:
    """Today's event on `ticker`, or None: the event table's selection rule, with the
    cool-off, must pick `asof` itself."""
    day = pd.Timestamp(asof).normalize()
    if not len(ohlcv) or ohlcv.index[-1] != day:
        return None
    dates = select_events(funnel_frame(ohlcv, benchmark)["passed"], support_bounce(ohlcv))
    if day not in dates:
        return None
    levels = planned_levels(ohlcv, day)
    if levels is None:
        return None
    zone = zone_features(ohlcv).loc[day]
    features = indicator_vector(ohlcv, vol_forecast=vol_forecast, garch_dates=[day]).loc[day]
    return LiveEvent(ticker=ticker, signal_date=day, close=float(ohlcv.loc[day, "close"]),
                     trigger_level=float(zone["support_high"]),
                     support_low=float(zone["support_low"]),
                     support_touches=int(zone["support_touches"]),
                     features={c: float(features[c]) for c in config.FEATURE_COLUMNS}, **levels)


def _default_vol_forecast():
    from models.volatility import garch_vol_forecast
    return garch_vol_forecast


def _drivers(event: LiveEvent, verdict: pd.Series | None) -> dict:
    drivers = {"setup_type": SETUP_TYPE, "trigger_level": event.trigger_level,
               "support_low": event.support_low, "support_touches": event.support_touches}
    if verdict is not None:
        for column in MEASURE_COLUMNS:
            if column in verdict.index:
                value = verdict[column]
                drivers[column] = value if isinstance(value, str) else _json_safe(float(value))
    return drivers


def scan(asof: date, *, tickers: list[str] | None = None, reader=None, store=None,
         fetch: Callable | None = None, now: datetime | None = None,
         kit: ScoringKit | None = None, funnel: Callable | None = None,
         detect: Callable | None = None, status_fn: Callable | None = None,
         vol_forecast=None) -> ScanResult:
    """One scan on `asof`. A finished scan for the same date and champion version is served
    from `scans` (`cached=True`); otherwise the scan runs under the guard, and a second scan
    started while one runs raises `ScanBusyError`. The keyword arguments replace the real
    data, store, network, clock, champion and stages in tests."""
    if store is None:
        from core.state import StateStore
        store = StateStore()
    now = now or datetime.now(IST)
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    day = pd.Timestamp(asof).normalize()
    if kit is None:
        champion = registry.read_champion()
        name, version = champion.model_name, champion.version
    else:
        name, version = kit.model_name, kit.version
    cached = cached_scan(store, _scan_id(day, name, version))
    if cached is not None:
        return refresh_news(cached, store=store, now=now)
    if not _GUARD.acquire(blocking=False):
        raise ScanBusyError("a scan is already running; try again when it finishes")
    try:
        return _run_scan(day, now=now, kit=kit or load_kit(), store=store,
                         read=reader or get_ohlcv, tickers=tickers, fetch=fetch, funnel=funnel,
                         detect=detect, status_fn=status_fn or smc_status,
                         vol_forecast=vol_forecast)
    finally:
        _GUARD.release()


def _scan_id(day: pd.Timestamp, model_name: str, version: str) -> str:
    return f"{day:%Y-%m-%d}:{model_name}/{version}"


def _candidate(record: dict) -> Candidate:
    values = dict(record)
    if values["expected_days"] is None:
        values["expected_days"] = float("nan")
    return Candidate(**{f: values[f] for f in CANDIDATE_FIELDS})


def cached_scan(store, scan_id: str) -> ScanResult | None:
    """The finished scan `scan_id` rebuilt from `scans` and `candidates`, or None."""
    rows = store.query("SELECT * FROM scans WHERE scan_id = ?", (scan_id,))
    if not rows:
        return None
    row = rows[0]
    counts = store.get_json("scans", "stage_counts", scan_id=scan_id)
    found = store.query("SELECT ticker, bucket FROM candidates WHERE scan_id = ?", (scan_id,))
    buckets = {IMMEDIATE: [], WATCHLIST: []}
    for r in found:
        record = store.get_json("candidates", "record", scan_id=scan_id, ticker=r["ticker"])
        buckets[r["bucket"]].append(_candidate(record))
    for bucket in buckets.values():
        bucket.sort(key=lambda c: (-c.p_adj, c.ticker))
    model_name, version = row["model_version"].split("/", 1)
    return ScanResult(scan_id=scan_id, asof=row["asof"], immediate=buckets[IMMEDIATE],
                      watchlist=buckets[WATCHLIST], wait=bool(row["wait"]), stage_counts=counts,
                      model_name=model_name, model_version=version, cached=True)


def refresh_news(result: ScanResult, *, store, now: datetime) -> ScanResult:
    """A saved scan brought up to date with the news since it ran (D67). A candidate whose
    stock now has an event veto is dropped and counted in `vetoed_since_scan`; the others get
    their current active alerts. No model runs, nobody takes a dropped Immediate slot (the
    stocks past the cap are not saved), and the saved scan is left as it was found."""
    kept, dropped = {}, 0
    for bucket in (IMMEDIATE, WATCHLIST):
        out = []
        for c in getattr(result, bucket):
            if event_veto(c.ticker, store=store, now=now):
                dropped += 1
                continue
            out.append(replace(c, active_alerts=active_alerts(c.ticker, store=store)))
        kept[bucket] = out
    counts = {**result.stage_counts, "vetoed_since_scan": dropped,
              "immediate": len(kept[IMMEDIATE]), "watchlist": len(kept[WATCHLIST])}
    return replace(result, immediate=kept[IMMEDIATE], watchlist=kept[WATCHLIST],
                   wait=not kept[IMMEDIATE], stage_counts=counts)


def _run_scan(day: pd.Timestamp, *, now: datetime, kit: ScoringKit, store, read, tickers,
              fetch, funnel, detect, status_fn, vol_forecast) -> ScanResult:
    live = day.date() == now.astimezone(IST).date()
    if detect is None:
        forecast = vol_forecast or _default_vol_forecast()

        def detect(ticker, ohlcv, benchmark, when):
            return live_event(ticker, ohlcv, benchmark, when, vol_forecast=forecast)

    seconds, clock = {}, time.perf_counter()

    def lap(stage):
        nonlocal clock
        now_ = time.perf_counter()
        seconds[stage] = now_ - clock
        clock = now_

    # 1. funnel and trigger
    result = (funnel or run_funnel)(day, tickers, reader=read)
    lap("funnel")
    counts = dict(result.stage_counts)
    counts.update({"no_event": 0, "events": 0, "stage5": 0, "scored": 0, "gate": 0,
                   **{f"gate_{c}": 0 for c in GATE_CHECKS}, "watchlist": 0, "over_cap": 0,
                   "immediate": 0})
    benchmark = read(config.BENCHMARK_TICKER, None, day.date(), day.date())
    found = []
    for ticker in result.survivors:
        try:
            ohlcv = read(ticker, None, day.date(), day.date())
        except (QuarantinedTickerError, UnknownTickerError):
            counts["no_event"] += 1
            continue
        event = detect(ticker, ohlcv, benchmark, day.date())
        if event is None:
            counts["no_event"] += 1
            continue
        found.append((event, ohlcv))
    counts["events"] = len(found)
    lap("trigger")

    # 2. stage 5, before any model runs
    kept = []
    for event, ohlcv in found:
        if live:
            snapshot = get_fundamentals(event.ticker, day.date(), store=store, fetch=fetch)
        else:
            snapshot = latest_fundamentals(event.ticker, store=store, asof=day.date())
        veto = stage5(event.ticker, snapshot=snapshot, store=store, now=now)
        if veto.vetoed:
            counts["stage5"] += 1
            continue
        fundamentals = {"as_of": None if snapshot is None else snapshot["as_of"],
                        "quality": veto.quality, "flags": list(veto.flags)}
        kept.append((event, ohlcv, fundamentals))
    lap("stage5")

    # 3. stage 6, SMC and 4. gate, 5. analogs
    passers = []
    if kept:
        rows = pd.DataFrame([{"event_id": f"{e.ticker}:{day:%Y-%m-%d}", "ticker": e.ticker,
                              "signal_date": day, **e.features} for e, _, _ in kept])
        rows["regime"] = regime_of(rows["signal_date"])
        p_raw = np.asarray(kit.model.predict_proba(rows), dtype=float)
        p_cal = kit.calibration.transform(p_raw)
        counts["scored"] = len(kept)
        for (event, ohlcv, fundamentals), raw, cal in zip(kept, p_raw, p_cal):
            status = status_fn(event.ticker, day, ohlcv=ohlcv)
            p_adj = kit.delta.adjust(float(cal), status)
            measures = trade_measures(event.entry, event.stop, event.target)
            verdict = check_gate(p_adj=p_adj, rr=measures["rr"], risk_pct=measures["risk_pct"],
                                 target_pct=measures["target_pct"], threshold=kit.threshold)
            if not verdict.passed:
                counts["gate"] += 1
                for check in verdict.failed:
                    counts[f"gate_{check}"] += 1
                continue
            est = estimate(find_analogs(kit.pool, float(cal), day))
            verdict_row = (result.verdicts.loc[event.ticker]
                           if event.ticker in result.verdicts.index else None)
            candidate = Candidate(
                ticker=event.ticker, signal_date=f"{day:%Y-%m-%d}", entry=event.entry,
                stop=event.stop, target=event.target, risk_pct=measures["risk_pct"],
                rr=measures["rr"], p_raw=float(raw), p_cal=float(cal), p_adj=float(p_adj),
                smc_status=status, predicted_roi_pct=est.predicted_roi_pct,
                expected_days=est.expected_days,
                quadrant=quadrant(est.predicted_roi_pct, est.expected_days, kit.medians),
                drivers=_drivers(event, verdict_row),
                active_alerts=active_alerts(event.ticker, store=store),
                trigger_level=event.trigger_level, fundamentals=fundamentals)
            chased = event.close > event.trigger_level * (1 + config.WATCHLIST_TRIGGER_PCT / 100)
            passers.append((WATCHLIST if chased else IMMEDIATE, candidate))

    # 6. rank and cap
    lap("score")
    ranked = sorted(passers, key=lambda bc: (-bc[1].p_adj, bc[1].ticker))
    watch = [c for b, c in ranked if b == WATCHLIST]
    ready = [c for b, c in ranked if b == IMMEDIATE]
    immediate = ready[:config.MAX_CANDIDATES]
    counts.update(watchlist=len(watch), over_cap=len(ready) - len(immediate),
                  immediate=len(immediate), vetoed_since_scan=0)
    scan_id = _scan_id(day, kit.model_name, kit.version)
    out = ScanResult(scan_id=scan_id, asof=f"{day:%Y-%m-%d}", immediate=immediate,
                     watchlist=watch, wait=not immediate, stage_counts=counts,
                     model_name=kit.model_name, model_version=kit.version, seconds=seconds)
    _persist(out, store)
    lap("save")
    return out


def _persist(result: ScanResult, store) -> None:
    store.write_scan({"scan_id": result.scan_id, "asof": result.asof,
                      "model_version": f"{result.model_name}/{result.model_version}",
                      "stage_counts": result.stage_counts, "wait": result.wait})
    store.write_candidates(result.scan_id,
                           [(c.ticker, IMMEDIATE, c.to_record()) for c in result.immediate]
                           + [(c.ticker, WATCHLIST, c.to_record()) for c in result.watchlist])
    for c in result.watchlist:
        store.write_watchlist({"ticker": c.ticker, "trigger_level": c.trigger_level,
                               "stop": c.stop, "status": "watching"})


def render_scan_timing(result: ScanResult, *, n_tickers: int, total_seconds: float,
                       universe_date: str, fundamentals_live: bool) -> str:
    """`reports/scan_timing.md`: how long one full-universe scan took, stage by stage. Times
    are measured, so two runs differ; the layout is fixed."""
    lines = ["# Scan timing", "",
             f"- Date scanned: {result.asof}; {n_tickers:,} tickers (the whole lake except the benchmark)",
             f"- Champion: `{result.model_name}` {result.model_version}; config hash `{config.config_hash()}`",
             f"- {SURVIVORSHIP_NOTE.format(universe_date=universe_date)}",
             "- Fundamentals: " + ("fetched live from Yahoo for each event, as on the day of a real scan"
                                   if fundamentals_live else "not fetched (past date; stored snapshots only)"),
             "- A fresh state store was used, so nothing came from the scan cache.",
             f"- {result.note}", "",
             f"**Total: {total_seconds:.1f} s ({total_seconds / 60:.1f} min).**", "",
             "| Stage | What it does | Seconds | Share |", "| --- | --- | --- | --- |"]
    what = {"funnel": "stages 1-4 on every ticker", "trigger": "support bounce and cool-off on survivors",
            "stage5": "fundamentals and news vetoes on events", "score": "champion, calibration, SMC, gate, analogs",
            "save": "write the scan to state.sqlite"}
    for stage in SCAN_STAGES:
        s = result.seconds.get(stage, 0.0)
        lines.append(f"| {stage} | {what[stage]} | {s:.1f} | {s / total_seconds:.0%} |")
    lines += ["", "| Count | Value |", "| --- | --- |"]
    lines += [f"| {k} | {v:,} |" for k, v in result.stage_counts.items()]
    lines += ["", f"Result: {len(result.immediate)} Immediate, {len(result.watchlist)} on the watchlist"
              + (", Wait." if result.wait else "."), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """python -m decision.scanner timing [--asof YYYY-MM-DD] -> reports/scan_timing.md"""
    import argparse
    import tempfile

    from core.state import StateStore
    from data.db import lake_tickers
    from data.build_universe import read_universe

    parser = argparse.ArgumentParser(prog="python -m decision.scanner")
    parser.add_argument("command", choices=["timing"])
    parser.add_argument("--asof", help="date to scan (default: the lake's last trading day)")
    args = parser.parse_args(argv)
    if args.asof:
        day = date.fromisoformat(args.asof)
    else:
        last = get_ohlcv(config.BENCHMARK_TICKER, None, date.today(), date.today()).index[-1]
        day = last.date()
    tickers = [t for t in lake_tickers() if t != config.BENCHMARK_TICKER]
    now = datetime.combine(day, datetime.strptime(config.MARKET_CLOSE, "%H:%M").time(), IST)
    with tempfile.TemporaryDirectory() as tmp:
        store = StateStore(Path(tmp) / "state.sqlite")
        try:
            start = time.perf_counter()
            result = scan(day, tickers=tickers, store=store, now=now)
            total = time.perf_counter() - start
        finally:
            store.close()
    universe = read_universe()
    text = render_scan_timing(result, n_tickers=len(tickers), total_seconds=total,
                              universe_date=str(universe["as_of"].iloc[0]) if len(universe) else "unknown",
                              fundamentals_live=True)
    path = Path(config.REPORTS_DIR) / "scan_timing.md"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"wrote {path}: {total:.1f} s, {result.stage_counts['events']} events, "
          f"{len(result.immediate)} Immediate")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
