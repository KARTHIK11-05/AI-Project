"""Paper trades against the backtest (Task 5.14, PRD 8, D80).

`python -m research.paper_report [--db PATH] [--out PATH]` writes `reports/paper_vs_backtest.md`.

The backtest win rate p0 is the champion's out-of-sample one, the figure the drift check
uses (D75): the hit rate of the analog pool's events (folds 1-4) at or above the champion's
threshold. A paper trade counts when it is closed, came from a scan (`scan_id` set) and was
taken under the champion compared; open trades, trades from no scan and trades under another
champion are counted apart and left out. A win is a trade that reached its target, the
label's 1; a timeout counts by its realised R and is not a win (PRD 8).

A verdict needs `PAPER_MIN_TRADES` counted trades spanning `PAPER_MIN_MONTHS` from the first
entry to the last exit. Below that the report says the sample is too small to judge and gives
none. With enough trades the wins are compared with the central `PAPER_INTERVAL_LEVEL`
interval of Binomial(n, p0): inside, below or above.

Paper trades are simulated forward trades on live prices; nothing was traded. The backtest
figure is an out-of-sample backtest result. Neither is a live track record (D80).

The layer rule keeps `research/` from importing `decision/` or `agents/`, so the interval and
the pool's win rate are computed here; `tests/test_paper_report.py` checks they agree with
`agents.learning`. The report is deterministic: no timestamps, trades in a fixed order.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from scipy.stats import binom

import config
from core.state import StateStore
from data.quality_checker import SURVIVORSHIP_NOTE
from models import registry

POOL_FILE = "analog_pool.parquet"       # decision.analogs.POOL_FILE (layer rule: not imported)
REPORT_PATH = config.REPORTS_DIR / "paper_vs_backtest.md"
VERDICTS = ("too small", "inside", "below", "above")


@dataclass(frozen=True)
class PaperSummary:
    champion: str                            # "<model>/<version>"
    p0: float                                # out-of-sample backtest win rate
    p0_events: int                           # pool events behind p0
    trades: tuple[dict, ...]                 # counted, by exit date then trade id
    open_trades: int
    excluded_no_scan: int
    excluded_other_version: dict[str, int] = field(default_factory=dict)
    n: int = 0
    wins: int = 0
    mean_r: float | None = None
    first_entry: str | None = None
    last_exit: str | None = None
    enough: bool = False
    low: int | None = None                   # the interval of wins for n trades
    high: int | None = None
    verdict: str = "too small"


def win_interval(n: int, p0: float, level: float | None = None) -> tuple[int, int]:
    """Central `level` interval of the number of wins in n trades at win rate p0."""
    level = config.PAPER_INTERVAL_LEVEL if level is None else level
    tail = (1 - level) / 2
    return int(binom.ppf(tail, n, p0)), int(binom.ppf(1 - tail, n, p0))


def pool_win_rate(pool: pd.DataFrame, *, threshold: float) -> tuple[float, int]:
    """(hit rate, events) of the out-of-sample events at or above the threshold."""
    taken = pool[pool["p_adj"] >= threshold]
    if taken.empty:
        raise ValueError("no out-of-sample event at or above the threshold")
    return float(taken["label"].mean()), len(taken)


def backtest_win_rate(*, registry_root=None) -> tuple[str, float, int]:
    """The champion's version string, its out-of-sample win rate and the events behind it."""
    champion = registry.read_champion(root=registry_root)
    root = Path(registry_root or config.REGISTRY_DIR)
    pool = pd.read_parquet(root / champion.model_name / champion.version / POOL_FILE)
    p0, events = pool_win_rate(pool, threshold=champion.threshold)
    return f"{champion.model_name}/{champion.version}", p0, events


def _event_table_hash(*, registry_root=None) -> str:
    return registry.read_champion(root=registry_root).event_table_hash


def _enough_time(first_entry: str, last_exit: str) -> bool:
    return (pd.Timestamp(first_entry) + pd.DateOffset(months=config.PAPER_MIN_MONTHS)
            <= pd.Timestamp(last_exit))


def summarise(store, *, champion: str, p0: float, p0_events: int) -> PaperSummary:
    """The counted trades and, with enough of them, the verdict."""
    rows = store.query("SELECT trade_id, ticker, entry_date, exit_date, outcome, r_multiple, "
                       "days_held, model_version, scan_id, status FROM positions")
    open_trades = sum(r["status"] != "closed" for r in rows)
    closed = [r for r in rows if r["status"] == "closed"]
    no_scan = [r for r in closed if not r["scan_id"]]
    other: dict[str, int] = {}
    for r in closed:
        if r["scan_id"] and r["model_version"] != champion:
            other[r["model_version"]] = other.get(r["model_version"], 0) + 1
    counted = sorted((r for r in closed if r["scan_id"] and r["model_version"] == champion),
                     key=lambda r: (r["exit_date"], r["trade_id"]))
    base = dict(champion=champion, p0=p0, p0_events=p0_events, trades=tuple(counted),
                open_trades=open_trades, excluded_no_scan=len(no_scan),
                excluded_other_version=dict(sorted(other.items())))
    if not counted:
        return PaperSummary(**base)
    n = len(counted)
    wins = sum(r["outcome"] == "target" for r in counted)
    first_entry = min(r["entry_date"] for r in counted)
    last_exit = max(r["exit_date"] for r in counted)
    enough = n >= config.PAPER_MIN_TRADES and _enough_time(first_entry, last_exit)
    low, high = win_interval(n, p0)
    verdict = ("too small" if not enough else "below" if wins < low
               else "above" if wins > high else "inside")
    mean_r = sum(float(r["r_multiple"]) for r in counted) / n
    return PaperSummary(**base, n=n, wins=wins, mean_r=mean_r, first_entry=first_entry,
                        last_exit=last_exit, enough=enough, low=low, high=high, verdict=verdict)


def _verdict_line(s: PaperSummary) -> str:
    level = f"{config.PAPER_INTERVAL_LEVEL:.0%}"
    if not s.enough:
        span = (f" from {s.first_entry} to {s.last_exit}" if s.n else "")
        return (f"**The sample is too small to judge**: {s.n} closed paper trades{span}. A verdict "
                f"needs at least {config.PAPER_MIN_TRADES} closed trades over at least "
                f"{config.PAPER_MIN_MONTHS} months (PRD section 8, D80).")
    where = {"inside": "inside", "below": "below", "above": "above"}[s.verdict]
    return (f"**{s.wins} wins in {s.n} trades is {where} the backtest's {level} interval** for "
            f"{s.n} trades at {s.p0:.1%}: {s.low} to {s.high} wins.")


def render_paper_report(summary: PaperSummary, *, event_table_hash: str, universe_date: str) -> str:
    level = f"{config.PAPER_INTERVAL_LEVEL:.0%}"
    lines = [
        "# Paper trades against the backtest",
        "",
        "This is not a live track record (D80). Paper trades are simulated forward trades on live "
        "prices, and nothing was traded; the backtest figure is an out-of-sample backtest result.",
        "",
        "## Verdict",
        "",
        _verdict_line(summary),
        "",
        "## Backtest",
        "",
        f"- Champion: `{summary.champion}`",
        f"- Out-of-sample backtest win rate: {summary.p0:.1%}, from {summary.p0_events} events of folds 1-4 at "
        f"or above the champion's threshold (the drift check's figure, D75)",
        f"- A trade is a win when it reaches its target; a timeout counts by its realised R",
        "",
        "## Paper trades",
        "",
        f"- Counted (closed, from a scan, under `{summary.champion}`): {summary.n}",
        f"- Wins: {summary.wins}" + (f" ({summary.wins / summary.n:.1%})" if summary.n else ""),
        f"- Mean R: {summary.mean_r:+.2f}" if summary.mean_r is not None else "- Mean R: none yet",
        f"- Still open: {summary.open_trades}",
        f"- Left out, not from a scan: {summary.excluded_no_scan}",
        "- Left out, under another champion: "
        + (", ".join(f"{v}: {k}" for v, k in summary.excluded_other_version.items()) or "none"),
    ]
    if summary.n:
        low, high = summary.low, summary.high
        lines += [f"- {level} interval of wins for {summary.n} trades at {summary.p0:.1%}: {low} to {high}"]
    lines += ["", "## Counted trades", ""]
    if summary.trades:
        lines += ["| Trade | Entry | Exit | Outcome | R | Days |", "| --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {r['trade_id']} | {r['entry_date']} | {r['exit_date']} | {r['outcome']} "
                  f"| {float(r['r_multiple']):+.2f} | {r['days_held']} |" for r in summary.trades]
    else:
        lines += ["None yet. Paper trading starts after the January 2027 submission (sub-phase 5E, D80)."]
    lines += [
        "",
        "## Provenance",
        "",
        f"- {SURVIVORSHIP_NOTE.format(universe_date=universe_date)}",
        f"- Event table hash: `{event_table_hash}`",
        f"- Config hash: `{config.config_hash()}`",
        "",
    ]
    return "\n".join(lines)


def write_paper_report(*, store=None, registry_root=None, path=None,
                       universe_date: str | None = None) -> Path:
    from data.build_universe import read_universe

    store = store or StateStore()
    champion, p0, events = backtest_win_rate(registry_root=registry_root)
    if universe_date is None:
        universe = read_universe()
        universe_date = str(universe["as_of"].iloc[0]) if len(universe) else "unknown"
    text = render_paper_report(summarise(store, champion=champion, p0=p0, p0_events=events),
                               event_table_hash=_event_table_hash(registry_root=registry_root),
                               universe_date=universe_date)
    path = Path(path or REPORT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m research.paper_report")
    parser.add_argument("--db", type=Path, help="state database (default: config.STATE_DB_PATH)")
    parser.add_argument("--out", type=Path, help=f"default: {REPORT_PATH}")
    args = parser.parse_args(argv)
    store = StateStore(args.db) if args.db else StateStore()
    try:
        print(write_paper_report(store=store, path=args.out))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
