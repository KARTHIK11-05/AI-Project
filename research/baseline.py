"""The Phase 1 baseline run (Task 1.20): `python -m research.baseline [--rebuild]`.

Builds the full event table (every usable ticker, GARCH feature included), leaves out
signals whose label window is not yet complete (D30), and saves it to `config.EVENTS_PATH`
with its hash, unless a saved table exists and `--rebuild` is not given. Writes
`reports/event_counts.md` (counts per fold and per year, with the table's hash), then runs
the rule baseline through the four walk-forward folds and writes `reports/baseline.md`.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date

import pandas as pd

import config
from data.db import get_ohlcv
from features.events import build_event_table, load_event_table, save_event_table
from models.contenders.rule_baseline import RuleBaseline
from models.volatility import garch_vol_forecast
from research.harness import PerformanceReport, make_folds, run_backtest
from research.report import write_backtest_report, write_event_counts


def resolvable(events: pd.DataFrame, trading_days) -> pd.DataFrame:
    """The events whose whole label window lies inside the calendar (D30): signals before
    the trading day LABEL_WINDOW_DAYS + 1 before its last day, which is the holdout's test
    end. A later signal could only be in the table if it resolved quickly."""
    days = pd.DatetimeIndex(trading_days).sort_values()
    return events[events["signal_date"] < days[-(config.LABEL_WINDOW_DAYS + 1)]]


def build_events(path=None, *, tickers=None, asof=None, reader=None) -> tuple[pd.DataFrame, str]:
    """Builds the event table with the GARCH fit, drops signals whose label window is not
    complete, and saves it; returns it and its hash."""
    day = pd.Timestamp(asof if asof is not None else date.today()).normalize().date()
    calendar = (reader or get_ohlcv)(config.BENCHMARK_TICKER, None, day, day).index
    events = build_event_table(tickers, asof=day, reader=reader,
                               vol_forecast=garch_vol_forecast)
    events = resolvable(events, calendar).reset_index(drop=True)
    return events, save_event_table(events, path)


def run_baseline(events: pd.DataFrame, *, reader=None, report_path=None, universe_date=None,
                 trading_days=None) -> PerformanceReport:
    """The rule baseline through folds 1-4 (no holdout); writes the report."""
    folds = make_folds(trading_days, reader=reader)
    report = run_backtest(RuleBaseline(reader=reader), events, folds, reader=reader)
    write_backtest_report(report, report_path or config.REPORTS_DIR / "baseline.md",
                          universe_date=universe_date)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m research.baseline")
    parser.add_argument("--rebuild", action="store_true",
                        help="build the event table even if a saved one exists")
    args = parser.parse_args(argv)
    from data.db import use_research_lake
    use_research_lake()                 # research reads the frozen price snapshot (D81)
    path = config.EVENTS_PATH
    if args.rebuild or not path.exists():
        from data.snapshot import read_manifest
        events, digest = build_events(path, asof=read_manifest()["asof"])   # D81
    else:
        events, digest = load_event_table(path)
    write_event_counts(events, digest)
    report = run_baseline(events)
    row = report.summary.loc["overall"]
    print(f"{report.model_name}: {int(row['trades'])} trades, expectancy "
          f"{row['expectancy_r']:+.3f}R; event table {digest[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
