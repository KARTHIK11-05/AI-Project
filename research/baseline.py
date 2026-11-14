"""The Phase 1 baseline run (Task 1.20): `python -m research.baseline [--rebuild]`.

Builds the full event table (every usable ticker, GARCH feature included) and saves it to
`config.EVENTS_PATH` with its hash, unless a saved table exists and `--rebuild` is not given.
Then runs the rule baseline through the four walk-forward folds and writes
`reports/baseline.md`. The owner reads that report before any other model is built.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

import config
from features.events import build_event_table, load_event_table, save_event_table
from models.contenders.rule_baseline import RuleBaseline
from models.volatility import garch_vol_forecast
from research.harness import PerformanceReport, make_folds, run_backtest
from research.report import write_backtest_report


def build_events(path=None, *, tickers=None, asof=None, reader=None) -> tuple[pd.DataFrame, str]:
    """Builds the event table with the GARCH fit and saves it; returns it and its hash."""
    events = build_event_table(tickers, asof=asof, reader=reader,
                               vol_forecast=garch_vol_forecast)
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
    path = config.EVENTS_PATH
    if args.rebuild or not path.exists():
        events, digest = build_events(path)
    else:
        events, digest = load_event_table(path)
    report = run_baseline(events)
    row = report.summary.loc["overall"]
    print(f"{report.model_name}: {int(row['trades'])} trades, expectancy "
          f"{row['expectancy_r']:+.3f}R; event table {digest[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
