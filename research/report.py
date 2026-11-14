"""Markdown reports written by code, never by hand (TRD 8.3).

`render_backtest` turns a `PerformanceReport` into text that depends only on the report and
the universe date: no timestamps, fixed number formats, rows in a fixed order. Two runs on
the same inputs therefore give byte-identical files. Every report prints the survivorship
note, the event-table hash and the config hash.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

import config
from data.build_universe import read_universe
from data.quality_checker import SURVIVORSHIP_NOTE
from research.harness import PerformanceReport

NOTES = (
    "2011-13 can only ever be training data in an expanding design, and so is the rest of "
    "2011-16: every fold trains on it and none tests it. No result below covers it.",
    "Stage 5 (the fundamental and event vetoes) is not in the backtest: its inputs are live "
    "only (D9). Events are the stage 1-4 survivors with the price-action trigger.",
    "Trades follow `core/trade_rule.simulate_trade`, with costs of {cost:.2f}% per side. "
    "Per-trade figures treat every event independently; a win is a trade with R above zero.",
    "The interval is the central {level:.0f}% of {draws:,} month-block bootstrap draws "
    "(seed {seed}). Drawdown comes from a separate curve risking {risk:g}% of equity per "
    "trade with at most {cap} trades open.",
)

_HEADER = ("| Trades | Win rate | Expectancy (R) | {level:.0f}% interval | Mean ROI | "
           "Median days held | Max drawdown |\n| --- | --- | --- | --- | --- | --- | --- |")


def _num(value: float, fmt: str) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else format(value, fmt)


def _summary_row(row: pd.Series) -> str:
    interval = ("n/a" if math.isnan(row["ci_low"])
                else f"{row['ci_low']:+.3f} to {row['ci_high']:+.3f}")
    win = "n/a" if math.isnan(row["win_rate"]) else f"{row['win_rate'] * 100:.1f}%"
    roi = "n/a" if math.isnan(row["mean_roi_pct"]) else f"{row['mean_roi_pct']:+.2f}%"
    drawdown = ("n/a" if math.isnan(row["max_drawdown_pct"])
                else f"{row['max_drawdown_pct']:.1f}%")
    return (f"| {int(row['trades'])} | {win} | {_num(row['expectancy_r'], '+.3f')} | {interval} "
            f"| {roi} | {_num(row['median_days_held'], '.1f')} | {drawdown} |")


def _universe_date() -> str:
    universe = read_universe()
    return str(universe["as_of"].iloc[0]) if len(universe) else "unknown"


def render_backtest(report: PerformanceReport, *, universe_date: str | None = None) -> str:
    """The report as Markdown text."""
    date = universe_date if universe_date is not None else _universe_date()
    header = _HEADER.format(level=config.BOOTSTRAP_LEVEL * 100)
    lines = [
        f"# Backtest: {report.model_name}",
        "",
        SURVIVORSHIP_NOTE.format(universe_date=date),
        "",
        f"- Event table hash: `{report.event_table_hash}`",
        f"- Config hash: `{report.config_hash}`",
        "",
        "## Notes",
        "",
    ]
    lines += ["- " + note.format(cost=config.COST_PER_SIDE_PCT, level=config.BOOTSTRAP_LEVEL * 100,
                                 draws=config.BOOTSTRAP_DRAWS, seed=config.SEED,
                                 risk=config.EQUITY_RISK_PCT, cap=config.EQUITY_MAX_OPEN)
              for note in NOTES]
    lines += [
        "",
        "## Folds",
        "",
        "| Fold | Tests | Train before | Validation from | Training events | Fit | Validation "
        "| Test events | Threshold | Trades |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report.folds:
        f = r.fold
        tests = (f"{f.score_start.date()} to {f.test_end.date()}" if f.test_end is not None
                 else f"from {f.score_start.date()}")
        lines.append(f"| {f.name} | {tests} | {f.train_end.date()} | {f.validation_start.date()} "
                     f"| {r.n_train} | {r.n_fit} | {r.n_validation} | {r.n_test} "
                     f"| {r.threshold:.2f} | {r.n_taken} |")
    lines += ["", "## Overall", "", header, _summary_row(report.summary.loc["overall"]), ""]
    if report.trades.empty:
        lines += ["No trades.", ""]
    else:
        counts = report.trades["outcome"].value_counts()
        lines += ["Outcomes: " + ", ".join(f"{o} {int(counts.get(o, 0))}"
                                           for o in ("target", "stop", "timeout")), ""]
    lines += ["## Per regime", ""]
    for regime in [r for r in report.summary.index if r != "overall"]:
        lines += [f"### {regime}", "", header, _summary_row(report.summary.loc[regime]), ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def write_backtest_report(report: PerformanceReport, path: Path | None = None, *,
                          universe_date: str | None = None) -> Path:
    """Writes the report (default `REPORTS_DIR/backtest_<model>.md`) with LF line endings."""
    path = Path(path if path is not None
                else config.REPORTS_DIR / f"backtest_{report.model_name}.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_backtest(report, universe_date=universe_date), encoding="utf-8",
                    newline="\n")
    return path
