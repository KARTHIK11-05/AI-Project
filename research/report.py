"""Markdown reports written by code, never by hand (TRD 8.3).

`render_backtest` turns a `PerformanceReport` into text that depends only on the report and
the universe date: no timestamps, fixed number formats, rows in a fixed order. Two runs on
the same inputs therefore give byte-identical files. Every report prints the survivorship
note, the event-table hash and the config hash.
"""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import pandas as pd

import config
from data.build_universe import read_universe
from data.db import get_ohlcv
from data.quality_checker import SURVIVORSHIP_NOTE
from research.harness import PerformanceReport, make_folds, split_fold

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


# --- event counts (Task 2.2) ------------------------------------------------------------

def render_event_counts(events: pd.DataFrame, event_table_hash: str, *, trading_days=None,
                        universe_date: str | None = None, reader=None) -> str:
    """Counts per fold (as the splitter sees them) and per year, with the table's hash: the
    run log of an event-table build. A fold with fewer than THRESHOLD_MIN_TRADES test events
    is flagged for the owner."""
    date = universe_date if universe_date is not None else _universe_date()
    if trading_days is None:
        today = dt.date.today()
        trading_days = (reader or get_ohlcv)(config.BENCHMARK_TICKER, None, today, today).index
    days = pd.DatetimeIndex(trading_days).sort_values()
    folds = make_folds(days, include_holdout=True)
    bound = days[-(config.LABEL_WINDOW_DAYS + 1)]
    signals = events["signal_date"]
    lines = [
        "# Event table",
        "",
        SURVIVORSHIP_NOTE.format(universe_date=date),
        "",
        f"- Event table hash: `{event_table_hash}`",
        f"- Config hash: `{config.config_hash()}`",
        f"- Events: {len(events)} from {events['ticker'].nunique()} tickers, signals "
        f"{signals.min().date()} to {signals.max().date()}",
        f"- Calendar: {days[0].date()} to {days[-1].date()}; signals from {bound.date()} on are "
        f"left out because their {config.LABEL_WINDOW_DAYS}-day label window is not complete (D30)",
        "",
        "## Per fold",
        "",
        "| Fold | Scored signals | Training events | Fit | Validation | Test events |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    tests = []
    for fold in folds:
        split = split_fold(events, fold)
        tests.append((fold.name, len(split.test)))
        lines.append(f"| {fold.name} | {fold.score_start.date()} to {fold.test_end.date()} "
                     f"| {len(split.train)} | {len(split.fit)} | {len(split.validation)} "
                     f"| {len(split.test)} |")
    holdout = folds[-1]
    gap = int(((signals >= holdout.test_start) & (signals < holdout.score_start)).sum())
    lines += ["", f"- Holdout signals from {holdout.test_start.date()} to the day before "
                  f"{holdout.score_start.date()} are not scored (D28): {gap}"]
    thin = [name for name, n in tests if n < config.THRESHOLD_MIN_TRADES]
    if thin:
        lines.append(f"- **Too few:** {', '.join(thin)} ha{'s' if len(thin) == 1 else 've'} fewer "
                     f"than {config.THRESHOLD_MIN_TRADES} test events; raise it with the owner "
                     f"before the bake-off.")
    else:
        name, n = min(tests, key=lambda t: t[1])
        lines.append(f"- Every fold has at least {config.THRESHOLD_MIN_TRADES} test events "
                     f"(smallest: {name}, {n}).")
    lines += ["", "## Per year", "",
              "| Year | Events | Target | Stop | Timeout | Target share |",
              "| --- | --- | --- | --- | --- | --- |"]

    def row(label, rows):
        n = rows["outcome"].value_counts()
        return (f"| {label} | {len(rows)} | {int(n.get('target', 0))} | {int(n.get('stop', 0))} "
                f"| {int(n.get('timeout', 0))} | {rows['label'].mean() * 100:.1f}% |")

    for year, rows in events.groupby(signals.dt.year, sort=True):
        lines.append(row(year, rows))
    lines.append(row("Total", events))
    return "\n".join(lines) + "\n"


def write_event_counts(events: pd.DataFrame, event_table_hash: str, path: Path | None = None, *,
                       trading_days=None, universe_date: str | None = None, reader=None) -> Path:
    """Writes the counts report (default `REPORTS_DIR/event_counts.md`) with LF endings."""
    path = Path(path if path is not None else config.REPORTS_DIR / "event_counts.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_event_counts(events, event_table_hash, trading_days=trading_days,
                                        universe_date=universe_date, reader=reader),
                    encoding="utf-8", newline="\n")
    return path


# --- bake-off timing (Checkpoint 2B) ----------------------------------------------------

def render_timing(result, events: pd.DataFrame, folds: list, *, sample_cap: int,
                  untuned: tuple = ()) -> str:
    """Fit and prediction times from a short bake-off run, and what they imply for the full
    run over `folds`: an untuned pass, and the most tuning can take under the equal budget.
    Models named in `untuned` have no search space and are evaluated once per fold. Times
    are measured, so two runs differ; everything else is fixed."""
    run = sorted(set(result.runtimes["fold"]))
    full = [split_fold(events, f) for f in folds]
    full_predicted = sum(len(s.validation) + min(len(s.test), config.BAKEOFF_SAMPLE_CAP)
                         for s in full)
    full_fitted = sum(len(s.fit) + len(s.train) for s in full)
    lines = [
        "# Bake-off timing",
        "",
        f"Measured on {', '.join(run)} with at most {sample_cap} test events, every model "
        f"untuned. The full run predicts {full_predicted} validation and test events over "
        f"{len(folds)} folds and fits on {full_fitted} events (each fold fits twice).",
        "",
        "| Model | Fit (s) | Predict (s) | Total (s) | Events predicted | Seconds per event "
        "| Untuned full run (h) | Tuning, at most (h) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model, report in result.reports.items():
        rows = result.runtimes[result.runtimes["model"] == model]
        fit_s, predict_s = float(rows["fit_seconds"].sum()), float(rows["predict_seconds"].sum())
        total_s = float(rows["total_seconds"].sum())
        predicted = sum(r.n_validation + r.n_test for r in report.folds)
        fitted = sum(r.n_fit + r.n_train for r in report.folds)
        per_event = predict_s / predicted if predicted else float("nan")
        per_fit = fit_s / fitted if fitted else float("nan")
        untuned_hours = (per_event * full_predicted + per_fit * full_fitted) / 3600
        trial = [(per_fit * len(s.fit) + per_event * len(s.validation)) / 3600 for s in full]
        trials = 1 if model in untuned else config.TUNING_TRIALS
        tuning = sum(min(trials * t, config.TUNING_HOURS) for t in trial)
        lines.append(f"| {model} | {fit_s:.1f} | {predict_s:.1f} | {total_s:.1f} | {predicted} "
                     f"| {per_event:.4f} | {untuned_hours:.2f} | {tuning:.2f} |")
    lines += [
        "",
        f"- Tuning gives every model {config.TUNING_TRIALS} trials or {config.TUNING_HOURS} hours "
        "per fold, whichever ends first; one trial is one fit on the fit rows and one "
        "prediction of the validation slice. A model with nothing to tune is evaluated once.",
        "- Seconds per event is prediction time over validation and test events; fit time is "
        "scaled by the number of training events.",
    ]
    return "\n".join(lines) + "\n"


# --- tuning log (Task 2.12) -------------------------------------------------------------

def render_tuning_log(tuned: dict) -> str:
    """One row per contender and fold: trials, minutes, why tuning stopped, the best Brier
    score and the frozen parameters. `tuned` is model -> fold name -> TuningResult."""
    lines = [
        "# Tuning log",
        "",
        f"Every contender was tuned on each fold's validation slice with the same budget: "
        f"{config.TUNING_TRIALS} trials or {config.TUNING_HOURS} hours, whichever ended first. "
        "A contender with nothing to tune was evaluated once. The objective is the Brier score "
        "of the validation probabilities (lower is better); the harness then picks the "
        "threshold. The parameters below are frozen in `models/registry/frozen_params.json` "
        "before the holdout is scored.",
        "",
        "| Model | Fold | Trials | Minutes | Stopped by | Best Brier | Parameters |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model in sorted(tuned):
        folds = sorted(tuned[model], key=lambda f: (f == "holdout", f))
        for fold in folds:
            r = tuned[model][fold]
            shown = {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in sorted(r.best_params.items())}
            params = ", ".join(f"{k}={v}" for k, v in shown.items()) or "none"
            lines.append(f"| {model} | {fold} | {r.trials} | {r.seconds / 60:.1f} | "
                         f"{r.stopped_by} | {r.best_value:.4f} | {params} |")
    return "\n".join(lines) + "\n"
