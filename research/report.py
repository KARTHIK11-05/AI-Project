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

import numpy as np
import pandas as pd

import config
from data.build_universe import read_universe
from data.db import get_ohlcv
from data.quality_checker import SURVIVORSHIP_NOTE
from research.harness import PerformanceReport, make_folds, performance_summary, split_fold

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


# --- the bake-off report (Task 2.14, TRD 9.4) ---------------------------------------------

CLOSE_NOTE = ("ARIMA, ETS and GARCH check both barriers on daily closes: simulated paths have "
              "no intraday highs, so their target hits are slightly understated.")
_TRADE_EXTRA = ["return_pct", "days_held", "entry_date", "exit_date", "outcome"]
_EMPTY_ROW = "| 0 | n/a | n/a | n/a | n/a | n/a | n/a |"


def _model_order(models) -> list:
    rank = {m: i for i, m in enumerate(config.SELECTION_COMPLEXITY)}
    return sorted(set(models), key=lambda m: (rank.get(m, len(rank)), m))


def _sorted(rows: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in ("model", "fold", "horizon", "signal_date", "event_id") if k in rows]
    return rows.sort_values(keys, kind="stable").reset_index(drop=True)


def _with_trade_fields(rows: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    trades = rows[rows["taken"].astype(bool)]
    extra = events.set_index("event_id")[_TRADE_EXTRA]
    missing = set(trades["event_id"]) - set(extra.index)
    if missing:
        raise ValueError(f"{len(missing)} traded events are not in the event table")
    return trades.join(extra, on="event_id")


def _summary_table(trades: pd.DataFrame, models: list, header: str, scope: str) -> list:
    top, rule = header.split("\n")
    lines = ["| Model " + top, "| --- " + rule]
    for m in models:
        rows = trades[trades["model"] == m]
        summary = performance_summary(rows) if len(rows) else None
        if summary is None or scope not in summary.index:
            lines.append(f"| {m} {_EMPTY_ROW}")
        else:
            lines.append(f"| {m} " + _summary_row(summary.loc[scope]))
    return lines


def _probability_lines(results: pd.DataFrame, models: list) -> list:
    from sklearn.metrics import average_precision_score
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    lines = ["| Model | Scored events | Base rate | PR-AUC | Brier score | Precision at threshold |",
             "| --- | --- | --- | --- | --- | --- |"]
    calib = ["| Model | " + " | ".join(f"{a:.1f}-{b:.1f}" for a, b in zip(edges, edges[1:])) + " |",
             "| --- |" + " --- |" * (len(edges) - 1)]
    for m in models:
        rows = results[results["model"] == m]
        y, p = rows["label"].to_numpy(dtype=float), rows["proba"].to_numpy(dtype=float)
        taken = rows[rows["taken"].astype(bool)]
        pr_auc = average_precision_score(y, p) if 0 < y.sum() < len(y) else float("nan")
        precision = taken["label"].mean() * 100 if len(taken) else float("nan")
        lines.append(f"| {m} | {len(rows)} | {y.mean() * 100:.1f}% | {_num(pr_auc, '.3f')} | "
                     f"{np.mean((p - y) ** 2):.4f} | {_num(precision, '.1f')}% |")
        cells = []
        for a, b in zip(edges, edges[1:]):
            inside = (p >= a) & ((p < b) if b < 1.0 else (p <= b))
            cells.append("-" if not inside.any() else
                         f"{p[inside].mean():.2f} / {y[inside].mean():.2f} ({int(inside.sum())})")
        calib.append(f"| {m} | " + " | ".join(cells) + " |")
    return lines + ["", "Calibration: mean predicted / observed target rate (events) per "
                    "probability band, over all scored test events.", ""] + calib


def _native_lines(native: pd.DataFrame | None, ablation: pd.DataFrame | None) -> list:
    from research.native_metrics import native_table
    from research.selection import paired_advantage
    lines = []
    if native is not None and len(native):
        lines += ["| Model | Horizon (days) | Forecasts | MAE | Random-walk MAE | MAE ratio | "
                  "QLIKE | Naive QLIKE |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in native_table(_sorted(native)).itertuples():
            lines.append(f"| {r.model} | {r.horizon} | {r.n} | {r.mae:.5f} | "
                         f"{r.mae_random_walk:.5f} | {r.mae_ratio:.3f} | {_num(r.qlike, '.3f')} | "
                         f"{_num(r.qlike_naive, '.3f')} |")
    else:
        lines.append("No native forecasts were saved.")
    if ablation is not None and len(ablation):
        ab = _sorted(ablation)
        with_g = ab[(ab["model"] == "xgb") & ab["taken"].astype(bool)]
        without = ab[(ab["model"] == "xgb_no_garch") & ab["taken"].astype(bool)]
        adv, draws = paired_advantage(with_g, without)
        tail = (1 - config.BOOTSTRAP_LEVEL) / 2 * 100
        low, high = np.nanpercentile(draws, tail), np.nanpercentile(draws, 100 - tail)
        lines += ["", "GARCH ablation (XGBoost with and without `garch_vol_20`, same parameters "
                  "and events):", "",
                  "| Variant | Trades | Expectancy (R) |", "| --- | --- | --- |",
                  f"| xgb | {len(with_g)} | {_num(with_g['r_multiple'].mean(), '+.3f')} |",
                  f"| xgb_no_garch | {len(without)} | {_num(without['r_multiple'].mean(), '+.3f')} |",
                  "",
                  f"Advantage of the GARCH feature: {adv:+.3f} R "
                  f"({config.BOOTSTRAP_LEVEL * 100:.0f}% interval {low:+.3f} to {high:+.3f})."]
    return lines


def _runtime_lines(models: list, runtimes: pd.DataFrame | None, tuning: dict | None):
    lines = ["| Model | Fit (s) | Predict (s) | Total, folds 1-4 (s) | Tuning (min) | Trials |",
             "| --- | --- | --- | --- | --- | --- |"]
    totals = {}
    for m in models:
        rt = runtimes[runtimes["model"] == m] if runtimes is not None else pd.DataFrame()
        fit_s = float(rt["fit_seconds"].sum()) if len(rt) else float("nan")
        pred_s = float(rt["predict_seconds"].sum()) if len(rt) else float("nan")
        total = float(rt["total_seconds"].sum()) if len(rt) else float("nan")
        if not np.isnan(total):
            totals[m] = total
        tuned = (tuning or {}).get(m, {})
        minutes = sum(r.seconds for r in tuned.values()) / 60 if tuned else float("nan")
        trials = sum(r.trials for r in tuned.values()) if tuned else 0
        lines.append(f"| {m} | {_num(fit_s, '.1f')} | {_num(pred_s, '.1f')} | "
                     f"{_num(total, '.1f')} | {_num(minutes, '.1f')} | {trials} |")
    return lines, totals


def _recommendation_lines(selection) -> list:
    lines = [f"**Recommended champion: {selection.champion}**", "",
             f"Incumbent: {selection.incumbent}. A challenger replaces it only if the "
             f"{config.BOOTSTRAP_LEVEL * 100:.0f}% interval of its expectancy advantage excludes "
             f"zero, it is worse in at most {config.SELECTION_MAX_WORSE_REGIMES} regime(s), and "
             "the advantage holds on the holdout; ties go to the simpler, then faster, model.", "",
             "| Challenger | Advantage (R) | Interval | Worse regimes | Holdout advantage (R) "
             "| Passes | Why not |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for m in _model_order(selection.verdicts):
        v = selection.verdicts[m]
        hold = "n/a" if v.holdout_advantage is None else f"{v.holdout_advantage:+.3f}"
        lines.append(f"| {m} | {v.advantage:+.3f} | {v.ci_low:+.3f} to {v.ci_high:+.3f} | "
                     f"{', '.join(v.worse_regimes) or 'none'} | {hold} | "
                     f"{'yes' if v.passes else 'no'} | {'; '.join(v.reasons) or '-'} |")
    lines.append("")
    if selection.tied:
        lines.append(f"Passing challengers not clearly beaten by another: "
                     f"{', '.join(selection.tied)}.")
    if selection.baseline_verdict is not None:
        b = selection.baseline_verdict
        verdict = "a clear advantage" if selection.beats_baseline else "not a clear advantage"
        lines.append(f"Against the rule baseline, {selection.champion} gains {b.advantage:+.3f} R "
                     f"({b.ci_low:+.3f} to {b.ci_high:+.3f}): {verdict}.")
    return lines + ["", "Findings:", ""] + [f"- {f}" for f in selection.findings or ["None."]]


def render_bakeoff(results: pd.DataFrame, events: pd.DataFrame, *, folds: list,
                   holdout: pd.DataFrame | None = None, runtimes: pd.DataFrame | None = None,
                   native: pd.DataFrame | None = None, ablation: pd.DataFrame | None = None,
                   tuning: dict | None = None, selection_commit: str,
                   universe_date: str | None = None, meta: dict | None = None) -> str:
    """The bake-off report in the TRD section 9.4 layout, from saved results only."""
    from features.events import event_table_hash
    from research.selection import select_champion

    date = universe_date if universe_date is not None else _universe_date()
    events = events.sort_values(["signal_date", "ticker"], kind="stable").reset_index(drop=True)
    results = _sorted(results)
    holdout = None if holdout is None or holdout.empty else _sorted(holdout)
    runtimes = None if runtimes is None else runtimes.sort_values(["model", "fold"])
    models = _model_order(results["model"])
    meta = meta or {"event_table_hash": event_table_hash(events),
                    "config_hash": config.config_hash()}
    header = _HEADER.format(level=config.BOOTSTRAP_LEVEL * 100)
    trades = _with_trade_fields(results, events)
    lines = ["# Bake-off report", "", SURVIVORSHIP_NOTE.format(universe_date=date), "",
             "## 1. Setup", "",
             f"- Event table hash: `{meta['event_table_hash']}`",
             f"- Config hash: `{meta['config_hash']}`"]
    if meta.get("harness_hash"):
        lines.append(f"- Harness hash: `{meta['harness_hash']}`")
    lines += [
        f"- Selection rule (PRD section 4) fixed in `research/selection.py` at commit "
        f"`{selection_commit}`, before any result existed.",
        f"- Every model answers the same question on the same events: will the setup reach its "
        f"target before its stop within {config.LABEL_WINDOW_DAYS} trading days? Costs "
        f"{config.COST_PER_SIDE_PCT:.2f}% per side; tuning {config.TUNING_TRIALS} trials or "
        f"{config.TUNING_HOURS} hours per model per fold, on validation slices only.", "",
        "| Fold | Training events | Test events | Scored events | Tests |",
        "| --- | --- | --- | --- | --- |"]
    for f in folds:
        if f.name == "holdout":
            continue
        split = split_fold(events, f)
        scored = results.loc[results["fold"] == f.name, "event_id"].nunique()
        lines.append(f"| {f.name} | {len(split.train)} | {len(split.test)} | {scored} | "
                     f"{f.score_start.date()} to {f.test_end.date()} |")
    lines += ["", "## 2. Overall", "", f"- {CLOSE_NOTE}",
              "- Each model trades the events at or above its own threshold, chosen on the "
              "validation slice; a win is a trade with R above zero.", ""]
    lines += _summary_table(trades, models, header, "overall")
    lines += ["", "## 3. Per regime", ""]
    for regime, _ in config.REGIMES:
        if regime in set(results["regime"]):
            lines += [f"### {regime}", ""]
            lines += _summary_table(trades[trades["regime"] == regime], models, header, regime)
            lines.append("")
    lines += ["## 4. Probability quality", ""] + _probability_lines(results, models)
    lines += ["", "## 5. Native forecasting metrics", "", f"- {CLOSE_NOTE}",
              "- MAE ratio below 1 beats a random walk that forecasts no change; QLIKE is zero "
              "for a perfect variance forecast and is shown beside a naive trailing-variance "
              "forecast.", ""]
    lines += _native_lines(native, ablation)
    runtime, totals = _runtime_lines(models, runtimes, tuning)
    lines += ["", "## 6. Runtime", ""] + runtime
    lines += ["", "## 7. Holdout", ""]
    if holdout is None:
        lines.append("The holdout has not been scored yet.")
    else:
        lines += ["Scored once, with the parameters frozen before it was touched "
                  "(`reports/holdout_run_log.md`).", ""]
        lines += _summary_table(_with_trade_fields(holdout, events), models, header, "overall")
    selection = select_champion(results, holdout, runtimes=totals)
    lines += ["", "## 8. Recommendation", ""] + _recommendation_lines(selection)
    return "\n".join(lines).rstrip("\n") + "\n"


def write_bakeoff_report(path: Path | None = None, *, reports_dir: Path | None = None,
                         events: pd.DataFrame | None = None, folds: list | None = None,
                         selection_commit: str, universe_date: str | None = None,
                         reader=None) -> Path:
    """Builds `reports/bakeoff.md` from the saved files only: bakeoff_results.parquet (and
    its metadata), holdout_results.parquet, native_forecasts.parquet,
    ablation_results.parquet and tuning_results.json, whichever exist."""
    import json
    from features.events import load_event_table
    from research.bakeoff import load_results
    from research.tuning import TuningResult

    reports = Path(reports_dir if reports_dir is not None else config.REPORTS_DIR)
    results, meta = load_results(reports / "bakeoff_results.parquet")
    holdout = (load_results(reports / "holdout_results.parquet")[0]
               if (reports / "holdout_results.parquet").exists() else None)
    native = (pd.read_parquet(reports / "native_forecasts.parquet")
              if (reports / "native_forecasts.parquet").exists() else None)
    ablation = (load_results(reports / "ablation_results.parquet")[0]
                if (reports / "ablation_results.parquet").exists() else None)
    tuning = None
    if (reports / "tuning_results.json").exists():
        saved = json.loads((reports / "tuning_results.json").read_text(encoding="utf-8"))
        tuning = {m: {f: TuningResult.from_dict(r) for f, r in fs.items()}
                  for m, fs in saved["results"].items()}
    events = events if events is not None else load_event_table()[0]
    folds = folds if folds is not None else make_folds(include_holdout=True, reader=reader)
    text = render_bakeoff(results, events, folds=folds, holdout=holdout, runtimes=meta["runtimes"],
                          native=native, ablation=ablation, tuning=tuning,
                          selection_commit=selection_commit, universe_date=universe_date,
                          meta=meta)
    path = Path(path if path is not None else reports / "bakeoff.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


# --- calibration report (Task 3.1, D47) ---------------------------------------------------

def _bucket_lines(table: pd.DataFrame) -> list:
    lines = ["| Bucket | Events | Mean calibrated | Realised | Gap (points) | Check |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in table.itertuples(index=False):
        check = "**off**" if row.off else ("within" if row.checked else "too few to check")
        lines.append(f"| {row.bucket} | {row.n} | {row.mean_predicted * 100:.1f}% | "
                     f"{row.realised * 100:.1f}% | {row.gap_points:+.1f} | {check} |")
    return lines


def _map_segments(calibration) -> list:
    """The isotonic map as flat steps: raw range -> calibrated value."""
    lines = ["| Raw probability | Calibrated |", "| --- | --- |"]
    x, y = calibration.x, calibration.y
    start = 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] != y[start]:
            lines.append(f"| {x[start]:.3f} to {x[i - 1]:.3f} | {y[start] * 100:.1f}% |")
            start = i
    return lines


def render_calibration(calibration, *, champion, forward: pd.DataFrame,
                       holdout: pd.DataFrame, universe_date: str | None = None) -> str:
    """`reports/calibration.md`. `forward` holds folds 2-4 calibrated by maps fitted on the
    folds before each; `holdout` holds raw holdout probabilities, calibrated here with the
    final map, which never saw them. Both need `proba` and `label`."""
    from models.calibration import bucket_table
    tol = config.CALIBRATION_TOLERANCE_PCT
    fwd = bucket_table(forward["proba"], forward["label"])
    hold = bucket_table(calibration.transform(holdout["proba"]), holdout["label"])
    off = [f"{name} {row.bucket} ({row.gap_points:+.1f})"
           for name, table in (("forward check", fwd), ("holdout", hold))
           for row in table.itertuples(index=False) if row.off]
    lines = [
        "# Probability calibration", "",
        f"- Champion: `{champion.model_name}` {champion.version}, trained through "
        f"{champion.trained_through}",
        f"- Event-table hash: `{champion.event_table_hash}`",
        f"- Config hash: `{config.config_hash()}`",
        f"- {SURVIVORSHIP_NOTE.format(universe_date=universe_date or _universe_date())}",
        f"- Map: isotonic, fitted on {calibration.n:,} out-of-sample predictions from the "
        "bake-off's test folds 1-4; the holdout is never fitted on. Every step rests on at "
        f"least {config.CALIBRATION_MIN_STEP} events.",
        f"- Buckets are {config.CALIBRATION_BUCKETS} equal-width bands of the calibrated "
        f"probability. A bucket with at least {config.CALIBRATION_MIN_TRADES} events is "
        f"checked and must sit within {tol:g} points of its realised target rate.", "",
        "## 1. The map", "",
        "Raw scores in each range all get the same calibrated probability.", "",
        *_map_segments(calibration), "",
        "## 2. Forward check", "",
        "Folds 2-4, each calibrated by a map fitted only on the folds before it.", "",
        *_bucket_lines(fwd), "",
        "## 3. Holdout", "",
        f"{len(holdout):,} holdout events, calibrated with the final map.", "",
        *_bucket_lines(hold), "",
        "## 4. Verdict", "",
        f"Checked buckets more than {tol:g} points from their realised rate: {len(off)}",
    ]
    lines += [""] + [f"- {item}" for item in off] if off else \
        ["", f"Every checked bucket is within {tol:g} points."]
    return "\n".join(lines) + "\n"


def plot_calibration(calibration, forward: pd.DataFrame, holdout: pd.DataFrame,
                     path: Path) -> Path:
    """`reports/calibration.png`: the map, and predicted against realised per bucket for the
    forward check and the holdout, with the tolerance band. Same inputs, same bytes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from models.calibration import bucket_table

    tol = config.CALIBRATION_TOLERANCE_PCT / 100
    fig = Figure(figsize=(11, 4.8), dpi=100)
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    xs = np.r_[0.0, calibration.x, 1.0]
    left.plot(xs, calibration.transform(xs), drawstyle="default", color="#1f5fa8", lw=2,
              label="isotonic map")
    left.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="no change")
    left.set(xlim=(0, 1), ylim=(0, 1), xlabel="raw model probability",
             ylabel="calibrated probability", title="Calibration map")
    left.legend(loc="upper left", fontsize=8)

    right.fill_between([0, 1], [-tol, 1 - tol], [tol, 1 + tol], color="#dddddd",
                       label=f"within {tol * 100:g} points")
    right.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--")
    series = (("forward check (folds 2-4)", bucket_table(forward["proba"], forward["label"]),
               "#1f5fa8", "o"),
              ("holdout", bucket_table(calibration.transform(holdout["proba"]),
                                       holdout["label"]), "#c0392b", "s"))
    for name, table, colour, marker in series:
        right.plot(table["mean_predicted"], table["realised"], marker=marker, color=colour,
                   lw=1, label=name)
        for row in table.itertuples(index=False):
            right.annotate(str(row.n), (row.mean_predicted, row.realised), fontsize=7,
                           xytext=(4, 4), textcoords="offset points", color=colour)
    right.set(xlim=(0, 1), ylim=(0, 1), xlabel="mean calibrated probability in bucket",
              ylabel="realised target rate", title="Predicted against realised (n per point)")
    right.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", metadata={"Software": None})
    return path
