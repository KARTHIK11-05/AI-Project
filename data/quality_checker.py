"""The data quality gate: five checks per ticker, trims, the quarantine table and a report.

Checks (TRD 6):
1. `history`: at least `QC_MIN_ROWS` rows, and the last row no more than `QC_STALE_DAYS`
   calendar days before the run date (a stale file means a suspended or delisted stock).
2. `nulls`: a row with a missing open, high, low, close or volume.
3. `gaps`: more than `QC_MAX_GAP_DAYS` calendar days between consecutive rows.
4. `ohlc`: a non-positive price, high below low, open or close more than
   `QC_OHLC_TOLERANCE_PCT` outside the bar, or negative volume.
5. `moves`: a close-to-close move larger than `QC_MAX_MOVE_PCT` (usually an unadjusted
   split or bonus).

Checks 2-5 find bad days. A ticker with bad days is trimmed rather than thrown away (D24):
it is used only from the row after its last bad day, recorded in the `data_trims` table and
applied by `data/db.get_ohlcv`. Prices are never edited. Check 1 is then applied to what is
left, and a ticker that fails it is quarantined, so `get_ohlcv` refuses it. Each run replaces
both lists, so a ticker that is fixed upstream comes back on the next run. Universe tickers
with no lake file are listed in the report as missing. The report is deterministic.

Run `python -m data.quality_checker`.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import config
from core.state import StateStore
from data.db import get_ohlcv, lake_tickers

ROW_CHECKS = ["nulls", "gaps", "ohlc", "moves"]
CHECKS = ["history", *ROW_CHECKS]
COLUMNS = ["open", "high", "low", "close", "volume"]

SURVIVORSHIP_NOTE = ("Universe as of {universe_date}; delisted companies excluded; "
                     "results are optimistic by an unknown amount.")

Failure = tuple[str, str]          # (check, detail)


@dataclass
class Assessment:
    usable_from: date | None                       # first trusted date, if trimmed
    trims: list[Failure]                           # bad days found, per check
    quarantine: list[Failure]                      # why the ticker cannot be used at all


@dataclass
class QualityReport:
    asof: date
    universe_date: str
    checked: int = 0
    clean: int = 0
    trimmed: dict[str, tuple[date, list[Failure]]] = field(default_factory=dict)
    quarantined: dict[str, list[Failure]] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    bad_day_counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ROW_CHECKS, 0))
    path: Path | None = None


# -- per-ticker checks ------------------------------------------------------------------------
def _bad_rows(df: pd.DataFrame) -> dict[str, pd.Series]:
    """A boolean mask of bad rows for each of checks 2-5. A gap marks the row after it."""
    tol = config.QC_OHLC_TOLERANCE_PCT / 100
    o, h, l, c, v = (df[k] for k in COLUMNS)
    return {
        "nulls": df[COLUMNS].isna().any(axis=1),
        "gaps": df.index.to_series().diff().dt.days > config.QC_MAX_GAP_DAYS,
        "ohlc": ((df[["open", "high", "low", "close"]] <= 0).any(axis=1)
                 | (h < l)
                 | (np.maximum(o, c) > h * (1 + tol))
                 | (np.minimum(o, c) < l * (1 - tol))
                 | (v < 0)),
        "moves": c.pct_change(fill_method=None).abs() * 100 > config.QC_MAX_MOVE_PCT,
    }


def _describe(check: str, mask: pd.Series, df: pd.DataFrame) -> str:
    n, first, last = int(mask.sum()), mask.idxmax().date(), mask[mask].index.max().date()
    if check == "nulls":
        return f"{n} rows with missing values, first {first}, last {last}"
    if check == "gaps":
        gaps = df.index.to_series().diff().dt.days
        return (f"{n} gaps over {config.QC_MAX_GAP_DAYS} days, longest {int(gaps.max())} "
                f"days ending {gaps.idxmax().date()}, last ending {last}")
    if check == "ohlc":
        return f"{n} inconsistent bars, first {first}, last {last}"
    moves = df["close"].pct_change(fill_method=None).abs() * 100
    return (f"{n} close-to-close moves over {config.QC_MAX_MOVE_PCT:g}%, largest "
            f"{moves.max():.0f}% on {moves.idxmax().date()}, last {last}")


def _history_problems(df: pd.DataFrame, asof: date) -> list[str]:
    problems = []
    if len(df) < config.QC_MIN_ROWS:
        problems.append(f"{len(df)} rows, need {config.QC_MIN_ROWS}")
    if len(df):
        last = df.index.max().date()
        stale = (asof - last).days
        if stale > config.QC_STALE_DAYS:
            problems.append(f"last row {last} is {stale} days before {asof}")
    return problems


def check_ticker(df: pd.DataFrame, asof: date) -> list[Failure]:
    """Every check the whole series fails, in CHECKS order (diagnostic; no trimming)."""
    failures: list[Failure] = []
    problems = _history_problems(df, asof)
    if problems:
        failures.append(("history", "; ".join(problems)))
    for check, mask in _bad_rows(df).items():
        if mask.any():
            failures.append((check, _describe(check, mask, df)))
    return failures


def assess_ticker(df: pd.DataFrame, asof: date) -> Assessment:
    """Trims the series after its last bad day, then decides whether what is left is usable."""
    masks = _bad_rows(df)
    trims = [(check, _describe(check, mask, df)) for check, mask in masks.items() if mask.any()]
    if not trims:
        problems = _history_problems(df, asof)
        return Assessment(None, [], [("history", "; ".join(problems))] if problems else [])

    any_bad = np.logical_or.reduce([m.to_numpy() for m in masks.values()])
    last_bad = int(np.flatnonzero(any_bad)[-1])
    if last_bad + 1 >= len(df):
        return Assessment(None, trims, [("history", f"no rows after the last bad day "
                                                    f"{df.index[last_bad].date()}")])
    usable = df.index[last_bad + 1].date()
    problems = _history_problems(df.iloc[last_bad + 1:], asof)
    quarantine = []
    if problems:
        found = ", ".join(check for check, _ in trims)
        quarantine = [("history", f"after {found}, data is used from {usable}: "
                                  + "; ".join(problems))]
    return Assessment(usable, trims, quarantine)


# -- the gate ---------------------------------------------------------------------------------
def run_quality_gate(*, asof: date | None = None, lake_dir: Path | None = None,
                     store: StateStore | None = None, universe: pd.DataFrame | None = None,
                     report_path: Path | None = None) -> QualityReport:
    """Checks every ticker in the lake, replaces the trim and quarantine lists, writes the report."""
    from data.build_universe import read_universe

    asof = asof or date.today()
    store = store or StateStore()
    universe = read_universe() if universe is None else universe
    universe_date = str(universe["as_of"].iloc[0]) if len(universe) else "unknown"
    report = QualityReport(asof=asof, universe_date=universe_date)

    in_lake = lake_tickers(lake_dir)
    quarantine_rows, trim_rows = [], []
    for ticker in in_lake:
        df = get_ohlcv(ticker, None, asof, asof, lake_dir=lake_dir, store=store, raw=True)
        result = assess_ticker(df, asof)
        report.checked += 1
        for check, _ in result.trims:
            report.bad_day_counts[check] += 1
        if result.usable_from is not None:
            reasons = "; ".join(f"{c}: {d}" for c, d in result.trims)
            trim_rows.append((ticker, result.usable_from.isoformat(), reasons, asof.isoformat()))
        if result.quarantine:
            report.quarantined[ticker] = result.quarantine
            quarantine_rows += [(ticker, c, d, asof.isoformat()) for c, d in result.quarantine]
        elif result.usable_from is not None:
            report.trimmed[ticker] = (result.usable_from, result.trims)
        else:
            report.clean += 1
    store.replace_quarantine(quarantine_rows)
    store.replace_data_trims(trim_rows)
    report.missing = sorted(set(universe["ticker"]) - set(in_lake))

    report.path = Path(report_path) if report_path else config.REPORTS_DIR / "data_quality.txt"
    report.path.parent.mkdir(parents=True, exist_ok=True)
    report.path.write_text(render(report), encoding="utf-8", newline="\n")
    return report


def render(report: QualityReport) -> str:
    usable = report.clean + len(report.trimmed)
    lines = [
        "Data quality report",
        "===================",
        "",
        SURVIVORSHIP_NOTE.format(universe_date=report.universe_date),
        f"Checked on data up to {report.asof.isoformat()}.",
        f"Config hash {config.config_hash()}.",
        "",
        f"Tickers in the lake:          {report.checked}",
        f"Usable:                       {usable}",
        f"  clean, whole history:       {report.clean}",
        f"  used from a later date:     {len(report.trimmed)}",
        f"Quarantined:                  {len(report.quarantined)}",
        f"In universe, no data:         {len(report.missing)}",
        "",
        "Tickers with bad days, per check (a ticker can have several kinds):",
    ]
    for check, n in report.bad_day_counts.items():
        lines.append(f"  {check:<8} {n}")
    lines += ["", "Quarantined tickers", "-------------------"]
    for ticker in sorted(report.quarantined):
        for check, detail in report.quarantined[ticker]:
            lines.append(f"{ticker:<20} {check:<8} {detail}")
    lines += ["", "Used from a later date (bad days before it are skipped, D24)",
              "------------------------------------------------------------"]
    for ticker in sorted(report.trimmed):
        start, trims = report.trimmed[ticker]
        lines.append(f"{ticker:<20} from {start}  " + "; ".join(f"{c}: {d}" for c, d in trims))
    lines += ["", "In the universe but not in the lake (download failed)",
              "-----------------------------------------------------"]
    lines += report.missing or ["(none)"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    r = run_quality_gate()
    print(f"checked {r.checked}: clean {r.clean}, used from a later date {len(r.trimmed)}, "
          f"quarantined {len(r.quarantined)}, missing {len(r.missing)}; report at {r.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
