"""The data quality gate: five checks per ticker, the quarantine table and a saved report.

Checks (TRD 6), each a separate quarantine reason:
1. `history`: at least `QC_MIN_ROWS` rows, and the last row no more than `QC_STALE_DAYS`
   calendar days before the run date (a stale file means a suspended or delisted stock).
2. `nulls`: no missing open, high, low, close or volume.
3. `gaps`: no more than `QC_MAX_GAP_DAYS` calendar days between consecutive rows.
4. `ohlc`: positive prices, high >= low, open and close inside the bar (allowing
   `QC_OHLC_TOLERANCE_PCT` for rounding in adjusted prices), volume >= 0.
5. `moves`: no close-to-close move larger than `QC_MAX_MOVE_PCT` (usually an unadjusted
   split or bonus).

A ticker that fails any check is quarantined with one row per failed check, and
`data/db.get_ohlcv` refuses it until a later run passes it; each run replaces the whole
quarantine list. Universe tickers with no lake file are listed in the report as missing.
The report is deterministic: the same lake and dates give the same bytes.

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

CHECKS = ["history", "nulls", "gaps", "ohlc", "moves"]

SURVIVORSHIP_NOTE = ("Universe as of {universe_date}; delisted companies excluded; "
                     "results are optimistic by an unknown amount.")


@dataclass
class QualityReport:
    asof: date
    universe_date: str
    checked: int = 0
    passed: int = 0
    quarantined: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    path: Path | None = None

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(CHECKS, 0)
        for failures in self.quarantined.values():
            for check, _ in failures:
                out[check] += 1
        return out


def check_ticker(df: pd.DataFrame, asof: date) -> list[tuple[str, str]]:
    """(check, detail) for every check the series fails, in CHECKS order."""
    failures: list[tuple[str, str]] = []
    cols = ["open", "high", "low", "close", "volume"]

    # 1. history
    problems = []
    if len(df) < config.QC_MIN_ROWS:
        problems.append(f"{len(df)} rows, need {config.QC_MIN_ROWS}")
    if len(df):
        last = df.index.max().date()
        stale = (asof - last).days
        if stale > config.QC_STALE_DAYS:
            problems.append(f"last row {last} is {stale} days before {asof}")
    if problems:
        failures.append(("history", "; ".join(problems)))

    # 2. nulls
    nulls = df[cols].isna()
    if nulls.any().any():
        first = nulls.any(axis=1).idxmax().date()
        failures.append(("nulls", f"{int(nulls.any(axis=1).sum())} rows with missing values, "
                                  f"first {first}"))

    # 3. gaps
    if len(df) > 1:
        gaps = df.index.to_series().diff().dt.days
        worst = gaps.max()
        if worst > config.QC_MAX_GAP_DAYS:
            at = gaps.idxmax().date()
            failures.append(("gaps", f"{int((gaps > config.QC_MAX_GAP_DAYS).sum())} gaps over "
                                     f"{config.QC_MAX_GAP_DAYS} days, longest {int(worst)} "
                                     f"days ending {at}"))

    # 4. ohlc
    tol = config.QC_OHLC_TOLERANCE_PCT / 100
    o, h, l, c, v = (df[k] for k in cols)
    bad = ((df[["open", "high", "low", "close"]] <= 0).any(axis=1)
           | (h < l)
           | (np.maximum(o, c) > h * (1 + tol))
           | (np.minimum(o, c) < l * (1 - tol))
           | (v < 0))
    if bad.any():
        failures.append(("ohlc", f"{int(bad.sum())} inconsistent bars, first "
                                 f"{bad.idxmax().date()}"))

    # 5. moves
    moves = c.pct_change(fill_method=None).abs() * 100
    big = moves > config.QC_MAX_MOVE_PCT
    if big.any():
        failures.append(("moves", f"{int(big.sum())} close-to-close moves over "
                                  f"{config.QC_MAX_MOVE_PCT:g}%, largest {moves.max():.0f}% "
                                  f"on {moves.idxmax().date()}"))
    return failures


def run_quality_gate(*, asof: date | None = None, lake_dir: Path | None = None,
                     store: StateStore | None = None, universe: pd.DataFrame | None = None,
                     report_path: Path | None = None) -> QualityReport:
    """Checks every ticker in the lake, replaces the quarantine list and writes the report."""
    from data.build_universe import read_universe

    asof = asof or date.today()
    store = store or StateStore()
    universe = read_universe() if universe is None else universe
    universe_date = str(universe["as_of"].iloc[0]) if len(universe) else "unknown"
    report = QualityReport(asof=asof, universe_date=universe_date)

    in_lake = lake_tickers(lake_dir)
    rows = []
    for ticker in in_lake:
        df = get_ohlcv(ticker, None, asof, asof, lake_dir=lake_dir, store=store,
                       allow_quarantined=True)
        failures = check_ticker(df, asof)
        report.checked += 1
        if failures:
            report.quarantined[ticker] = failures
            rows += [(ticker, check, detail, asof.isoformat()) for check, detail in failures]
        else:
            report.passed += 1
    store.replace_quarantine(rows)
    report.missing = sorted(set(universe["ticker"]) - set(in_lake))

    report.path = Path(report_path) if report_path else config.REPORTS_DIR / "data_quality.txt"
    report.path.parent.mkdir(parents=True, exist_ok=True)
    report.path.write_text(render(report), encoding="utf-8", newline="\n")
    return report


def render(report: QualityReport) -> str:
    lines = [
        "Data quality report",
        "===================",
        "",
        SURVIVORSHIP_NOTE.format(universe_date=report.universe_date),
        f"Checked on data up to {report.asof.isoformat()}.",
        f"Config hash {config.config_hash()}.",
        "",
        f"Tickers in the lake:   {report.checked}",
        f"Passed every check:    {report.passed}",
        f"Quarantined:           {len(report.quarantined)}",
        f"In universe, no data:  {len(report.missing)}",
        "",
        "Failures per check (a ticker can fail several):",
    ]
    for check, n in report.counts().items():
        lines.append(f"  {check:<8} {n}")
    lines += ["", "Quarantined tickers", "-------------------"]
    for ticker in sorted(report.quarantined):
        for check, detail in report.quarantined[ticker]:
            lines.append(f"{ticker:<20} {check:<8} {detail}")
    lines += ["", "In the universe but not in the lake (download failed)",
              "-----------------------------------------------------"]
    lines += report.missing or ["(none)"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    report = run_quality_gate()
    print(f"checked {report.checked}, passed {report.passed}, "
          f"quarantined {len(report.quarantined)}, missing {len(report.missing)}; "
          f"report at {report.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
