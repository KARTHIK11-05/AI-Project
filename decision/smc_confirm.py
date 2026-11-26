"""The SMC/ICT confirmation delta (TRD 10 step 3, Task 3.2, D48).

`p_adj = p_cal + delta[status]`. For each status other than neutral, delta is the measured
out-of-sample difference in hit rate (share of events whose trade reached its target)
against neutral events, capped at `SMC_DELTA_CAP` either way. If the
`BOOTSTRAP_LEVEL` month-block interval of that difference includes zero, delta is 0 and the
status is shown but not scored. Neutral's delta is always 0.

The events measured are the champion's out-of-sample events in bake-off test folds 1-4,
never the holdout. SMC status is computed only for events that already exist (PRD section
3): this module takes event rows and rates them; it never looks for new ones.

    python -m decision.smc_confirm     # -> <name>/<version>/smc_delta.json and reports/smc_delta.md
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config
from data.db import get_ohlcv
from data.quality_checker import SURVIVORSHIP_NOTE
from features.smc_features import smc_status
from research.selection import paired_advantage

STATUSES = ("confirm", "neutral", "conflict")
DELTA_FILE = "smc_delta.json"


@dataclass(frozen=True)
class StatusEffect:
    """One status: events, hit rate, difference against neutral with its interval, and the
    delta used in scoring. Neutral has no difference or interval (None)."""
    status: str
    n: int
    hit_rate: float | None
    diff: float | None
    low: float | None
    high: float | None
    delta: float


@dataclass(frozen=True)
class SmcDelta:
    effects: tuple[StatusEffect, ...]          # in STATUSES order
    n_events: int

    def effect(self, status: str) -> StatusEffect:
        for e in self.effects:
            if e.status == status:
                return e
        raise ValueError(f"unknown SMC status {status!r}; expected one of {STATUSES}")

    @property
    def scored(self) -> bool:
        """True when any status moves the score; otherwise SMC is display-only."""
        return any(e.delta != 0 for e in self.effects)

    def adjust(self, p_cal: float, status: str) -> float:
        """p_adj = p_cal + delta[status], held inside [0, 1]."""
        return float(min(1.0, max(0.0, p_cal + self.effect(status).delta)))

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"effects": [asdict(e) for e in self.effects], "n_events": self.n_events}
        path.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        return path

    @classmethod
    def load(cls, path: Path) -> "SmcDelta":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        effects = tuple(StatusEffect(**e) for e in data["effects"])
        if tuple(e.status for e in effects) != STATUSES:
            raise ValueError(f"{path}: effects must be {STATUSES} in that order")
        return cls(effects=effects, n_events=int(data["n_events"]))


def event_statuses(events: pd.DataFrame, *, status_fn: Callable | None = None,
                   reader=None) -> pd.Series:
    """SMC status of each existing event (columns ticker, signal_date), indexed like
    `events`. `status_fn(ticker, date)` defaults to `smc_status` with each ticker's prices
    read once and cut at every event's date."""
    if events.empty:
        return pd.Series([], index=events.index, dtype=object)
    if status_fn is not None:
        out = [status_fn(t, pd.Timestamp(d)) for t, d in zip(events["ticker"], events["signal_date"])]
    else:
        read = reader or get_ohlcv
        out = pd.Series(index=events.index, dtype=object)
        for ticker, group in events.groupby("ticker", sort=True):
            last = pd.Timestamp(group["signal_date"].max()).date()
            ohlcv = read(ticker, None, last, last)
            for idx, day in group["signal_date"].items():
                out[idx] = smc_status(ticker, day, ohlcv=ohlcv.loc[:pd.Timestamp(day)])
        out = out.tolist()
    bad = sorted({s for s in out if s not in STATUSES})
    if bad:
        raise ValueError(f"unknown SMC status {bad}; expected one of {STATUSES}")
    return pd.Series(out, index=events.index, dtype=object)


def estimate_delta(label, status, signal_date) -> SmcDelta:
    """Hit rate per status and, for confirm and conflict, the paired month-block interval of
    the difference against neutral; delta is that difference capped at SMC_DELTA_CAP, or 0
    when the interval includes zero or either side has no event."""
    rows = pd.DataFrame({"r_multiple": np.asarray(label, dtype=float),
                         "smc_status": np.asarray(status, dtype=object),
                         "signal_date": pd.to_datetime(np.asarray(signal_date))})
    rows["event_id"] = np.arange(len(rows))
    neutral = rows[rows["smc_status"] == "neutral"]
    tail = (1 - config.BOOTSTRAP_LEVEL) / 2 * 100
    cap = config.SMC_DELTA_CAP
    effects = []
    for s in STATUSES:
        group = rows[rows["smc_status"] == s]
        rate = float(group["r_multiple"].mean()) if len(group) else None
        if s == "neutral":
            effects.append(StatusEffect(s, len(group), rate, None, None, None, 0.0))
            continue
        if group.empty or neutral.empty:
            effects.append(StatusEffect(s, len(group), rate, None, None, None, 0.0))
            continue
        diff, draws = paired_advantage(group, neutral)
        low = float(np.nanpercentile(draws, tail))
        high = float(np.nanpercentile(draws, 100 - tail))
        delta = 0.0 if low <= 0 <= high else float(np.clip(diff, -cap, cap))
        effects.append(StatusEffect(s, len(group), rate, float(diff), low, high, delta))
    return SmcDelta(effects=tuple(effects), n_events=len(rows))


def measure_smc_delta(events: pd.DataFrame, results: pd.DataFrame, *, model_name: str,
                      fold_names: list[str], status_fn: Callable | None = None,
                      reader=None) -> tuple[SmcDelta, pd.DataFrame]:
    """The delta on `model_name`'s out-of-sample events in `fold_names` (test folds 1-4;
    the holdout is refused). Returns it with the rated rows (event_id, ticker, signal_date,
    label, smc_status)."""
    if "holdout" in fold_names:
        raise ValueError("the SMC delta is measured on test folds 1-4 only; the holdout is "
                         "scored once and never fitted on")
    ids = results.loc[(results["model"] == model_name) & results["fold"].isin(fold_names),
                      "event_id"].unique()
    rows = events[events["event_id"].isin(ids)].sort_values(["signal_date", "event_id"])
    rows = rows[["event_id", "ticker", "signal_date", "label"]].reset_index(drop=True)
    rows["smc_status"] = event_statuses(rows, status_fn=status_fn, reader=reader)
    return estimate_delta(rows["label"], rows["smc_status"], rows["signal_date"]), rows


def _pct(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value * 100:+.1f}" if signed else f"{value * 100:.1f}%"


def render_smc_delta(delta: SmcDelta, *, event_table_hash: str, universe_date: str,
                     model_name: str = "xgb", version: str = "v1") -> str:
    """`reports/smc_delta.md`: counts, hit rates, differences, intervals and deltas."""
    level = config.BOOTSTRAP_LEVEL * 100
    lines = [
        "# SMC/ICT confirmation delta", "",
        f"- Events: {delta.n_events:,} out-of-sample events of `{model_name}` {version} in "
        "bake-off test folds 1-4 (the holdout is not used)",
        f"- Event-table hash: `{event_table_hash}`",
        f"- Config hash: `{config.config_hash()}`",
        f"- {SURVIVORSHIP_NOTE.format(universe_date=universe_date)}",
        f"- Hit rate is the share of events whose trade reached its target. The interval is "
        f"the central {level:.0f}% of {config.BOOTSTRAP_DRAWS:,} paired month-block draws "
        f"(seed {config.SEED}). Delta is the difference capped at "
        f"{config.SMC_DELTA_CAP * 100:g} points, or 0 when the interval includes zero.", "",
        f"| Status | Events | Hit rate | Difference vs neutral (points) | {level:.0f}% interval | Delta (points) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for e in delta.effects:
        interval = "-" if e.low is None else f"{e.low * 100:+.1f} to {e.high * 100:+.1f}"
        lines.append(f"| {e.status} | {e.n:,} | {_pct(e.hit_rate)} | {_pct(e.diff, True)} | "
                     f"{interval} | {e.delta * 100:+.1f} |")
    lines.append("")
    if delta.scored:
        moved = ", ".join(f"{e.status} {e.delta * 100:+.1f} points"
                          for e in delta.effects if e.delta != 0)
        lines.append(f"**SMC is scored:** {moved}.")
    else:
        lines.append("**SMC is display-only:** no status differs from neutral by more than "
                     "chance, so every delta is 0 and the status is shown on the card only.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Measures the delta for the champion and writes it beside the model and to
    reports/smc_delta.md."""
    from data.build_universe import read_universe
    from features.events import load_event_table
    from models import registry
    from research.bakeoff import load_results
    from data.db import use_research_lake
    use_research_lake()                 # research reads the frozen price snapshot (D81)
    from research.harness import make_folds

    champion = registry.read_champion()
    events, table_hash = load_event_table()
    results, meta = load_results(Path(config.REPORTS_DIR) / "bakeoff_results.parquet")
    if table_hash != champion.event_table_hash or meta["event_table_hash"] != table_hash:
        raise SystemExit("event table, bake-off results and champion disagree; rebuild first")
    names = [f.name for f in make_folds()]
    delta, _ = measure_smc_delta(events, results, model_name=champion.model_name, fold_names=names)
    delta.save(Path(config.REGISTRY_DIR) / champion.model_name / champion.version / DELTA_FILE)
    universe = read_universe()
    out = Path(config.REPORTS_DIR) / "smc_delta.md"
    out.write_text(render_smc_delta(delta, event_table_hash=table_hash,
                                    universe_date=str(universe["as_of"].iloc[0]),
                                    model_name=champion.model_name, version=champion.version),
                   encoding="utf-8", newline="\n")
    print(f"wrote {out}; SMC {'scored' if delta.scored else 'display-only'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
