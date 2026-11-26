"""The bake-off runner (TRD 9, 9.3, D31; Task 2.3).

Every contender goes through `research.harness.run_backtest` on the same folds and the same
events, with no branch on which model it is. Each fold's test events are sampled once
(`sample_test_events`: at most BAKEOFF_SAMPLE_CAP, stratified by calendar month, seeded with
SEED) and every model is scored on that sample. Only the fold's own unsampled test rows are
left out of its run, so they still train the later folds.

The results, one row per (model, fold, scored event), go to
`reports/bakeoff_results.parquet` with the event-table, config and harness hashes and the
runtimes in its metadata, so the report tables can be rebuilt without refitting.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config
from features.events import event_table_hash, load_event_table
from models.base import SetupModel
from models.registry import CONTENDERS, contender_class
from research.harness import (Fold, PerformanceReport, make_folds, performance_summary,
                              run_backtest, split_fold)
from research.report import render_timing

RESULT_COLUMNS = ("event_id", "model", "fold", "regime", "signal_date", "proba", "threshold",
                  "taken", "label", "r_multiple")
RUNTIME_COLUMNS = ["model", "fold", "fit_seconds", "predict_seconds", "total_seconds"]
HASHED_SOURCES = ("research/harness.py", "core/trade_rule.py")
_ROOT = Path(__file__).resolve().parents[1]
_META = {"event_table_hash": b"event_table_hash", "config_hash": b"config_hash",
         "harness_hash": b"harness_hash", "runtimes": b"runtimes"}


@dataclass(frozen=True)
class BakeoffResult:
    results: pd.DataFrame                    # RESULT_COLUMNS, model by model, fold by fold
    reports: dict[str, PerformanceReport]    # per model, all folds combined
    runtimes: pd.DataFrame                   # RUNTIME_COLUMNS
    samples: dict[str, list[str]]            # fold name -> sorted scored event_ids
    event_table_hash: str
    params: dict = field(default_factory=dict)   # model -> fold name -> parameters used


@dataclass(frozen=True)
class PerFold:
    """A model built afresh for each fold, e.g. with that fold's tuned parameters.
    `params` (fold name -> parameters) is recorded in the result; `build(fold)` must
    return a model named `name`."""
    name: str
    build: Callable[[Fold], SetupModel]
    params: dict = field(default_factory=dict)


def harness_hash() -> str:
    """SHA-256 of the harness and trade-rule sources (line endings normalised): results
    made under a different harness are detectable."""
    digest = hashlib.sha256()
    for rel in HASHED_SOURCES:
        digest.update(rel.encode())
        digest.update((_ROOT / rel).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def sample_test_events(test: pd.DataFrame, cap: int | None = None,
                       seed: int | None = None) -> pd.DataFrame:
    """At most `cap` rows of `test`, stratified by calendar month of the signal date.

    Each month gets its proportional share, rounded down, and the rows left over go to the
    months with the largest remainders (the earlier month on a tie). Rows are drawn within
    each month with `numpy.random.default_rng(seed)`, visiting months and rows in date and
    event_id order, so the draw does not depend on the input's row order. The result keeps
    the caller's row order."""
    cap = config.BAKEOFF_SAMPLE_CAP if cap is None else cap
    if len(test) <= cap:
        return test
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    ordered = test.sort_values(["signal_date", "event_id"], kind="stable")
    month = ordered["signal_date"].dt.to_period("M")
    counts = month.value_counts().sort_index()
    quota = counts * cap / len(ordered)
    take = np.floor(quota).astype(int)
    leftover = cap - int(take.sum())
    take[(quota - take).sort_values(ascending=False, kind="stable").index[:leftover]] += 1
    picked = []
    for m, n in take.items():
        picked.extend(rng.choice(ordered.index[(month == m).to_numpy()], size=int(n), replace=False))
    return test[test.index.isin(picked)]


class _Timed:
    """Wraps a model to time its fit and predict calls; otherwise passes everything on."""

    def __init__(self, model: SetupModel):
        self.model, self.name = model, model.name
        self.fit_seconds = self.predict_seconds = 0.0

    def fit(self, events, asof):
        start = time.perf_counter()
        try:
            return self.model.fit(events, asof)
        finally:
            self.fit_seconds += time.perf_counter() - start

    def predict_proba(self, events):
        start = time.perf_counter()
        try:
            return self.model.predict_proba(events)
        finally:
            self.predict_seconds += time.perf_counter() - start

    def save(self, path):
        return self.model.save(path)

    @classmethod
    def load(cls, path):
        raise NotImplementedError("load the wrapped model's class instead")


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    full = [f for f in frames if len(f)]
    if not full:
        return frames[0].iloc[0:0]
    return pd.concat(full, ignore_index=True)


def run_bakeoff(models: list[SetupModel | PerFold], events: pd.DataFrame,
                folds: list[Fold] | None = None, *, reader=None,
                sample_cap: int | None = None) -> BakeoffResult:
    """Runs every model through `run_backtest` on the same folds and sampled test events.
    A `PerFold` entry is built afresh for each fold."""
    if not models:
        raise ValueError("run_bakeoff needs at least one model")
    names = [m.name for m in models]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise ValueError(f"model names must be unique; repeated: {duplicated}")
    folds = make_folds(reader=reader) if folds is None else folds
    digest = event_table_hash(events)
    truth = events.set_index("event_id")[["label", "r_multiple"]]
    per_model = {n: [] for n in names}
    used = {n: {} for n in names}
    runtimes, samples = [], {}
    for fold in folds:
        test = split_fold(events, fold).test
        sample = sample_test_events(test, sample_cap)
        samples[fold.name] = sorted(sample["event_id"])
        fold_events = events.drop(index=test.index.difference(sample.index))
        for entry in models:
            model = entry.build(fold) if isinstance(entry, PerFold) else entry
            if model.name != entry.name:
                raise ValueError(f"{entry.name}: the model built for {fold.name} is named "
                                 f"{model.name!r}")
            used[entry.name][fold.name] = (dict(entry.params.get(fold.name, {}))
                                           if isinstance(entry, PerFold) else {})
            timed = _Timed(model)
            start = time.perf_counter()
            report = run_backtest(timed, fold_events, [fold], reader=reader)
            total = time.perf_counter() - start
            per_model[model.name].append(report)
            runtimes.append([model.name, fold.name, timed.fit_seconds, timed.predict_seconds, total])
    reports, rows = {}, []
    for name, parts in per_model.items():
        trades = _concat([p.trades for p in parts])
        reports[name] = PerformanceReport(
            model_name=name,
            folds=[r for p in parts for r in p.folds],
            predictions=_concat([p.predictions for p in parts]),
            trades=trades,
            summary=performance_summary(trades),
            event_table_hash=digest,
            config_hash=config.config_hash(),
        )
        for part in parts:
            threshold = part.folds[0].threshold
            test = part.predictions[part.predictions["slice"] == "test"]
            rows.append(pd.DataFrame({
                "event_id": test["event_id"].to_numpy(),
                "model": name,
                "fold": test["fold"].to_numpy(),
                "regime": test["regime"].to_numpy(),
                "signal_date": pd.to_datetime(test["signal_date"]).to_numpy(),
                "proba": test["proba"].astype("float64").to_numpy(),
                "threshold": float(threshold),
                "taken": test["taken"].astype(bool).to_numpy(),
                "label": truth.loc[test["event_id"], "label"].astype("int64").to_numpy(),
                "r_multiple": truth.loc[test["event_id"], "r_multiple"].astype("float64").to_numpy(),
            }))
    results = _concat(rows)[list(RESULT_COLUMNS)]
    return BakeoffResult(results=results, reports=reports,
                         runtimes=pd.DataFrame(runtimes, columns=RUNTIME_COLUMNS),
                         samples=samples, event_table_hash=digest, params=used)


def write_results(result: BakeoffResult, path: Path | None = None) -> Path:
    """Writes `reports/bakeoff_results.parquet` (or `path`) with the hashes and runtimes."""
    path = Path(path if path is not None else config.REPORTS_DIR / "bakeoff_results.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(result.results.reset_index(drop=True), preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta.update({
        _META["event_table_hash"]: result.event_table_hash.encode(),
        _META["config_hash"]: config.config_hash().encode(),
        _META["harness_hash"]: harness_hash().encode(),
        _META["runtimes"]: result.runtimes.to_json(orient="split", index=False).encode(),
    })
    pq.write_table(table.replace_schema_metadata(meta), path)
    return path


def load_results(path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """The results frame and its metadata: event_table_hash, config_hash, harness_hash and
    runtimes (a DataFrame)."""
    path = Path(path if path is not None else config.REPORTS_DIR / "bakeoff_results.parquet")
    table = pq.read_table(path)
    raw = table.schema.metadata or {}
    meta = {k: raw[v].decode() for k, v in _META.items() if k != "runtimes"}
    meta["runtimes"] = pd.read_json(io.StringIO(raw[_META["runtimes"]].decode()), orient="split")
    return table.to_pandas()[list(RESULT_COLUMNS)], meta


def main(argv: list[str] | None = None) -> int:
    """`python -m research.bakeoff timing [--sample N] [--fold NAME]`: every registered
    contender, untuned, through one fold on a small test sample; writes
    `reports/bakeoff_timing.md` (Checkpoint 2B)."""
    parser = argparse.ArgumentParser(prog="python -m research.bakeoff")
    sub = parser.add_subparsers(dest="command", required=True)
    timing = sub.add_parser("timing", help="time every contender on one fold")
    timing.add_argument("--sample", type=int, default=500)
    timing.add_argument("--fold", default="fold1")
    args = parser.parse_args(argv)
    from data.db import use_research_lake
    use_research_lake()                 # research reads the frozen price snapshot (D81)
    events, _ = load_event_table()
    folds = make_folds()
    chosen = [f for f in folds if f.name == args.fold]
    if not chosen:
        parser.error(f"no fold named {args.fold!r}")
    models = [contender_class(name)() for name in sorted(CONTENDERS)]
    result = run_bakeoff(models, events, chosen, sample_cap=args.sample)
    path = config.REPORTS_DIR / "bakeoff_timing.md"
    untuned = tuple(m.name for m in models if m.search_space is None)
    path.write_text(render_timing(result, events, folds, sample_cap=args.sample,
                                  untuned=untuned),
                    encoding="utf-8", newline="\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
