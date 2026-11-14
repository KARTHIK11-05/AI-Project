"""The fold runs (Task 2.12, D42): `python -m research.fold_runs`.

1. Tune every registered contender on every fold, the holdout fold included, with
   `research.tuning.tune` (validation slice only, the equal budget). Each finished tuning is
   saved at once to `reports/tuning_results.json` with the event-table, config and harness
   hashes, so a stopped run resumes where it stopped; a checkpoint made under other hashes
   is refused.
2. Freeze: write the best parameters per contender and fold to
   `models/registry/frozen_params.json` (once; a rerun must find the same parameters). The
   holdout is never scored here; Task 2.13 scores it with these parameters.
3. Score folds 1-4 with `run_bakeoff`, each contender built per fold with its frozen
   parameters, and write `reports/bakeoff_results.parquet`.
4. Native metrics: each classical contender's forecasts on the scored events, with that
   fold's parameters, to `reports/native_forecasts.parquet`.
5. The GARCH ablation, XGBoost with and without the GARCH feature on XGBoost's frozen
   parameters, to `reports/ablation_results.parquet`.
6. `reports/tuning_log.md`: trials, time, stopping reason, best Brier score and parameters
   per contender and fold.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

import config
from features.events import event_table_hash, load_event_table
from models import registry
from models.path_sim import PathContender
from research.bakeoff import BakeoffResult, PerFold, harness_hash, run_bakeoff, write_results
from research.harness import Fold, make_folds
from research.native_metrics import forecast_rows, garch_ablation
from research.report import render_tuning_log
from research.tuning import TuningResult, tune


def _builder(cls, reader):
    """cls(reader=reader, **params) for the tuner, without the closure's names clashing
    with a contender's own parameter names."""
    def build(**params):
        return cls(reader=reader, **params)
    return build


def _per_fold(cls, reader, params: dict):
    """build(fold) for `PerFold`: the contender with that fold's frozen parameters."""
    def build(fold):
        return cls(reader=reader, **params[fold.name])
    return build


def _hashes(events: pd.DataFrame) -> dict:
    return {"event_table_hash": event_table_hash(events), "config_hash": config.config_hash(),
            "harness_hash": harness_hash()}


def tune_all(events: pd.DataFrame, folds: list[Fold], names: list[str], *, reader=None,
             path: Path | None = None) -> dict:
    """model -> fold name -> TuningResult, resuming from the checkpoint at `path`."""
    path = Path(path if path is not None else config.REPORTS_DIR / "tuning_results.json")
    hashes = _hashes(events)
    done: dict = {}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if {k: saved.get(k) for k in hashes} != hashes:
            raise ValueError(f"the tuning checkpoint {path} was made under other event-table, "
                             f"config or harness hashes; move it away to start again")
        done = {m: {f: TuningResult.from_dict(r) for f, r in fs.items()}
                for m, fs in saved["results"].items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        for name in names:
            if fold.name in done.get(name, {}):
                continue
            cls = registry.contender_class(name)
            result = tune(_builder(cls, reader), cls.search_space, events, fold)
            done.setdefault(name, {})[fold.name] = result
            payload = {**hashes, "results": {m: {f: r.to_dict() for f, r in fs.items()}
                                             for m, fs in done.items()}}
            path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8", newline="\n")
            print(f"tuned {name} on {fold.name}: {result.trials} trials, "
                  f"{result.seconds / 60:.1f} min, Brier {result.best_value:.4f}", flush=True)
    return done


def _freeze(tuned: dict, hashes: dict, root: Path | None) -> dict:
    params = {m: {f: r.best_params for f, r in fs.items()} for m, fs in tuned.items()}
    try:
        frozen = registry.read_frozen_params(root=root)
    except registry.RegistryError:
        registry.write_frozen_params(params, root=root, **hashes)
        return params
    if frozen["params"] != params or {k: frozen[k] for k in hashes} != hashes:
        raise ValueError("tuning is already frozen with other parameters or hashes")
    return params


def run_folds(events: pd.DataFrame, *, reader=None, folds: list[Fold] | None = None,
              names: list[str] | None = None, registry_root: Path | None = None,
              sample_cap: int | None = None, scoring_asof=None) -> BakeoffResult:
    """Steps 1-6 of the module docstring; returns the fold 1-4 bake-off result."""
    folds = folds if folds is not None else make_folds(include_holdout=True, reader=reader)
    scored = [f for f in folds if f.name != "holdout"]
    names = sorted(registry.CONTENDERS) if names is None else names
    reports = Path(config.REPORTS_DIR)
    tuned = tune_all(events, folds, names, reader=reader, path=reports / "tuning_results.json")
    params = _freeze(tuned, _hashes(events), registry_root)

    def entry(name):
        cls = registry.contender_class(name)
        return PerFold(name, _per_fold(cls, reader, params[name]),
                       {f.name: params[name][f.name] for f in scored})

    result = run_bakeoff([entry(n) for n in names], events, scored, reader=reader,
                         sample_cap=sample_cap)
    write_results(result, reports / "bakeoff_results.parquet")

    sampled = events.set_index("event_id")
    native = []
    for name in names:
        cls = registry.contender_class(name)
        if not issubclass(cls, PathContender):
            continue
        for fold in scored:
            rows = sampled.loc[result.samples[fold.name]].reset_index()
            native.append(forecast_rows(cls(reader=reader, **params[name][fold.name]), rows,
                                        reader=reader, scoring_asof=scoring_asof)
                          .assign(fold=fold.name))
    if native:
        pd.concat(native, ignore_index=True).to_parquet(reports / "native_forecasts.parquet",
                                                        index=False)
    if "xgb" in names:
        ablation = garch_ablation(events, scored, reader=reader, sample_cap=sample_cap,
                                  params={f.name: params["xgb"][f.name] for f in scored})
        write_results(ablation, reports / "ablation_results.parquet")
    (reports / "tuning_log.md").write_text(render_tuning_log(tuned), encoding="utf-8",
                                           newline="\n")
    return result


def main(argv: list[str] | None = None) -> int:
    events, _ = load_event_table()
    run_folds(events)
    print("fold runs done: reports/bakeoff_results.parquet, reports/tuning_log.md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
