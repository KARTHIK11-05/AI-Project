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

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

import config
from features.events import event_table_hash, load_event_table
from models import registry
from models.calibration import CALIBRATION_FILE, Calibration, fit_calibration
from models.path_sim import PathContender
from research.bakeoff import BakeoffResult, PerFold, harness_hash, run_bakeoff, write_results
from research.harness import Fold, _fit, make_folds, split_fold
from research.native_metrics import forecast_rows, garch_ablation
from research.report import (plot_calibration, render_calibration, render_tuning_log,
                             write_bakeoff_report)
from research.selection import Selection, select_champion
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


def rebind(events: pd.DataFrame, *, decision_id: str, registry_root: Path | None = None,
           path: Path | None = None) -> dict:
    """Moves the finished tuning and the frozen parameters, unchanged, to a rebuilt event table
    (D81): the checkpoint and `frozen_params.json` take the new hashes and keep the old ones
    under `rebound` with the decision id. Nothing is retuned; the holdout still needs its own
    decision id to run again. Returns the new hashes."""
    path = Path(path if path is not None else config.REPORTS_DIR / "tuning_results.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    frozen = registry.read_frozen_params(root=registry_root)
    best = {m: {f: r["best_params"] for f, r in fs.items()} for m, fs in saved["results"].items()}
    if best != frozen["params"]:
        raise ValueError("the tuning checkpoint and the frozen parameters disagree; not rebinding")
    hashes = _hashes(events)
    registry.rebind_frozen_params(decision_id=decision_id, root=registry_root, **hashes)
    history = list(saved.get("rebound", []))
    history.append({"decision_id": decision_id, **{k: saved[k] for k in hashes}})
    path.write_text(json.dumps({**saved, **hashes, "rebound": history}, indent=2, sort_keys=True)
                    + "\n", encoding="utf-8", newline="\n")
    return hashes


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


def record_champion(events: pd.DataFrame, selection: Selection, *, reader=None,
                    fold: Fold | None = None, registry_root: Path | None = None) -> registry.Champion:
    """Refits the selected champion on the holdout fold's training rows (2011-2024, purged),
    as of the day before HOLDOUT_START, with its frozen holdout-fold parameters; saves it as
    a new registry version and names it in `champion.json`. Calibration, threshold and
    quadrant medians stay empty until Phase 3."""
    fold = fold if fold is not None else make_folds(include_holdout=True, reader=reader)[-1]
    frozen = registry.read_frozen_params(root=registry_root)
    name = selection.champion
    model = registry.contender_class(name)(reader=reader, **frozen["params"][name]["holdout"])
    asof = fold.test_start - pd.Timedelta(days=1)
    _fit(model, split_fold(events, fold).train, asof)
    version = registry.save_model(model, root=registry_root)
    champion = registry.Champion(
        model_name=name, version=version, model_path=f"{name}/{version}/{registry.MODEL_FILE}",
        calibration_path=None, threshold=None, quadrant_medians=None,
        trained_through=asof.date().isoformat(), event_table_hash=event_table_hash(events))
    registry.write_champion(champion, root=registry_root)
    return champion


def calibrate_champion(results: pd.DataFrame, meta: dict, *, fold_names: list[str] | None = None,
                       reader=None, registry_root: Path | None = None
                       ) -> tuple[registry.Champion, Calibration]:
    """Fits the champion's isotonic map on its out-of-sample predictions in the bake-off's
    test folds (`fold_names`, folds 1-4 by default; never the holdout), saves it beside the
    model as `<name>/<version>/calibration.json` and records that path in `champion.json`
    (TRD 10 step 2, D47). `meta` is the results file's metadata; its event-table hash must
    be the champion's."""
    champion = registry.read_champion(root=registry_root)
    if meta.get("event_table_hash") != champion.event_table_hash:
        raise ValueError("the bake-off results come from a different event table than the "
                         "champion; rerun the fold runs or the champion refit")
    if fold_names is None:
        fold_names = [f.name for f in make_folds(reader=reader)]
    if "holdout" in fold_names:
        raise ValueError("calibration is fitted on test folds 1-4 only; the holdout is "
                         "scored once and never fitted on")
    rows = results[(results["model"] == champion.model_name) & results["fold"].isin(fold_names)]
    if rows.empty:
        raise ValueError(f"no out-of-sample predictions for {champion.model_name} in {fold_names}")
    calibration = fit_calibration(rows["proba"], rows["label"])
    rel = f"{champion.model_name}/{champion.version}/{CALIBRATION_FILE}"
    calibration.save((registry_root or Path(config.REGISTRY_DIR)) / rel)
    champion = dataclasses.replace(champion, calibration_path=rel)
    registry.write_champion(champion, root=registry_root)
    return champion, calibration


def forward_calibration(rows: pd.DataFrame, fold_names: list[str]) -> pd.DataFrame:
    """The calibration check that never scores a map on what it was fitted on: each fold
    after the first is calibrated by a map fitted on the folds before it. Returns fold,
    event_id, raw, proba (calibrated) and label, in fold order."""
    parts = []
    for k, name in enumerate(fold_names[1:], start=1):
        earlier = rows[rows["fold"].isin(fold_names[:k])]
        target = rows[rows["fold"] == name]
        if earlier.empty or target.empty:
            continue
        cal = fit_calibration(earlier["proba"], earlier["label"])
        parts.append(pd.DataFrame({"fold": name, "event_id": target["event_id"].to_numpy(),
                                   "raw": target["proba"].to_numpy(),
                                   "proba": cal.transform(target["proba"]),
                                   "label": target["label"].to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def write_calibration(*, registry_root: Path | None = None, reports_dir: Path | None = None,
                      reader=None) -> registry.Champion:
    """`python -m research.fold_runs calibrate`: fits and records the map, then writes
    `reports/calibration.md` and `reports/calibration.png` from the saved result files."""
    from research.bakeoff import load_results
    reports = Path(reports_dir or config.REPORTS_DIR)
    results, meta = load_results(reports / "bakeoff_results.parquet")
    holdout, _ = load_results(reports / "holdout_results.parquet")
    names = [f.name for f in make_folds(reader=reader)]
    champion, calibration = calibrate_champion(results, meta, fold_names=names,
                                               registry_root=registry_root)
    own = results[(results["model"] == champion.model_name) & results["fold"].isin(names)]
    forward = forward_calibration(own, names)
    held = holdout[holdout["model"] == champion.model_name]
    (reports / "calibration.md").write_text(
        render_calibration(calibration, champion=champion, forward=forward, holdout=held),
        encoding="utf-8", newline="\n")
    plot_calibration(calibration, forward, held, reports / "calibration.png")
    return champion


def _selection_commit() -> str:
    out = subprocess.run(["git", "log", "-1", "--format=%h", "--", "research/selection.py"],
                         capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1])
    return out.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    """`python -m research.fold_runs [run | report | champion | calibrate | rebind]`: the
    fold runs (default), the bake-off report from the saved files, recording the selected
    champion, calibrating it (Task 3.1), or moving the frozen parameters to a rebuilt table
    (`rebind --decision D<n>`, D81)."""
    parser = argparse.ArgumentParser(prog="python -m research.fold_runs")
    parser.add_argument("command", nargs="?", default="run", choices=["run", "report", "champion",
                                                                   "calibrate", "rebind"])
    parser.add_argument("--decision", default=None, help="decision-log id for rebind (D81)")
    args = parser.parse_args(argv)
    from data.db import use_research_lake
    use_research_lake()                 # research reads the frozen price snapshot (D81)
    if args.command == "report":
        path = write_bakeoff_report(selection_commit=_selection_commit())
        print(f"wrote {path}")
        return 0
    if args.command == "calibrate":
        champion = write_calibration()
        print(f"calibrated {champion.model_name} {champion.version}: {champion.calibration_path}; "
              f"wrote reports/calibration.md and reports/calibration.png")
        return 0
    events, _ = load_event_table()
    if args.command == "rebind":
        hashes = rebind(events, decision_id=args.decision)
        print(f"rebound the frozen parameters to event table {hashes['event_table_hash'][:16]} "
              f"under {args.decision}")
        return 0
    if args.command == "run":
        run_folds(events)
        print("fold runs done: reports/bakeoff_results.parquet, reports/tuning_log.md")
        return 0
    from research.bakeoff import load_results
    reports = Path(config.REPORTS_DIR)
    results, meta = load_results(reports / "bakeoff_results.parquet")
    holdout, _ = load_results(reports / "holdout_results.parquet")
    totals = meta["runtimes"].groupby("model")["total_seconds"].sum().to_dict()
    champion = record_champion(events, select_champion(results, holdout, runtimes=totals))
    print(f"champion: {champion.model_name} {champion.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
