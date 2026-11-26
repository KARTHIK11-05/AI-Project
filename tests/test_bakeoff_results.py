"""Task 2.12: the fold runs, tuned with an equal budget and frozen before the holdout (D42).

The fast tests run the whole pipeline on synthetic events with two stand-in contenders.
The slow tests read the real outputs in `reports/` and `models/registry/`.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from conftest import FakeReader
from models import registry
from research import fold_runs
from research.bakeoff import harness_hash, load_results
from research.harness import make_folds, split_fold
from research.tuning import TuningResult
from test_harness_sim import DAYS, events, frames  # noqa: F401  (fixtures)

pytestmark = pytest.mark.phase2


class FakeTuned:
    """Probability = parameter c; tuned."""
    name = "fake_tuned"
    builds = []

    @staticmethod
    def search_space(trial):
        return {"c": trial.suggest_float("c", 0.1, 0.9)}

    def __init__(self, reader=None, c=0.5):
        self.c = c
        FakeTuned.builds.append(c)

    def fit(self, events, asof):
        pass

    def predict_proba(self, events):
        return pd.Series(self.c, index=events.index, dtype="float64")

    def save(self, path):
        Path(path).write_text(str(self.c))

    @classmethod
    def load(cls, path):
        return cls(c=float(Path(path).read_text()))


class FakeFixed(FakeTuned):
    """Probability = feature f1; nothing to tune."""
    name = "fake_fixed"
    search_space = None

    def __init__(self, reader=None):
        self.c = 0.5                                     # not counted in FakeTuned.builds

    def predict_proba(self, events):
        return events["f1"].rename("proba")


@pytest.fixture
def setup(tmp_path, monkeypatch, frames, events):  # noqa: F811
    monkeypatch.setattr(registry, "CONTENDERS", {
        "fake_tuned": "test_bakeoff_results:FakeTuned",
        "fake_fixed": "test_bakeoff_results:FakeFixed"})
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "TUNING_TRIALS", 3)
    FakeTuned.builds.clear()
    reader = FakeReader(frames)
    folds = make_folds(DAYS, include_holdout=True)
    return reader, folds, tmp_path / "registry"


def _run(events, setup, **kw):  # noqa: F811
    reader, folds, root = setup
    return fold_runs.run_folds(events, reader=reader, folds=folds, registry_root=root,
                               sample_cap=40, **kw)


def test_pipeline_tunes_freezes_then_scores(events, setup):  # noqa: F811
    reader, folds, root = setup
    out = _run(events, setup)
    frozen = registry.read_frozen_params(root=root)
    assert set(frozen["params"]) == {"fake_tuned", "fake_fixed"}
    assert set(frozen["params"]["fake_tuned"]) == {f.name for f in folds}       # holdout too
    assert frozen["params"]["fake_fixed"] == {f.name: {} for f in folds}
    res, meta = load_results(config.REPORTS_DIR / "bakeoff_results.parquet")
    assert set(res["fold"]) == {"fold1", "fold2", "fold3", "fold4"}           # no holdout
    for fold in folds[:-1]:
        rows = res[res["fold"] == fold.name]
        tuned = rows[rows["model"] == "fake_tuned"]
        assert np.allclose(tuned["proba"], frozen["params"]["fake_tuned"][fold.name]["c"])
    assert meta["harness_hash"] == harness_hash() == frozen["harness_hash"]
    assert meta["config_hash"] == frozen["config_hash"] == config.config_hash()
    assert out.params["fake_tuned"] == {f.name: frozen["params"]["fake_tuned"][f.name]
                                        for f in folds[:-1]}


def test_holdout_events_never_reach_the_tuner_or_the_scored_folds(events, setup):  # noqa: F811
    reader, folds, _ = setup
    _run(events, setup)
    res, _ = load_results(config.REPORTS_DIR / "bakeoff_results.parquet")
    holdout_ids = set(split_fold(events, folds[-1]).test["event_id"])
    assert holdout_ids and not holdout_ids & set(res["event_id"])
    assert res["signal_date"].max() < pd.Timestamp(config.HOLDOUT_START)


def test_tuning_log_shows_equal_budget(events, setup):  # noqa: F811
    _run(events, setup)
    log = json.loads((config.REPORTS_DIR / "tuning_results.json").read_text(encoding="utf-8"))
    results = {m: {f: TuningResult.from_dict(r) for f, r in folds.items()}
               for m, folds in log["results"].items()}
    _check_budget(results, trials=3)
    text = (config.REPORTS_DIR / "tuning_log.md").read_text(encoding="utf-8")
    assert "3 trials or 2 hours" in text
    for model, folds in results.items():
        for fold, r in folds.items():
            assert f"| {model} | {fold} | {r.trials} |" in text


def _check_budget(results, trials):
    for model, folds in results.items():
        for fold, r in folds.items():
            assert r.trials <= trials, (model, fold)
            if r.stopped_by == "no_space":
                assert r.trials == 1 and r.best_params == {}
            elif r.stopped_by == "trials":
                assert r.trials == trials
            else:
                assert r.stopped_by == "time" and r.trials < trials
            assert r.best_value == min(v for _, v in r.history)


def test_resume_skips_finished_tuning(events, setup):  # noqa: F811
    _run(events, setup)
    first = len(FakeTuned.builds)
    _run(events, setup)                                 # same table, config and frozen params
    tuned_again = len(FakeTuned.builds) - first
    assert tuned_again == 4 * 1                         # only the scored folds' models are built


def test_checkpoint_from_another_table_is_refused(events, setup):  # noqa: F811
    _run(events, setup)
    with pytest.raises(ValueError, match="checkpoint"):
        _run(events.iloc[:-5], setup)


def test_rebind_moves_frozen_params_to_a_rebuilt_table(events, setup):  # noqa: F811
    """D81: a rebuilt table keeps the frozen parameters, logged, and nothing is retuned."""
    reader, folds, root = setup
    _run(events, setup)
    before = registry.read_frozen_params(root=root)
    rebuilt = events.iloc[:-5]
    with pytest.raises(ValueError, match="checkpoint"):
        _run(rebuilt, setup)
    with pytest.raises(registry.RegistryError, match="decision"):
        fold_runs.rebind(rebuilt, decision_id=None, registry_root=root)
    hashes = fold_runs.rebind(rebuilt, decision_id="D81", registry_root=root)
    after = registry.read_frozen_params(root=root)
    assert after["params"] == before["params"]
    assert {k: after[k] for k in hashes} == hashes
    assert after["rebound"] == [{"decision_id": "D81", **{k: before[k] for k in hashes}}]
    builds = len(FakeTuned.builds)
    _run(rebuilt, setup)
    assert len(FakeTuned.builds) - builds == 4 * 1      # the scored folds' models only
    with pytest.raises(registry.RegistryError, match="already rebound"):
        fold_runs.rebind(rebuilt, decision_id="D81", registry_root=root)


def test_results_carry_event_config_harness_hashes(events, setup):  # noqa: F811
    from features.events import event_table_hash
    _run(events, setup)
    _, meta = load_results(config.REPORTS_DIR / "bakeoff_results.parquet")
    assert meta["event_table_hash"] == event_table_hash(events)
    assert meta["config_hash"] == config.config_hash()
    assert meta["harness_hash"] == harness_hash()


# --- the real run -----------------------------------------------------------------------

REAL = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_real_results_cover_all_models_and_folds():
    res, meta = load_results(REAL / "reports" / "bakeoff_results.parquet")
    assert set(res["model"]) == set(registry.CONTENDERS)
    assert set(res["fold"]) == {"fold1", "fold2", "fold3", "fold4"}
    for fold, rows in res.groupby("fold"):
        ids = [set(g["event_id"]) for _, g in rows.groupby("model")]
        assert all(i == ids[0] for i in ids), fold


@pytest.mark.slow
def test_real_tuning_log_shows_equal_budget():
    log = json.loads((REAL / "reports" / "tuning_results.json").read_text(encoding="utf-8"))
    results = {m: {f: TuningResult.from_dict(r) for f, r in folds.items()}
               for m, folds in log["results"].items()}
    assert set(results) == set(registry.CONTENDERS)
    _check_budget(results, trials=config.TUNING_TRIALS)


@pytest.mark.slow
def test_real_results_carry_event_config_harness_hashes():
    from features.events import load_event_table
    _, digest = load_event_table()
    _, meta = load_results(REAL / "reports" / "bakeoff_results.parquet")
    frozen = registry.read_frozen_params()
    assert meta["event_table_hash"] == digest == frozen["event_table_hash"]
    assert meta["harness_hash"] == harness_hash() == frozen["harness_hash"]
    assert meta["config_hash"] == frozen["config_hash"]


@pytest.mark.slow
def test_native_forecasts_and_ablation_are_saved(tmp_path, monkeypatch, frames, events):  # noqa: F811
    """With GARCH and XGBoost registered, the run also saves the classical models' native
    forecasts (fold parameters, sampled events) and the GARCH ablation."""
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "TUNING_TRIALS", 2)
    data = events.copy()
    for column in config.FEATURE_COLUMNS:
        if column not in data:
            data[column] = np.random.default_rng(len(column)).normal(size=len(data))
    folds = make_folds(DAYS, include_holdout=True)
    out = fold_runs.run_folds(data, reader=FakeReader(frames), folds=folds,
                              names=["garch", "xgb"], registry_root=tmp_path / "registry",
                              sample_cap=20, scoring_asof=DAYS[-1].date())
    native = pd.read_parquet(config.REPORTS_DIR / "native_forecasts.parquet")
    assert set(native["model"]) == {"garch"} and set(native["fold"]) <= {f.name for f in folds[:-1]}
    assert set(native["event_id"]) <= set().union(*out.samples.values())
    ablation, _ = load_results(config.REPORTS_DIR / "ablation_results.parquet")
    assert set(ablation["model"]) == {"xgb", "xgb_no_garch"}
    frozen = registry.read_frozen_params(root=tmp_path / "registry")
    for fold in folds[:-1]:
        ids = {m: set(g["event_id"]) for m, g in ablation[ablation["fold"] == fold.name].groupby("model")}
        assert ids["xgb"] == ids["xgb_no_garch"] == set(out.samples[fold.name])
    assert frozen["params"]["garch"]["holdout"]["dist"] in config.GARCH_DISTS
