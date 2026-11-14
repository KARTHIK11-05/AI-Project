"""Task 2.13: the holdout is scored once, after tuning is frozen, and logged (PRD 4, D43)."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

import config
from conftest import FakeReader
from features.events import event_table_hash
from models import registry
from research import fold_runs
from research.bakeoff import harness_hash, load_results
from research.harness import make_folds, split_fold
from research.holdout import HoldoutError, run_holdout
from test_bakeoff_results import FakeFixed, FakeTuned  # noqa: F401  (stand-in contenders)
from test_harness_sim import DAYS, events, frames  # noqa: F401  (fixtures)

pytestmark = pytest.mark.phase2

WHEN = datetime(2026, 11, 15, 9, 30, tzinfo=timezone.utc)


class Recorder(FakeTuned):
    """Records what every instance is fitted on and asked to predict."""
    name = "fake_tuned"
    fits, predicts = [], []

    def fit(self, events, asof):
        Recorder.fits.append((events.copy(), pd.Timestamp(asof)))

    def predict_proba(self, events):
        Recorder.predicts.append(events.copy())
        return super().predict_proba(events)


@pytest.fixture
def setup(tmp_path, monkeypatch, frames):  # noqa: F811
    monkeypatch.setattr(registry, "CONTENDERS", {
        "fake_tuned": "test_holdout_lock:Recorder",
        "fake_fixed": "test_bakeoff_results:FakeFixed"})
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "TUNING_TRIALS", 2)
    Recorder.fits.clear()
    Recorder.predicts.clear()
    folds = make_folds(DAYS, include_holdout=True)
    return FakeReader(frames), folds, tmp_path / "registry"


def _freeze(events, setup):  # noqa: F811
    reader, folds, root = setup
    fold_runs.run_folds(events, reader=reader, folds=folds, registry_root=root, sample_cap=40)


def _holdout(events, setup, **kw):  # noqa: F811
    reader, folds, root = setup
    return run_holdout(events, reader=reader, fold=folds[-1], registry_root=root, now=WHEN, **kw)


def test_holdout_refused_before_tuning_frozen(events, setup):  # noqa: F811
    with pytest.raises(HoldoutError, match="frozen"):
        _holdout(events, setup)
    assert not (config.REPORTS_DIR / "holdout_run_log.md").exists()


def test_holdout_refused_when_table_or_harness_changed(events, setup, monkeypatch):  # noqa: F811
    _freeze(events, setup)
    with pytest.raises(HoldoutError, match="event table"):
        _holdout(events.iloc[:-3], setup)
    import research.holdout as holdout_module
    monkeypatch.setattr(holdout_module, "harness_hash", lambda: "0" * 64)
    with pytest.raises(HoldoutError, match="harness"):
        _holdout(events, setup)


def test_holdout_run_writes_log_row(events, setup):  # noqa: F811
    reader, folds, root = setup
    _freeze(events, setup)
    result = _holdout(events, setup)
    frozen = registry.read_frozen_params(root=root)
    res, meta = load_results(config.REPORTS_DIR / "holdout_results.parquet")
    holdout = folds[-1]
    assert set(res["fold"]) == {"holdout"} and set(res["model"]) == {"fake_tuned", "fake_fixed"}
    assert set(res["event_id"]) == set(split_fold(events, holdout).test["event_id"])
    assert result.params["fake_tuned"] == {"holdout": frozen["params"]["fake_tuned"]["holdout"]}
    log = (config.REPORTS_DIR / "holdout_run_log.md").read_text(encoding="utf-8")
    runs = json.loads((config.REPORTS_DIR / "holdout_runs.json").read_text(encoding="utf-8"))
    assert len(runs) == 1
    run = runs[0]
    assert run["run"] == 1 and run["timestamp"] == "2026-11-15T09:30:00+00:00"
    assert run["decision_id"] is None
    assert run["event_table_hash"] == event_table_hash(events) == meta["event_table_hash"]
    assert run["harness_hash"] == harness_hash() and run["config_hash"] == config.config_hash()
    assert run["frozen_params"] == frozen["params"]
    assert run["scored_events"] == len(set(res["event_id"]))
    assert f"| 1 | 2026-11-15T09:30:00+00:00 | {event_table_hash(events)[:16]} |" in log
    assert "fake_tuned: c=" in log


def test_second_holdout_run_refused_without_decision_id(events, setup):  # noqa: F811
    _freeze(events, setup)
    _holdout(events, setup)
    with pytest.raises(HoldoutError, match="decision"):
        _holdout(events, setup)
    with pytest.raises(HoldoutError, match="decision"):
        _holdout(events, setup, decision_id="because")
    _holdout(events, setup, decision_id="D99")
    runs = json.loads((config.REPORTS_DIR / "holdout_runs.json").read_text(encoding="utf-8"))
    assert [r["run"] for r in runs] == [1, 2] and runs[1]["decision_id"] == "D99"
    log = (config.REPORTS_DIR / "holdout_run_log.md").read_text(encoding="utf-8")
    assert log.count("\n| 1 |") == 1 and log.count("\n| 2 |") == 1


def test_holdout_events_never_reach_fit_or_tuner(events, setup):  # noqa: F811
    """Tuning (Task 2.12) and the holdout fit see only rows before HOLDOUT_START whose
    trades closed before it; holdout rows are only ever predicted."""
    reader, folds, root = setup
    start = pd.Timestamp(config.HOLDOUT_START)
    _freeze(events, setup)
    tuning_fits = list(Recorder.fits)
    Recorder.fits.clear()
    Recorder.predicts.clear()
    _holdout(events, setup)
    for fitted, asof in tuning_fits + Recorder.fits:
        assert fitted["signal_date"].max() < start and fitted["exit_date"].max() < start
        assert asof < start
    holdout_ids = set(split_fold(events, folds[-1]).test["event_id"])
    predicted = set(pd.concat(Recorder.predicts)["event_id"])
    assert holdout_ids <= predicted
    tuned = json.loads((config.REPORTS_DIR / "tuning_results.json").read_text(encoding="utf-8"))
    assert "holdout" in tuned["results"]["fake_tuned"]              # tuned on its own slice


def test_holdout_log_lists_the_frozen_parameter_set(events, setup):  # noqa: F811
    _freeze(events, setup)
    _holdout(events, setup)
    log = (config.REPORTS_DIR / "holdout_run_log.md").read_text(encoding="utf-8")
    assert log.startswith("# Holdout run log\n")
    assert "scored once" in log and "frozen_params.json" in log


def test_holdout_uses_the_holdout_folds_parameters_and_logs_utc(events, setup):  # noqa: F811
    from datetime import timedelta
    reader, folds, root = setup
    params = {"fake_tuned": {f.name: {"c": 0.11} for f in folds},
              "fake_fixed": {f.name: {} for f in folds}}
    params["fake_tuned"]["holdout"] = {"c": 0.77}
    registry.write_frozen_params(params, event_table_hash=event_table_hash(events),
                                 config_hash=config.config_hash(), harness_hash=harness_hash(),
                                 root=root)
    ist = timezone(timedelta(hours=5, minutes=30))
    run_holdout(events, reader=reader, fold=folds[-1], registry_root=root,
                now=datetime(2026, 11, 15, 15, 0, tzinfo=ist))
    res, _ = load_results(config.REPORTS_DIR / "holdout_results.parquet")
    assert (res.loc[res["model"] == "fake_tuned", "proba"] == 0.77).all()
    runs = json.loads((config.REPORTS_DIR / "holdout_runs.json").read_text(encoding="utf-8"))
    assert runs[0]["timestamp"] == "2026-11-15T09:30:00+00:00"
