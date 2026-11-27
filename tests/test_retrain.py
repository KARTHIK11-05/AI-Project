"""Task 5.4: the retrain job and promotion (TRD 12.3, D76).

The heavy steps (rebuilding the event table, the bake-off fit, recalibration) are injected
as stand-ins that record what they were asked to do; the decision, the log and the
champion file are real.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from agents import learning
from core.calendar import IST
from core.state import StateStore
from models import registry

pytestmark = pytest.mark.phase5

NOW = datetime(2026, 11, 25, 20, 0, tzinfo=IST)
HASH = "a" * 64
CHAMPION = registry.Champion(model_name="xgb", version="v1", model_path="xgb/v1/model",
                             calibration_path="xgb/v1/calibration.json", threshold=0.4,
                             quadrant_medians={"expected_days": 10.0, "predicted_roi_pct": 0.7},
                             trained_through="2024-12-31", event_table_hash=HASH)


@pytest.fixture
def store(tmp_path):
    s = StateStore(tmp_path / "state.sqlite")
    yield s
    s.close()


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "registry"
    registry.write_champion(CHAMPION, root=r)
    (r / "frozen_params.json").write_text('{"frozen": true}\n', encoding="utf-8")
    return r


def score(version, expectancy, low, high, trades=80):
    return learning.Score(version=version, expectancy=expectancy, ci_low=low, ci_high=high,
                          trades=trades)


class FakeSteps:
    """Records every call; promote does what the real one does to champion.json."""

    def __init__(self, root, champion: learning.Score, challenger: learning.Score):
        self.root, self.champ, self.chal, self.calls = root, champion, challenger, []

    def build_events(self):
        self.calls.append("build_events")
        return pd.DataFrame({"event_id": ["e1"]}), "b" * 64

    def score_champion(self, events):
        self.calls.append("score_champion")
        return self.champ

    def fit_challenger(self, events):
        self.calls.append("fit_challenger")
        return self.chal

    def promote(self, challenger, events, table_hash):
        self.calls.append("promote")
        return learning.promote_challenger(
            challenger, table_hash=table_hash, trained_through="2026-11-24", registry_root=self.root,
            recalibrate=lambda: self.calls.append("recalibrate"),
            measure_delta=lambda: self.calls.append("measure_delta"),
            complete=lambda: self.calls.append("complete"))


def _row(store):
    rows = store.query("SELECT * FROM retrain_log")
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize("challenger, promoted", [
    (score("xgb/v2", 0.30, 0.10, 0.50), True),       # higher, interval not below
    (score("xgb/v2", 0.20, 0.05, 0.40), False),      # not higher
    (score("xgb/v2", 0.30, 0.02, 0.60), False),      # higher but its interval sits lower
])
@pytest.mark.gate
def test_retrain_logged(store, root, challenger, promoted):
    steps = FakeSteps(root, score("xgb/v1", 0.25, 0.05, 0.45), challenger)
    result = learning.retrain(store=store, trigger="quarterly", now=NOW, steps=steps)
    row = _row(store)
    assert row["trigger"] == "quarterly" and row["run_id"] == result.run_id
    assert row["champion_version"] == "xgb/v1" and row["challenger_version"] == "xgb/v2"
    assert row["champion_metric"] == pytest.approx(0.25)
    assert row["challenger_metric"] == pytest.approx(challenger.expectancy)
    assert row["promoted"] == int(promoted) and result.promoted is promoted


def test_challenger_promoted_only_when_expectancy_higher_and_interval_not_below():
    champ = score("xgb/v1", 0.25, 0.05, 0.45)
    assert learning.should_promote(champ, score("xgb/v2", 0.26, 0.05, 0.45))
    assert not learning.should_promote(champ, score("xgb/v2", 0.25, 0.10, 0.45))     # equal is not higher
    assert not learning.should_promote(champ, score("xgb/v2", 0.40, 0.04, 0.90))     # low end below
    assert not learning.should_promote(champ, score("xgb/v2", float("nan"), 0.1, 0.5))


def test_champion_json_unchanged_when_not_promoted(store, root):
    before = (root / registry.CHAMPION_FILE).read_bytes()
    steps = FakeSteps(root, score("xgb/v1", 0.25, 0.05, 0.45), score("xgb/v2", 0.10, 0.0, 0.2))
    learning.retrain(store=store, trigger="drift", now=NOW, steps=steps)
    assert "promote" not in steps.calls
    assert (root / registry.CHAMPION_FILE).read_bytes() == before


def test_promotion_recalibrates_and_updates_medians(store, root):
    steps = FakeSteps(root, score("xgb/v1", 0.25, 0.05, 0.45), score("xgb/v2", 0.30, 0.10, 0.50))
    learning.retrain(store=store, trigger="drift", now=NOW, steps=steps)
    assert steps.calls[-4:] == ["promote", "recalibrate", "measure_delta", "complete"]
    champion = registry.read_champion(root=root)
    assert champion.version == "v2" and champion.model_path == "xgb/v2/model"
    assert champion.event_table_hash == "b" * 64 and champion.trained_through == "2026-11-24"
    # the new version starts with no calibration, threshold or medians until the steps fill them
    assert champion.calibration_path is None and champion.threshold is None


def test_failed_retrain_is_still_logged(store, root):
    steps = FakeSteps(root, score("xgb/v1", 0.25, 0.05, 0.45), None)
    steps.fit_challenger = lambda events: (_ for _ in ()).throw(RuntimeError("lake unreadable"))
    result = learning.retrain(store=store, trigger="quarterly", now=NOW, steps=steps)
    row = _row(store)
    assert row["promoted"] == 0 and row["challenger_version"] is None
    assert "lake unreadable" in result.error


def test_drift_retrain_clears_the_queue(store, root):
    for i in range(30):
        store.write_learning({"trade_id": f"X{i}", "candidate_record": {}, "outcome": "stop",
                              "r_multiple": -1.0, "days_held": 3, "model_version": "xgb/v1"})
    learning.check_drift(store=store, now=NOW, champion_version="xgb/v1", oos_win_rate=0.4)
    assert learning.pending_retrain(store) is not None
    steps = FakeSteps(root, score("xgb/v1", 0.25, 0.05, 0.45), score("xgb/v2", 0.1, 0.0, 0.2))
    result = learning.run_pending_retrain(store=store, now=NOW, steps=steps)
    assert result is not None and _row(store)["trigger"] == "drift"
    assert learning.pending_retrain(store) is None
    assert learning.run_pending_retrain(store=store, now=NOW, steps=steps) is None


MODEL_LIBRARIES = {"xgboost", "torch", "statsforecast", "arch", "transformers"}


def test_retrain_goes_through_registry_and_bakeoff_only():
    tree = ast.parse(Path(inspect.getsourcefile(learning)).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            imported.add(node.module)
    assert not imported & MODEL_LIBRARIES
    assert {"research.bakeoff", "models"} <= imported              # bakeoff and the registry


def test_retrain_never_touches_holdout_lock(store, root):
    frozen = (root / "frozen_params.json").read_bytes()
    steps = FakeSteps(root, score("xgb/v1", 0.25, 0.05, 0.45), score("xgb/v2", 0.30, 0.10, 0.50))
    learning.retrain(store=store, trigger="quarterly", now=NOW, steps=steps)
    assert (root / "frozen_params.json").read_bytes() == frozen
    source = inspect.getsource(learning)
    for banned in ("write_frozen_params", "run_holdout", "holdout_runs", "include_holdout=True"):
        assert banned not in source, banned
