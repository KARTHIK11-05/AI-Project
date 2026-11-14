"""Task 2.4: the shared tuner, equal budget for every contender (TRD 9.3, D32)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from features.events import TRADE_COLUMNS
from research.harness import make_folds, split_fold
from research.tuning import TuningResult, brier_score, tune
from test_harness_sim import DAYS, events, frames  # noqa: F401  (fixtures)

pytestmark = pytest.mark.phase2


@pytest.fixture(scope="module")
def fold():
    return make_folds(DAYS)[0]


class Constant:
    """Probability = the parameter `c` for every event."""
    name = "constant"
    built = []

    def __init__(self, c=0.5):
        self.c = c
        self.fits, self.predicted = [], []
        Constant.built.append(self)

    def fit(self, events, asof):
        self.fits.append((events.copy(), pd.Timestamp(asof)))

    def predict_proba(self, events):
        self.predicted.append(events.copy())
        return pd.Series(self.c, index=events.index, dtype="float64")

    def save(self, path):
        Path(path).write_text(str(self.c))

    @classmethod
    def load(cls, path):
        return cls(float(Path(path).read_text()))


def _space(trial):
    return {"c": trial.suggest_float("c", 0.0, 1.0)}


@pytest.fixture(autouse=True)
def _reset():
    Constant.built.clear()


def test_brier_score_on_known_values():
    assert brier_score(pd.Series([1.0, 0.0]), pd.Series([1, 0])) == 0.0
    assert brier_score(pd.Series([0.5, 0.5]), pd.Series([1, 0])) == 0.25
    assert brier_score(pd.Series([0.2, 0.9, 0.6]), pd.Series([0, 1, 0])) == pytest.approx(
        (0.04 + 0.01 + 0.36) / 3)


def test_tuner_stops_at_trial_limit(events, fold):  # noqa: F811
    result = tune(Constant, _space, events, fold, n_trials=5)
    assert isinstance(result, TuningResult)
    assert result.trials == 5 and result.stopped_by == "trials"
    assert len(Constant.built) == 5 and len(result.history) == 5
    assert result.best_value == min(v for _, v in result.history)


def test_tuner_stops_at_time_limit(events, fold):  # noqa: F811
    """The clock is read at the start and before each trial; once the hours have passed
    no new trial starts."""
    ticks = iter(np.arange(0, 100) * 0.75 * 3600)            # 45 minutes per reading
    result = tune(Constant, _space, events, fold, n_trials=50, hours=2,
                  clock=lambda: next(ticks))
    assert result.stopped_by == "time"
    assert result.trials == 2                                  # started at 0.75 h and 1.5 h
    assert result.seconds == pytest.approx(2.25 * 3600)


def test_tuner_budget_defaults_come_from_config(events, fold, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "TUNING_TRIALS", 3)
    assert tune(Constant, _space, events, fold).trials == 3
    monkeypatch.setattr(config, "TUNING_HOURS", 1)
    ticks = iter(np.arange(0, 100) * 0.4 * 3600)               # 0.4 and 0.8 h, stop at 1.2
    assert tune(Constant, _space, events, fold, n_trials=50, clock=lambda: next(ticks)).trials == 2


def test_tuner_never_sees_test_events(events, fold):  # noqa: F811
    """Fit on the fit rows as of the day before the validation slice, predict the
    validation slice date by date with the trade columns hidden; nothing from the test
    period or the purge reaches the model."""
    split = split_fold(events, fold)
    tune(Constant, _space, events, fold, n_trials=2)
    test_ids = set(split.test["event_id"])
    for model in Constant.built:
        (fitted, asof), = model.fits
        assert list(fitted["event_id"]) == list(split.fit["event_id"])
        assert asof == fold.validation_start - pd.Timedelta(days=1)
        seen = pd.concat(model.predicted)
        assert sorted(seen["event_id"]) == sorted(split.validation["event_id"])
        assert all(g["signal_date"].nunique() == 1 for g in model.predicted)
        assert not set(seen.columns) & set(TRADE_COLUMNS)
        assert not (set(fitted["event_id"]) | set(seen["event_id"])) & test_ids
        assert seen["signal_date"].max() < fold.train_end


def test_tuner_minimises_validation_brier(events, fold):  # noqa: F811
    split = split_fold(events, fold)
    rate = split.validation["label"].mean()
    result = tune(Constant, _space, events, fold, n_trials=25)
    assert abs(result.best_params["c"] - rate) < 0.1
    assert result.best_value == pytest.approx(brier_score(
        pd.Series(result.best_params["c"], index=split.validation.index), split.validation["label"]))
    assert result.best_value < brier_score(pd.Series(0.5, index=split.validation.index),
                                           split.validation["label"])


def test_tuner_is_deterministic(events, fold):  # noqa: F811
    first = tune(Constant, _space, events, fold, n_trials=6)
    second = tune(Constant, _space, events, fold, n_trials=6)
    assert first.history == second.history and first.best_params == second.best_params


def test_model_without_search_space_is_evaluated_once(events, fold):  # noqa: F811
    result = tune(Constant, None, events, fold, n_trials=50)
    assert result.trials == 1 and result.stopped_by == "no_space"
    assert result.best_params == {} and len(Constant.built) == 1


def test_tuner_rejects_bad_probabilities(events, fold):  # noqa: F811
    from research.harness import HarnessError
    with pytest.raises(HarnessError):
        tune(Constant, lambda t: {"c": 1.5 + t.suggest_float("x", 0, 1) * 0}, events, fold,
             n_trials=1)


def test_repeated_parameters_are_not_refitted(events, fold):  # noqa: F811
    """A trial that repeats earlier parameters reuses their score: it still counts as a
    trial, but nothing is refitted. A two-choice space costs two fits."""
    space = lambda t: {"c": t.suggest_categorical("c", [0.2, 0.4])}
    result = tune(Constant, space, events, fold, n_trials=12)
    assert result.trials == 12 and len(Constant.built) == 2
    assert {p["c"] for p, _ in result.history} == {0.2, 0.4}


def test_tuning_result_round_trips_through_a_dict(events, fold):  # noqa: F811
    from research.tuning import TuningResult
    result = tune(Constant, _space, events, fold, n_trials=3)
    again = TuningResult.from_dict(result.to_dict())
    assert again == result
    import json
    assert json.loads(json.dumps(result.to_dict())) == result.to_dict()
