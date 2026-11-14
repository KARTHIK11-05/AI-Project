"""The shared tuner (TRD 9.3, D32; Task 2.4): the same budget for every contender.

`tune` searches a contender's hyperparameters with Optuna's TPE sampler (seeded with SEED)
for at most TUNING_TRIALS trials or TUNING_HOURS, whichever ends first. Each trial builds
the model from its parameters, fits it on the fold's fit rows as of the day before the
validation slice, and predicts the validation slice one signal date at a time with the trade
columns hidden, through the harness's own fit and predict steps. The objective is the Brier
score of those probabilities against the validation labels, to be minimised. Test events
and the purged rows never reach the model; the threshold is still chosen by the harness.

The clock is read at the start and before each trial, so a trial that starts inside the
budget runs to the end. A contender with no search space is evaluated once. A trial that
repeats earlier parameters reuses their score instead of refitting; it still counts as a
trial, so small categorical spaces cost one fit per choice.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import optuna
import pandas as pd

import config
from models.base import SetupModel
from research.harness import Fold, _fit, _predict, split_fold

ONE_DAY = pd.Timedelta(days=1)
SearchSpace = Callable[[optuna.Trial], dict]


@dataclass(frozen=True)
class TuningResult:
    best_params: dict
    best_value: float                         # validation Brier score of best_params
    trials: int
    seconds: float
    stopped_by: str                           # trials | time | no_space
    history: list = field(default_factory=list)   # (params, value) per trial, in order

    def to_dict(self) -> dict:
        return {"best_params": self.best_params, "best_value": self.best_value,
                "trials": self.trials, "seconds": self.seconds, "stopped_by": self.stopped_by,
                "history": [[p, v] for p, v in self.history]}

    @classmethod
    def from_dict(cls, data: dict) -> "TuningResult":
        return cls(dict(data["best_params"]), float(data["best_value"]), int(data["trials"]),
                   float(data["seconds"]), data["stopped_by"],
                   [(dict(p), float(v)) for p, v in data["history"]])


def brier_score(proba: pd.Series, label: pd.Series) -> float:
    """Mean squared difference between probability and outcome (1 = target)."""
    p = pd.Series(proba, dtype="float64")
    y = pd.Series(label, dtype="float64").reindex(p.index)
    return float(((p - y) ** 2).mean())


def tune(build: Callable[..., SetupModel], space: SearchSpace | None, events: pd.DataFrame,
         fold: Fold, *, n_trials: int | None = None, hours: float | None = None,
         clock: Callable[[], float] = time.monotonic) -> TuningResult:
    """Best parameters for `build(**params)` on `fold`'s validation slice."""
    n_trials = config.TUNING_TRIALS if n_trials is None else n_trials
    limit = (config.TUNING_HOURS if hours is None else hours) * 3600
    split = split_fold(events, fold)
    if split.fit.empty or split.validation.empty:
        raise ValueError(f"{fold.name}: no fit or validation events to tune on")
    asof = fold.validation_start - ONE_DAY

    def score(params: dict) -> float:
        model = build(**params)
        _fit(model, split.fit, asof)
        return brier_score(_predict(model, split.validation), split.validation["label"])

    start = clock()
    if space is None:
        value = score({})
        return TuningResult({}, value, 1, clock() - start, "no_space", [({}, value)])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED))
    history, stopped_by, seen = [], "trials", {}
    while True:
        now = clock()
        if len(history) >= n_trials:
            break
        if now - start >= limit:
            stopped_by = "time"
            break
        trial = study.ask()
        params = space(trial)
        key = tuple(sorted(params.items()))
        try:
            value = seen[key] if key in seen else score(params)
        except BaseException:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            raise
        seen[key] = value
        study.tell(trial, value)
        history.append((dict(params), value))
    best_params, best_value = min(history, key=lambda h: h[1])
    return TuningResult(best_params, best_value, len(history), now - start, stopped_by, history)
