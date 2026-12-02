"""Permutation importance for the feature influence study (D91).

A gradient-boosted regressor (XGB_DEFAULTS, regression objective) is fitted on one fold's
training rows; on its test rows, each feature (or group of features) is shuffled and the
drop in the caller's score is that feature's importance. Used only by
`research/feature_study.py`; it trains nothing the live system or the registry sees.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

import config

Score = Callable[[np.ndarray, np.ndarray], float]


def fit_regressor(X: pd.DataFrame, y: pd.Series, *, seed: int | None = None):
    """XGBoost regressor with the bake-off's default shape (XGB_DEFAULTS) on
    FEATURE_STUDY_THREADS CPU threads (the thread count changes the trees slightly, so it is
    fixed; on this data the CPU is faster than the GPU); missing values are left to the trees."""
    from xgboost import XGBRegressor

    params = {k: v for k, v in config.XGB_DEFAULTS if k != "scale_pos_weight"}
    model = XGBRegressor(objective="reg:squarederror", random_state=config.SEED if seed is None else seed,
                         n_jobs=config.FEATURE_STUDY_THREADS, **params)
    model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
    return model


def permutation_drops(model, X: pd.DataFrame, y: pd.Series, groups: Mapping[str, Sequence[str]],
                      *, score: Score, repeats: int | None = None,
                      seed: int | None = None) -> tuple[float, pd.Series]:
    """The model's score on (X, y), and for each group the mean drop in score when the
    group's columns are shuffled together (rows permuted, the same permutation for every
    column in the group), over `repeats` shuffles. A group may be one feature."""
    repeats = repeats or config.FEATURE_STUDY_PERMUTATION_REPEATS
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    data = X.to_numpy(dtype=float)
    target = y.to_numpy(dtype=float)
    base = score(model.predict(data), target)
    columns = {c: i for i, c in enumerate(X.columns)}
    drops = {}
    for name, members in groups.items():
        idx = [columns[c] for c in members]
        total = 0.0
        for _ in range(repeats):
            shuffled = data.copy()
            order = rng.permutation(len(shuffled))
            shuffled[:, idx] = data[order][:, idx]
            total += base - score(model.predict(shuffled), target)
        drops[name] = total / repeats
    return base, pd.Series(drops, dtype=float)
