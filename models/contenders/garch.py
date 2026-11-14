"""The zero-drift GARCH(1,1) contender (TRD 9.1, D35): a pure-volatility benchmark.

For each event it reads the ticker's prices up to the signal date, fits GARCH(1,1) with
zero mean to the trailing GARCH_WINDOW daily log returns, forecasts the daily volatility for
the next LABEL_WINDOW_DAYS and simulates paths with zero drift (`models.path_sim`). The
probability is the share of paths that close at or above the target before closing at or
below the stop. The only tuned choice is the error distribution, normal or Student-t.
Reading, fallbacks and saving come from `models.path_sim.PathContender`.
"""
from __future__ import annotations

import config
from models.path_sim import PathContender
from models.volatility import garch_variance_path


class GarchContender(PathContender):
    name = "garch"

    @staticmethod
    def search_space(trial) -> dict:
        return {"dist": trial.suggest_categorical("dist", list(config.GARCH_DISTS))}

    def __init__(self, reader=None, *, dist: str | None = None):
        dist = config.GARCH_DEFAULT_DIST if dist is None else dist
        if dist not in config.GARCH_DISTS:
            raise ValueError(f"garch: dist must be one of {config.GARCH_DISTS}; got {dist!r}")
        super().__init__(reader, dist=dist)

    @property
    def dist(self) -> str:
        return self.params["dist"]

    def path(self, history):
        sigma, df = garch_variance_path(history, config.LABEL_WINDOW_DAYS, self.dist)
        return 0.0, sigma, df
