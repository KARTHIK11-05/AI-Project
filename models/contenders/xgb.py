"""The XGBoost contender (TRD 9.1, D34).

A gradient-boosted tree classifier on the frozen feature vector (`config.FEATURE_COLUMNS`,
in config order, whatever else the events frame holds). It reads no prices. Hyperparameters
are the five the TRD names, with defaults and search ranges in config (`XGB_DEFAULTS`,
`XGB_SEARCH`). `use_garch=False` drops the GARCH volatility feature for the ablation and
renames the model `xgb_no_garch`. Training is single-threaded with the seed from config, so
two fits on the same data give the same trees; saving writes the booster in UBJSON inside a
JSON file, so a loaded model predicts exactly as the saved one.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import config

GARCH_COLUMN = "garch_vol_20"


def _suggest(trial, name, lo, hi, kind):
    if kind == "int":
        return trial.suggest_int(name, lo, hi)
    return trial.suggest_float(name, lo, hi, log=kind == "log")


class XGBContender:
    name = "xgb"

    @staticmethod
    def search_space(trial) -> dict:
        return {name: _suggest(trial, name, lo, hi, kind)
                for name, lo, hi, kind in config.XGB_SEARCH}

    def __init__(self, reader=None, *, use_garch: bool = True, **params):
        unknown = set(params) - {n for n, _ in config.XGB_DEFAULTS}
        if unknown:
            raise TypeError(f"xgb: unknown parameter(s) {sorted(unknown)}")
        self.params = {**dict(config.XGB_DEFAULTS), **params}
        self.use_garch = use_garch
        self.name = "xgb" if use_garch else "xgb_no_garch"
        self.columns = [c for c in config.FEATURE_COLUMNS if use_garch or c != GARCH_COLUMN]
        self.booster: xgb.Booster | None = None

    def _matrix(self, events: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.columns if c not in events.columns]
        if missing:
            raise KeyError(f"{self.name}: events lack feature column(s) {missing}")
        return events[self.columns].to_numpy(dtype="float64")

    def fit(self, events: pd.DataFrame, asof: pd.Timestamp) -> None:
        X = self._matrix(events)
        if not len(X):
            raise ValueError(f"{self.name}: no events to fit on")
        clf = xgb.XGBClassifier(
            objective="binary:logistic", tree_method="hist", n_jobs=1,
            random_state=config.SEED, eval_metric="logloss",
            max_depth=int(self.params["max_depth"]),
            learning_rate=float(self.params["learning_rate"]),
            n_estimators=int(self.params["n_estimators"]),
            subsample=float(self.params["subsample"]),
            scale_pos_weight=float(self.params["scale_pos_weight"]),
        )
        clf.fit(X, events["label"].to_numpy(dtype="int64"))
        self.booster = clf.get_booster()

    def predict_proba(self, events: pd.DataFrame) -> pd.Series:
        if self.booster is None:
            raise RuntimeError(f"{self.name}: call fit before predict_proba")
        values = self.booster.inplace_predict(self._matrix(events))
        return pd.Series(np.asarray(values, dtype="float64"), index=events.index, name="proba")

    def save(self, path: Path) -> None:
        if self.booster is None:
            raise RuntimeError(f"{self.name}: nothing to save before fit")
        raw = base64.b64encode(bytes(self.booster.save_raw("ubj"))).decode("ascii")
        Path(path).write_text(json.dumps({"name": self.name, "use_garch": self.use_garch,
                                          "params": self.params, "booster": raw},
                                         sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "XGBContender":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(use_garch=data["use_garch"], **data["params"])
        model.booster = xgb.Booster()
        model.booster.load_model(bytearray(base64.b64decode(data["booster"])))
        return model
