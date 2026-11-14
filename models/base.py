"""The model slot (TRD 5.3). Every contender implements `SetupModel` and nothing else of it
is visible to the rest of the system.

`events` has one row per (ticker, signal_date) with the feature vector, and in training the
label and the trade's other columns. `predict_proba` returns P(target before stop), one value
in [0, 1] per row, indexed like its input. Models that need raw price history call
`data.db.get_ohlcv` themselves; in the harness every such read is capped at the simulated
date, so a model that looks ahead makes the run fail.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class SetupModel(Protocol):
    name: str

    def fit(self, events: pd.DataFrame, asof: pd.Timestamp) -> None: ...

    def predict_proba(self, events: pd.DataFrame) -> pd.Series: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> "SetupModel": ...


def suggest(trial, search) -> dict:
    """Parameters for one tuning trial from a config search tuple of (name, low, high, kind),
    kind int, float or log (D34)."""
    out = {}
    for name, lo, hi, kind in search:
        out[name] = (trial.suggest_int(name, lo, hi) if kind == "int"
                     else trial.suggest_float(name, lo, hi, log=kind == "log"))
    return out
