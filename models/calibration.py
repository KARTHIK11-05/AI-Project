"""Probability calibration (TRD 10 step 2, Task 3.1, D47).

`p_cal = isotonic(p_raw)`. The isotonic map is fitted on the champion's out-of-sample
walk-forward predictions (the four test folds of the bake-off, never the holdout) and saved
beside the model as `calibration.json`: the map's breakpoints, which `transform` joins with
straight lines and holds flat beyond either end, as scikit-learn's
`IsotonicRegression(out_of_bounds="clip")` predicts.

Every flat step of the map rests on at least `CALIBRATION_MIN_STEP` events (D47). Plain
isotonic regression puts a step wherever the labels allow one, so at the edges of the score
range a step can rest on one or two events and read 0% or 100%. After the fit, the smallest
step below the minimum is merged into the neighbour whose value is closer, and again, until
none is left; each merged value is the event-weighted mean, so the map stays non-decreasing
and every step's value is still the realised rate of the events under it. Saving the breakpoints instead of a
pickled object keeps the file small, readable and loadable without scikit-learn.

`bucket_table` is the check the PRD sets: in equal-width probability buckets, the mean
calibrated probability against the realised target rate, with every bucket that holds at
least `CALIBRATION_MIN_TRADES` events and sits more than `CALIBRATION_TOLERANCE_PCT` points
away flagged.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config

CALIBRATION_FILE = "calibration.json"
BUCKET_COLUMNS = ("bucket", "low", "high", "n", "mean_predicted", "realised", "gap_points",
                  "checked", "off")


@dataclass(frozen=True)
class Calibration:
    """An isotonic map: breakpoints `x` (raw probability, increasing) and `y` (calibrated,
    non-decreasing, in [0, 1]); `n` is the number of predictions it was fitted on."""
    x: tuple[float, ...]
    y: tuple[float, ...]
    n: int

    def __post_init__(self) -> None:
        x, y = np.asarray(self.x, float), np.asarray(self.y, float)
        if x.size == 0 or x.shape != y.shape:
            raise ValueError("calibration needs matching, non-empty x and y breakpoints")
        if np.any(np.diff(x) < 0) or np.any(np.diff(y) < 0):
            raise ValueError("calibration breakpoints must be non-decreasing")
        if y.min() < 0 or y.max() > 1:
            raise ValueError("calibrated probabilities must lie in [0, 1]")

    def transform(self, proba) -> np.ndarray:
        """Calibrated probabilities, one per input, in the input's order."""
        p = np.asarray(proba, dtype=float)
        return np.interp(p, np.asarray(self.x), np.asarray(self.y))

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"method": "isotonic", "n": self.n, "x": list(self.x), "y": list(self.y)}
        path.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        return path

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("method") != "isotonic":
            raise ValueError(f"{path}: not an isotonic calibration file")
        return cls(x=tuple(float(v) for v in data["x"]), y=tuple(float(v) for v in data["y"]),
                   n=int(data["n"]))


def _merge_small_steps(steps: list[list[float]], min_step: int) -> list[list[float]]:
    """steps: [x_low, x_high, value, count], in order. Merges until every count >= min_step
    (or one step is left)."""
    while len(steps) > 1:
        small = [i for i, s in enumerate(steps) if s[3] < min_step]
        if not small:
            break
        i = min(small, key=lambda k: (steps[k][3], k))
        if i == 0:
            j = 1
        elif i == len(steps) - 1:
            j = i - 1
        else:
            left, right = steps[i][2] - steps[i - 1][2], steps[i + 1][2] - steps[i][2]
            j = i - 1 if left <= right else i + 1
        a, b = sorted((i, j))
        count = steps[a][3] + steps[b][3]
        value = (steps[a][2] * steps[a][3] + steps[b][2] * steps[b][3]) / count
        steps[a:b + 1] = [[steps[a][0], steps[b][1], value, count]]
    return steps


def fit_calibration(proba: Sequence[float] | pd.Series, label: Sequence[int] | pd.Series, *,
                    min_step: int | None = None) -> Calibration:
    """Fits the isotonic map from raw probabilities to 0/1 target labels, with every step
    resting on at least `min_step` events (`CALIBRATION_MIN_STEP`; 1 gives plain isotonic
    regression)."""
    from sklearn.isotonic import IsotonicRegression

    p = np.asarray(proba, dtype=float)
    y = np.asarray(label, dtype=float)
    if p.size == 0 or p.shape != y.shape:
        raise ValueError("calibration needs one label per prediction and at least one of each")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("calibration labels must be 0 or 1")
    if np.isnan(p).any() or p.min() < 0 or p.max() > 1:
        raise ValueError("raw probabilities must lie in [0, 1]")
    min_step = config.CALIBRATION_MIN_STEP if min_step is None else min_step
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    fitted = iso.fit_transform(p, y)
    order = np.argsort(p, kind="stable")
    steps: list[list[float]] = []
    for x, v in zip(p[order], fitted[order]):
        if steps and v == steps[-1][2]:
            steps[-1][1] = x
            steps[-1][3] += 1
        else:
            steps.append([x, x, float(v), 1])
    steps = _merge_small_steps(steps, min_step)
    xs, ys = [], []
    for low, high, value, _ in steps:
        xs.append(float(low)), ys.append(float(value))
        if high != low:
            xs.append(float(high)), ys.append(float(value))
    return Calibration(x=tuple(xs), y=tuple(ys), n=int(p.size))


def bucket_table(proba, label, *, buckets: int | None = None, min_trades: int | None = None,
                 tolerance_pct: float | None = None) -> pd.DataFrame:
    """Mean probability against realised target rate per equal-width bucket of [0, 1]
    (1.0 falls in the top bucket). Only buckets holding an event are listed, lowest first.
    `gap_points` is realised minus predicted, in percentage points; a bucket is `checked`
    when it holds at least `min_trades` events, and `off` when checked and its gap is more
    than `tolerance_pct` points either way."""
    buckets = buckets or config.CALIBRATION_BUCKETS
    min_trades = config.CALIBRATION_MIN_TRADES if min_trades is None else min_trades
    tol = config.CALIBRATION_TOLERANCE_PCT if tolerance_pct is None else tolerance_pct
    p = np.asarray(proba, dtype=float)
    y = np.asarray(label, dtype=float)
    index = np.minimum((p * buckets).astype(int), buckets - 1)
    rows = []
    for b in sorted(set(index.tolist())):
        mask = index == b
        mean_p, realised = float(p[mask].mean()), float(y[mask].mean())
        gap = round((realised - mean_p) * 100, 9)
        n = int(mask.sum())
        checked = n >= min_trades
        rows.append((f"{b / buckets:.2f}-{(b + 1) / buckets:.2f}", b / buckets, (b + 1) / buckets,
                     n, mean_p, realised, gap, checked, bool(checked and abs(gap) > tol)))
    return pd.DataFrame(rows, columns=list(BUCKET_COLUMNS))
