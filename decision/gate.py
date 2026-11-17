"""The decision gate (TRD 10 step 4, Task 3.4, D51).

A candidate passes when its SMC-adjusted probability `p_adj` is at or above the champion's
threshold, its risk-reward is at least `RR_MULTIPLE`, its risk is at most `RISK_MAX_PCT`
and its target is at least `MIN_TARGET_PCT` above entry. "At least" and "at most" include
equality; a value equal to its bound up to float rounding (`math.isclose`, default
tolerance) counts as equal, because the trade rule builds its levels to sit exactly on the
bounds. A NaN value fails its check.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import config

GATE_CHECKS = ("probability", "rr", "risk", "target")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failed: tuple[str, ...]       # names from GATE_CHECKS, in that order


def _at_least(value: float, bound: float) -> bool:
    value = float(value)
    return not math.isnan(value) and (value >= bound or math.isclose(value, bound))


def _at_most(value: float, bound: float) -> bool:
    value = float(value)
    return not math.isnan(value) and (value <= bound or math.isclose(value, bound))


def trade_measures(entry: float, stop: float, target: float) -> dict[str, float]:
    """Risk %, risk-reward and target % above entry for one set of trade levels."""
    if stop >= entry:
        raise ValueError(f"stop {stop} is not below entry {entry}")
    if target <= entry:
        raise ValueError(f"target {target} is not above entry {entry}")
    return {"risk_pct": (entry - stop) / entry * 100,
            "rr": (target - entry) / (entry - stop),
            "target_pct": (target - entry) / entry * 100}


def check_gate(*, p_adj: float, rr: float, risk_pct: float, target_pct: float,
               threshold: float | None) -> GateResult:
    if threshold is None:
        raise ValueError("the champion has no threshold; run python -m decision.analogs")
    ok = {"probability": _at_least(p_adj, threshold),
          "rr": _at_least(rr, config.RR_MULTIPLE),
          "risk": _at_most(risk_pct, config.RISK_MAX_PCT),
          "target": _at_least(target_pct, config.MIN_TARGET_PCT)}
    failed = tuple(name for name in GATE_CHECKS if not ok[name])
    return GateResult(passed=not failed, failed=failed)
