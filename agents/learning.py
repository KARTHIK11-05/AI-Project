"""The learning loop: closure log and drift check (Tasks 5.3-5.4, TRD 12.3, D75).

`record_closure` appends a closed paper trade to `learning_log` once: the candidate as
scored, the outcome, realised R, days held and the champion version it was taken under.
The position monitor calls it for every closure.

`check_drift` runs once at least `DRIFT_MIN_TRADES` trades have closed under the current
champion. It compares their wins (outcome "target", the label's 1) with the central
`DRIFT_INTERVAL_LEVEL` interval of Binomial(n, p0), where p0 is the champion's
out-of-sample win rate: the hit rate of the analog pool's events (folds 1-4) at or above
the champion's threshold. Wins below the interval are drift: the check is written to
`drift_checks` with `retrain_queued` set, unless a retrain is already queued.
`pending_retrain` and `mark_retrain_done` serve the retrain job (Task 5.4).

This module imports no model library (rule 4).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping

import pandas as pd
from scipy.stats import binom

import config
from core.calendar import IST


@dataclass(frozen=True)
class DriftCheck:
    checked_at: str
    model_version: str
    n: int
    wins: int
    expected: float              # p0, the champion's out-of-sample win rate
    low: int                     # central interval of wins for n trades
    high: int
    drifted: bool
    retrain_queued: bool

    def to_record(self) -> dict:
        return {"checked_at": self.checked_at, "model_version": self.model_version, "n": self.n,
                "wins": self.wins, "expected": self.expected, "low": self.low, "high": self.high,
                "drifted": int(self.drifted), "retrain_queued": int(self.retrain_queued)}


def record_closure(store, position: Mapping) -> bool:
    """Logs a closed position once; False if it was already logged or is still open."""
    if position["status"] != "closed":
        return False
    tid = position["trade_id"]
    if store.query("SELECT 1 FROM learning_log WHERE trade_id = ?", (tid,)):
        return False
    record = position.get("candidate_record")
    if isinstance(record, str) or record is None:
        record = store.get_json("positions", "candidate_record", trade_id=tid) or {}
    store.write_learning({"trade_id": tid, "candidate_record": record,
                          "outcome": position["outcome"],
                          "r_multiple": float(position["r_multiple"] or 0.0),
                          "days_held": int(position["days_held"] or 0),
                          "model_version": position["model_version"]})
    return True


def win_interval(n: int, p0: float, level: float | None = None) -> tuple[int, int]:
    """Central `level` interval of the number of wins in n trades at win rate p0."""
    level = config.DRIFT_INTERVAL_LEVEL if level is None else level
    tail = (1 - level) / 2
    return int(binom.ppf(tail, n, p0)), int(binom.ppf(1 - tail, n, p0))


def oos_win_rate(pool: pd.DataFrame, *, threshold: float) -> float:
    """Hit rate of the out-of-sample events the champion would have taken."""
    taken = pool[pool["p_adj"] >= threshold]
    if taken.empty:
        raise ValueError("no out-of-sample event at or above the threshold")
    return float(taken["label"].mean())


def champion_oos(*, registry_root=None) -> tuple[str, float]:
    """The champion's version string (`<model>/<version>`) and its out-of-sample win rate."""
    from decision.analogs import POOL_FILE
    from models import registry
    champion = registry.read_champion(root=registry_root)
    root = registry_root or config.REGISTRY_DIR
    pool = pd.read_parquet(root / champion.model_name / champion.version / POOL_FILE)
    return f"{champion.model_name}/{champion.version}", oos_win_rate(pool, threshold=champion.threshold)


def pending_retrain(store) -> dict | None:
    rows = store.query("SELECT * FROM drift_checks WHERE retrain_queued = 1 AND retrain_run_id IS NULL "
                       "ORDER BY checked_at LIMIT 1")
    return rows[0] if rows else None


def mark_retrain_done(store, check: Mapping, *, run_id: str) -> None:
    store.write_drift_check({**check, "retrain_run_id": run_id})


def check_drift(*, store, now: datetime | None = None, champion_version: str | None = None,
                oos_win_rate: float | None = None, registry_root=None) -> DriftCheck | None:
    """None below DRIFT_MIN_TRADES closures under the champion; otherwise the check, saved."""
    if champion_version is None or oos_win_rate is None:
        champion_version, oos_win_rate = champion_oos(registry_root=registry_root)
    rows = store.query("SELECT outcome FROM learning_log WHERE model_version = ?", (champion_version,))
    n = len(rows)
    if n < config.DRIFT_MIN_TRADES:
        return None
    wins = sum(r["outcome"] == "target" for r in rows)
    low, high = win_interval(n, oos_win_rate)
    drifted = wins < low
    queued = drifted and pending_retrain(store) is None
    now = now or datetime.now(IST)
    check = DriftCheck(now.isoformat(), champion_version, n, wins, float(oos_win_rate), low, high,
                       drifted, queued)
    store.write_drift_check(check.to_record())
    return check
