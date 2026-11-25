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
`pending_retrain` and `mark_retrain_done` serve the retrain job.

`retrain` (Task 5.4, D76) rebuilds the event table, scores the champion's saved results on
the newest test fold, refits the champion's model type as a challenger through
`research.bakeoff.run_bakeoff` on that fold and saves it in the registry. The challenger is
promoted only when its expectancy is higher and its interval's low end is not below the
champion's; promotion recalibrates it and gives it a new analog pool, threshold and
quadrant medians. Every run writes `retrain_log`. The holdout and the frozen parameters
are read, never written.

This module imports no model library (rule 4).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import binom

import config
from core.calendar import IST
from models import registry
from research.bakeoff import PerFold, load_results, run_bakeoff
from research.harness import month_block_bootstrap

log = logging.getLogger(__name__)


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


# --- Retrain and promotion (Task 5.4, TRD 12.3, D76) ---------------------------------------

TRIGGERS = ("quarterly", "drift", "manual")


@dataclass(frozen=True)
class Score:
    version: str                 # "<model>/<version>"
    expectancy: float            # mean R of the trades taken on the newest test fold
    ci_low: float                # month-block bootstrap interval of that mean
    ci_high: float
    trades: int


@dataclass(frozen=True)
class RetrainResult:
    run_id: str
    trigger: str
    champion: Score | None
    challenger: Score | None
    promoted: bool
    error: str | None = None


def score_trades(version: str, rows: pd.DataFrame) -> Score:
    """Expectancy and its BOOTSTRAP_LEVEL interval over the taken rows of bake-off results."""
    taken = rows[rows["taken"].astype(bool)]
    if taken.empty:
        nan = float("nan")
        return Score(version, nan, nan, nan, 0)
    draws = month_block_bootstrap(taken["r_multiple"], taken["signal_date"])
    tail = (1 - config.BOOTSTRAP_LEVEL) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return Score(version, float(taken["r_multiple"].mean()), float(low), float(high), len(taken))


def should_promote(champion: Score, challenger: Score) -> bool:
    """Higher expectancy on the newest test fold, and an interval whose low end is not below
    the champion's (TRD 12.3 step 4)."""
    return bool(challenger.expectancy > champion.expectancy and challenger.ci_low >= champion.ci_low)


def promote_challenger(challenger: Score, *, table_hash: str, trained_through: str,
                       registry_root=None, recalibrate: Callable[[], object],
                       measure_delta: Callable[[], object], complete: Callable[[], object]):
    """Names the challenger in `champion.json` (no calibration, threshold or medians yet),
    then recalibrates it, measures its SMC delta and completes it with its analog pool,
    threshold and quadrant medians: the Phase 3 steps, in order."""
    name, version = challenger.version.split("/")
    registry.write_champion(registry.Champion(
        model_name=name, version=version, model_path=f"{name}/{version}/{registry.MODEL_FILE}",
        calibration_path=None, threshold=None, quadrant_medians=None,
        trained_through=trained_through, event_table_hash=table_hash), root=registry_root)
    recalibrate()
    measure_delta()
    complete()
    return registry.read_champion(root=registry_root)


class BakeoffSteps:
    """The real retrain: rebuild the event table to today, score the champion's saved
    out-of-sample results on the newest test fold, refit the champion's model type as a
    challenger through `run_bakeoff` on that fold with its frozen parameters, and save it as
    a new registry version. Hours of work; it runs quarterly or on drift."""

    def __init__(self, *, reader=None, registry_root=None, today: date | None = None):
        self.reader, self.root = reader, registry_root
        self.today = today or datetime.now(IST).date()
        self.results = None

    def _fold(self):
        from research.harness import make_folds
        return make_folds(reader=self.reader)[-1]           # newest test fold, never the holdout

    def build_events(self):
        from research.baseline import build_events
        folder = Path(self.root or config.REGISTRY_DIR) / "retrain"
        folder.mkdir(parents=True, exist_ok=True)
        return build_events(folder / "events.parquet", asof=self.today, reader=self.reader)

    def score_champion(self, events) -> Score:
        champion = registry.read_champion(root=self.root)
        results, _ = load_results(Path(config.REPORTS_DIR) / "bakeoff_results.parquet")
        rows = results[(results["model"] == champion.model_name)
                       & (results["fold"] == self._fold().name)]
        return score_trades(f"{champion.model_name}/{champion.version}", rows)

    def fit_challenger(self, events) -> Score:
        from research.harness import _fit
        name = registry.read_champion(root=self.root).model_name
        cls = registry.contender_class(name)
        frozen = registry.read_frozen_params(root=self.root)["params"][name]
        fold = self._fold()
        params = frozen[fold.name]
        result = run_bakeoff([PerFold(name, lambda f: cls(reader=self.reader, **params),
                                      {fold.name: params})], events, [fold], reader=self.reader)
        self.results = result.results
        model = cls(reader=self.reader, **frozen["holdout"])
        _fit(model, events, pd.Timestamp(self.today) - pd.Timedelta(days=1))
        version = registry.save_model(model, root=self.root)
        return score_trades(f"{name}/{version}", result.results)

    def promote(self, challenger: Score, events, table_hash: str):
        from decision.analogs import analog_pool, complete_champion
        from decision.smc_confirm import DELTA_FILE, event_statuses, measure_smc_delta
        from research.fold_runs import calibrate_champion
        name, version = challenger.version.split("/")
        fold_names = [self._fold().name]
        results = self.results.assign(model=name)
        folder = Path(self.root or config.REGISTRY_DIR) / name / version
        state: dict = {}

        def recalibrate():
            state["champion"], state["calibration"] = calibrate_champion(
                results, {"event_table_hash": table_hash}, fold_names=fold_names,
                registry_root=self.root)

        def measure_delta():
            state["delta"], _ = measure_smc_delta(events, results, model_name=name,
                                                  fold_names=fold_names, reader=self.reader)
            state["delta"].save(folder / DELTA_FILE)

        def complete():
            rated = events[events["event_id"].isin(results["event_id"])]
            statuses = pd.Series(event_statuses(rated, reader=self.reader).to_numpy(),
                                 index=rated["event_id"])
            pool = analog_pool(results, events, state["calibration"], model_name=name,
                               fold_names=fold_names, delta=state["delta"], statuses=statuses)
            complete_champion(pool, registry_root=self.root)

        through = (pd.Timestamp(self.today) - pd.Timedelta(days=1)).date().isoformat()
        return promote_challenger(challenger, table_hash=table_hash, trained_through=through,
                                  registry_root=self.root, recalibrate=recalibrate,
                                  measure_delta=measure_delta, complete=complete)


def _metric(s: Score | None) -> float | None:
    return None if s is None or s.expectancy != s.expectancy else s.expectancy


def retrain(*, store, trigger: str, now: datetime | None = None, steps=None) -> RetrainResult:
    """One retrain run. Every run, promoted or not and failed or not, writes a `retrain_log`
    row with both versions and both expectancies. `champion.json` changes only on promotion."""
    if trigger not in TRIGGERS:
        raise ValueError(f"trigger must be one of {TRIGGERS}; got {trigger!r}")
    now = now or datetime.now(IST)
    steps = steps or BakeoffSteps(today=now.astimezone(IST).date())
    run_id = f"{now.astimezone(IST):%Y%m%dT%H%M%S}-{trigger}"
    champ = chal = None
    promoted, error = False, None
    try:
        events, table_hash = steps.build_events()
        champ = steps.score_champion(events)
        chal = steps.fit_challenger(events)
        promoted = should_promote(champ, chal)
        if promoted:
            steps.promote(chal, events, table_hash)
    except Exception as exc:
        log.exception("retrain %s failed", run_id)
        error, promoted = f"{type(exc).__name__}: {exc}", False
    store.write_retrain({"run_id": run_id, "trigger": trigger,
                         "champion_version": champ.version if champ else None,
                         "challenger_version": chal.version if chal else None,
                         "champion_metric": _metric(champ), "challenger_metric": _metric(chal),
                         "promoted": int(promoted), "timestamp": now.isoformat()})
    return RetrainResult(run_id, trigger, champ, chal, promoted, error)


def run_pending_retrain(*, store, now: datetime | None = None, steps=None) -> RetrainResult | None:
    """Runs the retrain a drift check queued and marks the check done; None if none is queued."""
    pending = pending_retrain(store)
    if pending is None:
        return None
    result = retrain(store=store, trigger="drift", now=now, steps=steps)
    mark_retrain_done(store, pending, run_id=result.run_id)
    return result
