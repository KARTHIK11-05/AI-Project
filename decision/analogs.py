"""Historical analogs, the quadrant label and the rest of `champion.json` (TRD 10 step 5,
Task 3.3, D49).

The analog pool is the champion's out-of-sample events in bake-off test folds 1-4 (never
the holdout), each with its raw, calibrated and SMC-adjusted probability and its realised
trade. For a new candidate, `find_analogs` takes the `ANALOG_COUNT` pool events of the same
setup type nearest in calibrated probability whose trade had closed by the as-of date; ties
in distance go to the most recent. Predicted ROI% is their mean realised return; expected
days to target is the median days held among their winners (NaN when none won).

Every event so far comes from one trigger, the support bounce (TRD 7.3), so the setup type
is `SETUP_TYPE` for all of them; the filter is kept so a second trigger gets its own
analogs.

The quadrant compares a candidate with the historical medians of the same two estimates,
each pool event estimated as of its own signal date. The champion's threshold is chosen
with the harness's `choose_threshold` on the pool's adjusted probabilities and R multiples,
since the gate compares it with `p_adj`.

    python -m decision.analogs    # -> <name>/<version>/analog_pool.parquet; threshold and medians in champion.json
"""
from __future__ import annotations

import dataclasses
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config
from models import registry
from research.harness import choose_threshold

SETUP_TYPE = "support_bounce"
POOL_FILE = "analog_pool.parquet"
POOL_COLUMNS = ("event_id", "ticker", "signal_date", "exit_date", "setup_type", "p_raw", "p_cal",
                "p_adj", "label", "r_multiple", "return_pct", "days_held")
MEDIAN_KEYS = ("expected_days", "predicted_roi_pct")


@dataclass(frozen=True)
class AnalogEstimate:
    predicted_roi_pct: float
    expected_days: float          # NaN when no analog reached its target
    n: int
    winners: int


def analog_pool(results: pd.DataFrame, events: pd.DataFrame, calibration, *, model_name: str,
                fold_names: list[str], delta=None, statuses: pd.Series | None = None) -> pd.DataFrame:
    """The champion's out-of-sample events in `fold_names` with their probabilities and
    trades. `delta` (an SmcDelta) and `statuses` (event_id -> status) give p_adj; without
    them p_adj = p_cal."""
    if "holdout" in fold_names:
        raise ValueError("the analog pool holds test folds 1-4 only; the holdout is scored "
                         "once and never fitted on")
    own = results[(results["model"] == model_name) & results["fold"].isin(fold_names)]
    own = own[["event_id", "proba"]].rename(columns={"proba": "p_raw"})
    pool = events.merge(own, on="event_id", how="inner", validate="one_to_one")
    pool["setup_type"] = SETUP_TYPE
    pool["p_cal"] = calibration.transform(pool["p_raw"])
    if delta is not None and statuses is not None:
        status = pool["event_id"].map(statuses)
        pool["p_adj"] = [delta.adjust(p, s) for p, s in zip(pool["p_cal"], status)]
    else:
        pool["p_adj"] = pool["p_cal"]
    pool = pool.sort_values(["signal_date", "event_id"]).reset_index(drop=True)
    return pool[list(POOL_COLUMNS)]


def find_analogs(pool: pd.DataFrame, p_cal: float, asof, *, setup_type: str = SETUP_TYPE,
                 k: int | None = None) -> pd.DataFrame:
    """The `k` (ANALOG_COUNT) nearest pool events by calibrated probability, of the same
    setup type, whose trade closed on or before `asof`; ties go to the most recent."""
    k = config.ANALOG_COUNT if k is None else k
    asof = pd.Timestamp(asof)
    rows = pool[(pool["setup_type"] == setup_type) & (pool["exit_date"] <= asof)]
    if rows.empty:
        return rows
    distance = np.abs(rows["p_cal"].to_numpy(dtype=float) - p_cal)
    order = np.lexsort((rows["event_id"].to_numpy(),
                        -rows["signal_date"].to_numpy().astype("datetime64[ns]").astype(np.int64),
                        np.round(distance, 12)))
    return rows.iloc[order[:k]]


def estimate(analogs: pd.DataFrame) -> AnalogEstimate:
    winners = analogs[analogs["label"] == 1]
    days = float(winners["days_held"].median()) if len(winners) else float("nan")
    return AnalogEstimate(predicted_roi_pct=float(analogs["return_pct"].mean()),
                          expected_days=days, n=len(analogs), winners=len(winners))


def quadrant(predicted_roi_pct: float, expected_days: float, medians: dict) -> str:
    """"less time" at or below the days median (unknown days count as more time); "high
    ROI" at or above the ROI median."""
    less = not math.isnan(expected_days) and expected_days <= medians["expected_days"]
    high = predicted_roi_pct >= medians["predicted_roi_pct"]
    return f"{'less' if less else 'more'} time, {'high' if high else 'low'} ROI"


def historical_medians(pool: pd.DataFrame) -> dict:
    """Medians of predicted ROI% and expected days over the pool, each event estimated from
    the analogs available as of its own signal date."""
    roi, days = [], []
    for p, day, setup in zip(pool["p_cal"], pool["signal_date"], pool["setup_type"]):
        found = find_analogs(pool, float(p), day, setup_type=setup)
        if found.empty:
            continue
        est = estimate(found)
        roi.append(est.predicted_roi_pct)
        if not math.isnan(est.expected_days):
            days.append(est.expected_days)
    if not roi or not days:
        raise ValueError("the analog pool is too small to give historical medians")
    return {"expected_days": float(np.median(days)), "predicted_roi_pct": float(np.median(roi))}


def complete_champion(pool: pd.DataFrame, *, registry_root: Path | None = None) -> registry.Champion:
    """Saves the pool beside the champion's model and writes its threshold (chosen on p_adj)
    and quadrant medians into `champion.json`."""
    champion = registry.read_champion(root=registry_root)
    pool = pool.reset_index(drop=True)
    folder = (registry_root or Path(config.REGISTRY_DIR)) / champion.model_name / champion.version
    folder.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(folder / POOL_FILE, index=False)
    champion = dataclasses.replace(
        champion, threshold=choose_threshold(pool["p_adj"], pool["r_multiple"]),
        quadrant_medians=historical_medians(pool))
    registry.write_champion(champion, root=registry_root)
    return champion


def main(argv: list[str] | None = None) -> int:
    from decision.smc_confirm import DELTA_FILE, SmcDelta, event_statuses
    from features.events import load_event_table
    from models.calibration import Calibration
    from research.bakeoff import load_results
    from research.harness import make_folds
    from data.db import use_research_lake
    use_research_lake()                 # research reads the frozen price snapshot (D81)

    champion = registry.read_champion()
    if champion.calibration_path is None:
        raise SystemExit("calibrate the champion first: python -m research.fold_runs calibrate")
    root = Path(config.REGISTRY_DIR)
    events, table_hash = load_event_table()
    results, meta = load_results(Path(config.REPORTS_DIR) / "bakeoff_results.parquet")
    if table_hash != champion.event_table_hash or meta["event_table_hash"] != table_hash:
        raise SystemExit("event table, bake-off results and champion disagree; rebuild first")
    names = [f.name for f in make_folds()]
    calibration = Calibration.load(root / champion.calibration_path)
    delta = SmcDelta.load(root / champion.model_name / champion.version / DELTA_FILE)
    statuses = None
    if delta.scored:
        ids = results.loc[(results["model"] == champion.model_name)
                          & results["fold"].isin(names), "event_id"]
        rated = events[events["event_id"].isin(ids)]
        statuses = pd.Series(event_statuses(rated).to_numpy(), index=rated["event_id"])
    pool = analog_pool(results, events, calibration, model_name=champion.model_name,
                       fold_names=names, delta=delta, statuses=statuses)
    champion = complete_champion(pool)
    print(f"champion {champion.model_name} {champion.version}: threshold {champion.threshold}, "
          f"medians {champion.quadrant_medians}; pool of {len(pool)} events")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
