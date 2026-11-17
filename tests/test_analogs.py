"""Task 3.3: analogs, quadrant medians and the complete champion.json (TRD 10 steps 4-5, D49)."""
import json

import numpy as np
import pandas as pd
import pytest

import config
from decision.analogs import (POOL_FILE, SETUP_TYPE, AnalogEstimate, analog_pool, complete_champion,
                              estimate, find_analogs, historical_medians, quadrant)
from models import registry
from models.calibration import Calibration
from research.harness import choose_threshold

pytestmark = pytest.mark.phase3

HASH = "cd" * 32
FOLDS = ["fold1", "fold2", "fold3", "fold4"]


def _pool(n=600, seed=0, setup=SETUP_TYPE, start="2017-01-02"):
    rng = np.random.default_rng(seed)
    signal = pd.bdate_range(start, periods=n)
    days = rng.integers(3, 60, n)
    label = (rng.uniform(size=n) < 0.35).astype(int)
    return pd.DataFrame({
        "event_id": [f"T{i}.NS:{d.date()}" for i, d in enumerate(signal)],
        "signal_date": signal, "exit_date": signal + pd.to_timedelta(days * 7 // 5, unit="D"),
        "setup_type": setup, "p_raw": rng.uniform(0.2, 0.5, n),
        "p_cal": np.round(rng.uniform(0.25, 0.55, n), 3), "label": label,
        "r_multiple": np.where(label == 1, 3.0, -1.0), "days_held": days,
        "return_pct": np.where(label == 1, 13.0, -4.5) + rng.normal(0, 1, n)})


def test_analogs_use_200_nearest_by_p_cal_and_setup_type():
    pool = pd.concat([_pool(600), _pool(150, seed=1, setup="breakout").assign(p_cal=0.40)],
                     ignore_index=True)
    asof = pd.Timestamp("2030-01-01")
    found = find_analogs(pool, 0.40, asof)
    assert len(found) == config.ANALOG_COUNT == 200
    assert (found["setup_type"] == SETUP_TYPE).all()
    same = pool[pool.setup_type == SETUP_TYPE]
    rest = same[~same.event_id.isin(found.event_id)]
    # equal distances count as ties (rounded to 1e-12); then the most recent wins
    assert (found.p_cal - 0.40).abs().max() <= (rest.p_cal - 0.40).abs().min() + 1e-12
    assert find_analogs(pool, 0.40, asof, setup_type="breakout").shape[0] == 150
    # ties in p_cal go to the most recent events
    tied = _pool(300).assign(p_cal=0.36)
    picked = find_analogs(tied, 0.36, asof)
    assert picked.signal_date.min() > tied.signal_date.sort_values().iloc[99]
    assert find_analogs(tied, 0.36, asof).equals(picked)


def test_predicted_roi_is_mean_realised_return():
    rows = _pool(50)
    est = estimate(rows)
    assert est.predicted_roi_pct == pytest.approx(rows.return_pct.mean())
    assert est.n == 50


def test_expected_days_is_median_among_winners():
    rows = _pool(50)
    rows.loc[rows.label == 0, "days_held"] = 1000            # losers must not count
    est = estimate(rows)
    assert est.expected_days == pytest.approx(rows.loc[rows.label == 1, "days_held"].median())
    assert est.winners == int(rows.label.sum())
    none = estimate(rows.assign(label=0))
    assert none.winners == 0 and np.isnan(none.expected_days)


def test_analogs_exclude_events_after_asof():
    pool = _pool(400)
    asof = pool.signal_date.iloc[250]
    found = find_analogs(pool, 0.40, asof)
    assert (found.exit_date <= asof).all()                  # outcome known by the as-of date
    unresolved = pool[(pool.signal_date <= asof) & (pool.exit_date > asof)]
    assert not found.event_id.isin(unresolved.event_id).any()
    assert len(find_analogs(pool, 0.40, pool.signal_date.iloc[0])) == 0


def test_quadrant_labels_at_median_boundaries():
    med = {"expected_days": 20.0, "predicted_roi_pct": 2.0}
    assert quadrant(2.0, 20.0, med) == "less time, high ROI"     # equality on both
    assert quadrant(1.99, 20.0, med) == "less time, low ROI"
    assert quadrant(2.0, 20.01, med) == "more time, high ROI"
    assert quadrant(-1.0, 45.0, med) == "more time, low ROI"
    assert quadrant(3.0, float("nan"), med) == "more time, high ROI"   # no winners among analogs


def test_historical_medians_use_each_events_own_asof():
    pool = _pool(500)
    med = historical_medians(pool)
    assert set(med) == {"expected_days", "predicted_roi_pct"}
    first = pool.iloc[[0]]
    assert len(find_analogs(pool, float(first.p_cal.iloc[0]), first.signal_date.iloc[0])) == 0
    estimates = []
    for row in pool.itertuples():
        found = find_analogs(pool, row.p_cal, row.signal_date)
        if len(found):
            estimates.append(estimate(found))
    assert med["predicted_roi_pct"] == pytest.approx(np.median([e.predicted_roi_pct for e in estimates]))
    days = [e.expected_days for e in estimates if not np.isnan(e.expected_days)]
    assert med["expected_days"] == pytest.approx(np.median(days))


def test_analog_pool_from_oos_results_only():
    events = _pool(12).drop(columns=["p_raw", "p_cal", "setup_type"])
    events["ticker"] = events.event_id.str.split(":").str[0]
    results = pd.DataFrame({"event_id": events.event_id.tolist() + [events.event_id[0]],
                            "model": ["xgb"] * 12 + ["lstm"],
                            "fold": ["fold1"] * 5 + ["fold2"] * 5 + ["holdout"] * 2 + ["fold1"],
                            "proba": np.linspace(0.2, 0.5, 13)})
    cal = Calibration(x=(0.2, 0.5), y=(0.3, 0.45), n=10)
    pool = analog_pool(results, events, cal, model_name="xgb", fold_names=FOLDS)
    assert len(pool) == 10 and set(pool.setup_type) == {SETUP_TYPE}
    np.testing.assert_allclose(pool.p_cal, cal.transform(pool.p_raw))
    np.testing.assert_allclose(pool.p_adj, pool.p_cal)          # no SMC delta given
    with pytest.raises(ValueError, match="holdout"):
        analog_pool(results, events, cal, model_name="xgb", fold_names=FOLDS + ["holdout"])


def test_champion_json_complete(tmp_path):
    root = tmp_path / "registry"
    registry.write_champion(registry.Champion(
        model_name="xgb", version="v1", model_path="xgb/v1/model",
        calibration_path="xgb/v1/calibration.json", threshold=None, quadrant_medians=None,
        trained_through="2024-12-31", event_table_hash=HASH), root=root)
    pool = _pool(500).assign(p_adj=lambda d: d.p_cal)
    champion = complete_champion(pool, registry_root=root)
    assert champion.threshold == choose_threshold(pool.p_adj, pool.r_multiple)
    assert champion.quadrant_medians == historical_medians(pool)
    assert registry.read_champion(root=root) == champion
    assert pd.read_parquet(root / "xgb" / "v1" / POOL_FILE).equals(pool.reset_index(drop=True))
    # the committed champion.json is complete
    saved = json.loads((config.REGISTRY_DIR / registry.CHAMPION_FILE).read_text(encoding="utf-8"))
    assert all(saved[f] is not None for f in registry.CHAMPION_FIELDS)
    assert set(saved["quadrant_medians"]) == {"expected_days", "predicted_roi_pct"}


@pytest.mark.integration
def test_champion_scores_fixture_event_end_to_end():
    """Checkpoint 3A: champion.json loads and scores a real event: raw, calibrated and
    adjusted score, analogs and quadrant. Needs the local registry (rebuilt by the bake-off
    and Phase 3 commands) and the event table."""
    from decision.smc_confirm import DELTA_FILE, SmcDelta
    from features.events import load_event_table
    champion = registry.read_champion()
    root = config.REGISTRY_DIR / champion.model_name / champion.version
    model = registry.load_champion()
    events, table_hash = load_event_table()
    assert table_hash == champion.event_table_hash
    event = events[events.event_id == "GSFC.NS:2017-01-02"]
    p_raw = float(model.predict_proba(event).iloc[0])
    calibration = Calibration.load(config.REGISTRY_DIR / champion.calibration_path)
    p_cal = float(calibration.transform([p_raw])[0])
    delta = SmcDelta.load(root / DELTA_FILE)
    p_adj = delta.adjust(p_cal, "confirm")
    pool = pd.read_parquet(root / POOL_FILE)
    found = find_analogs(pool, p_cal, pd.Timestamp("2025-06-30"))
    est = estimate(found)
    label = quadrant(est.predicted_roi_pct, est.expected_days, champion.quadrant_medians)
    assert 0 <= p_raw <= 1 and 0 <= p_cal <= 1 and 0 <= p_adj <= 1
    assert min(calibration.y) <= p_cal <= max(calibration.y)
    assert p_adj == p_cal or delta.scored                # display-only SMC moves nothing
    assert len(found) == config.ANALOG_COUNT and (found.exit_date <= pd.Timestamp("2025-06-30")).all()
    assert np.isfinite(est.predicted_roi_pct) and est.expected_days > 0
    assert label in {"less time, high ROI", "less time, low ROI", "more time, high ROI",
                     "more time, low ROI"}
