"""Task 3.1: probability calibration (TRD 10 step 2, D47)."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression

import config
from models import registry
from models.calibration import Calibration, bucket_table, fit_calibration
from research.fold_runs import calibrate_champion, forward_calibration
from research.report import plot_calibration, render_calibration

pytestmark = pytest.mark.phase3

HASH = "cd" * 32
FOLDS = ["fold1", "fold2", "fold3", "fold4"]


def _rows(n, seed, model="xgb", fold="fold1"):
    rng = np.random.default_rng(seed)
    proba = rng.uniform(0.1, 0.6, n)
    label = (rng.uniform(size=n) < proba * 0.8).astype(int)
    return pd.DataFrame({"model": model, "fold": fold, "proba": proba, "label": label,
                         "event_id": [f"{model}{fold}{i}" for i in range(n)]})


def _results():
    parts = [_rows(300, i, fold=f) for i, f in enumerate(FOLDS)]
    parts.append(_rows(300, 10, model="lstm", fold="fold2"))     # another model
    parts.append(_rows(300, 11, fold="holdout"))                  # never fitted on
    return pd.concat(parts, ignore_index=True)


def _write_champion(root, **changes):
    fields = dict(model_name="xgb", version="v1", model_path="xgb/v1/model",
                  calibration_path=None, threshold=None, quadrant_medians=None,
                  trained_through="2024-12-31", event_table_hash=HASH)
    registry.write_champion(registry.Champion(**{**fields, **changes}), root=root)


def test_calibration_fitted_on_oos_predictions_only(tmp_path):
    root = tmp_path / "registry"
    _write_champion(root)
    results = _results()
    champion, calibration = calibrate_champion(results, {"event_table_hash": HASH},
                                               fold_names=FOLDS, registry_root=root)
    oos = results[(results.model == "xgb") & results.fold.isin(FOLDS)]
    expected = fit_calibration(oos.proba, oos.label)
    assert calibration == expected
    assert calibration.n == len(oos) == 1200
    assert champion.calibration_path == "xgb/v1/calibration.json"
    assert registry.read_champion(root=root) == champion
    assert Calibration.load(root / champion.calibration_path) == expected
    # predictions from another event table are refused
    with pytest.raises(ValueError, match="event table"):
        calibrate_champion(results, {"event_table_hash": "ef" * 32}, fold_names=FOLDS,
                           registry_root=root)
    # a fold list naming the holdout is refused
    with pytest.raises(ValueError, match="holdout"):
        calibrate_champion(results, {"event_table_hash": HASH},
                           fold_names=FOLDS + ["holdout"], registry_root=root)


def test_calibrated_output_monotonic_and_in_unit_interval():
    rows = _rows(2000, 3)
    calibration = fit_calibration(rows.proba, rows.label)
    grid = np.linspace(-0.5, 1.5, 401)              # beyond both ends of the fitted range
    out = calibration.transform(grid)
    assert np.all(np.diff(out) >= 0)
    assert out.min() >= 0 and out.max() <= 1
    assert calibration.transform(pd.Series([0.3], index=["a"])).shape == (1,)


def test_transform_matches_isotonic_regression():
    rows = _rows(1500, 4)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(rows.proba, rows.label)
    grid = np.linspace(0, 1, 997)
    plain = fit_calibration(rows.proba, rows.label, min_step=1)
    np.testing.assert_allclose(plain.transform(grid), iso.predict(grid), atol=1e-12)


def test_every_step_rests_on_min_events():
    # a lone event at the top would get its own 100% step in plain isotonic regression
    rows = _rows(1000, 8)
    p = np.r_[rows.proba.to_numpy(), 0.99]
    y = np.r_[rows.label.to_numpy(), 1]
    assert fit_calibration(p, y, min_step=1).transform([0.99])[0] == 1.0
    cal = fit_calibration(p, y, min_step=100)
    assert cal.transform([0.99])[0] < 0.9
    values, starts = np.unique(np.asarray(cal.y), return_index=True)
    for v in values:                                  # each step's events and their rate
        xs = [x for x, yy in zip(cal.x, cal.y) if yy == v]
        inside = (p >= min(xs)) & (p <= max(xs))
        assert inside.sum() >= 100
        assert y[inside].mean() == pytest.approx(v)
    assert np.all(np.diff(cal.y) >= 0)


def test_calibration_save_load_roundtrip(tmp_path):
    rows = _rows(800, 5)
    calibration = fit_calibration(rows.proba, rows.label)
    path = tmp_path / "x" / "calibration.json"
    calibration.save(path)
    loaded = Calibration.load(path)
    assert loaded == calibration
    grid = np.linspace(0, 1, 101)
    np.testing.assert_array_equal(loaded.transform(grid), calibration.transform(grid))
    data = path.read_bytes()
    assert b"\r\n" not in data
    assert list(json.loads(data)) == sorted(json.loads(data))
    with pytest.raises(ValueError):
        fit_calibration([0.2, 0.4], [0, 2])          # labels must be 0 or 1
    with pytest.raises(ValueError):
        fit_calibration([], [])


def test_calibration_recovers_known_distortion():
    rng = np.random.default_rng(config.SEED)
    true_p = rng.uniform(0.05, 0.95, 40_000)
    label = (rng.uniform(size=true_p.size) < true_p).astype(int)
    raw = true_p ** 2                                # monotone, badly calibrated
    calibration = fit_calibration(raw, label)
    test_p = np.linspace(0.1, 0.9, 81)
    assert np.abs(calibration.transform(test_p ** 2) - test_p).max() < 0.05
    assert np.abs(test_p ** 2 - test_p).max() > 0.2   # the distortion was real


def test_bucket_report_flags_bucket_off_by_more_than_5_points():
    # bucket 0.2-0.3: predicted 0.25, realised 0.31 (6 points off) -> flagged
    # bucket 0.4-0.5: predicted 0.45, realised 0.50 (exactly 5 points) -> passes
    # bucket 0.7-0.8: 10 points off but only 5 trades -> not checked
    def block(p, n, wins):
        return pd.DataFrame({"p": [p] * n, "label": [1] * wins + [0] * (n - wins)})
    rows = pd.concat([block(0.25, 100, 31), block(0.45, 100, 50), block(0.75, 5, 0)],
                     ignore_index=True)
    table = bucket_table(rows.p, rows.label)
    assert list(table.columns) == ["bucket", "low", "high", "n", "mean_predicted", "realised",
                                   "gap_points", "checked", "off"]
    by = table.set_index("bucket")
    assert list(by.index) == ["0.20-0.30", "0.40-0.50", "0.70-0.80"]
    assert by.loc["0.20-0.30", "off"] and by.loc["0.20-0.30", "gap_points"] == pytest.approx(6.0)
    assert not by.loc["0.40-0.50", "off"] and by.loc["0.40-0.50", "checked"]
    assert not by.loc["0.70-0.80", "checked"] and not by.loc["0.70-0.80", "off"]
    assert bucket_table([1.0], [1]).bucket.tolist() == ["0.90-1.00"]   # 1.0 is in the top bucket

    identity = Calibration(x=(0.0, 1.0), y=(0.0, 1.0), n=205)
    text = render_calibration(identity, champion=_champion_obj(),
                              forward=rows.rename(columns={"p": "proba"}),
                              holdout=rows.rename(columns={"p": "proba"}), universe_date="2026-11-13")
    assert "0.20-0.30" in text and "**off**" in text
    assert "buckets more than 5 points from their realised rate: 2" in text


def _champion_obj():
    return registry.Champion(model_name="xgb", version="v1", model_path="xgb/v1/model",
                             calibration_path="xgb/v1/calibration.json", threshold=None,
                             quadrant_medians=None, trained_through="2024-12-31",
                             event_table_hash=HASH)


def test_forward_check_fits_only_on_earlier_folds():
    results = _results()
    forward = forward_calibration(results[results.model == "xgb"], FOLDS)
    assert sorted(forward.fold.unique()) == ["fold2", "fold3", "fold4"]
    fold3 = forward[forward.fold == "fold3"]
    earlier = results[(results.model == "xgb") & results.fold.isin(["fold1", "fold2"])]
    expected = fit_calibration(earlier.proba, earlier.label).transform(fold3.raw)
    np.testing.assert_array_equal(fold3.proba.to_numpy(), expected)


def test_calibration_report_deterministic(tmp_path):
    rows = _rows(600, 6)
    calibration = fit_calibration(rows.proba, rows.label)
    kwargs = dict(champion=_champion_obj(), forward=rows, holdout=_rows(300, 7), universe_date="2026-11-13")
    assert render_calibration(calibration, **kwargs) == render_calibration(calibration, **kwargs)
    a = plot_calibration(calibration, rows, _rows(300, 7), tmp_path / "a.png")
    b = plot_calibration(calibration, rows, _rows(300, 7), tmp_path / "b.png")
    assert a.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert a.read_bytes() == b.read_bytes()
