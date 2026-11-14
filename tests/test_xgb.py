"""Task 2.5: the XGBoost contender (TRD 9.1, D34)."""
import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import config
from features.events import TRADE_COLUMNS
from models.base import SetupModel
from models.contenders.xgb import XGBContender
from models.registry import CONTENDERS, contender_class

pytestmark = pytest.mark.phase2

FEATURES = list(config.FEATURE_COLUMNS)


def _planted(n, seed, signal=("rsi_14", "ret_20"), noise=0.05):
    """Random features; the label is a planted rule on two of them, flipped for `noise`."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    a, b = signal
    y = ((X[a] + 0.5 * X[b]) > 0).astype("int64")
    flip = rng.uniform(size=n) < noise
    y[flip] = 1 - y[flip]
    out = X.copy()
    out.insert(0, "event_id", [f"T:{i}" for i in range(n)])
    out["label"] = y
    out["r_multiple"] = np.where(y == 1, 2.9, -1.1)
    return out


def _hidden(events):
    return events.drop(columns=[c for c in TRADE_COLUMNS if c in events.columns])


ASOF = pd.Timestamp("2020-01-01")


def test_registered_and_a_setup_model():
    assert CONTENDERS["xgb"] == "models.contenders.xgb:XGBContender"
    assert contender_class("xgb") is XGBContender
    assert isinstance(XGBContender(), SetupModel) and XGBContender.name == "xgb"


def test_xgb_learns_separable_synthetic_events():
    train, test = _planted(3000, 1), _planted(1500, 2)
    model = XGBContender()
    model.fit(train, ASOF)
    proba = model.predict_proba(_hidden(test))
    assert roc_auc_score(test["label"], proba) > 0.9
    assert proba.index.equals(test.index) and proba.dtype == "float64"


def test_xgb_uses_only_frozen_feature_columns():
    """Extra columns (a leak copied from the label, the trade columns) are ignored and the
    column order does not matter; the booster sees FEATURE_COLUMNS in config order."""
    train, test = _planted(800, 3), _planted(300, 4)
    base = XGBContender()
    base.fit(train, ASOF)
    leaky = train.assign(leak=train["label"], outcome="target", days_held=3)
    other = XGBContender()
    other.fit(leaky[leaky.columns[::-1]], ASOF)
    assert other.columns == FEATURES == base.columns
    p1 = base.predict_proba(_hidden(test))
    shown = _hidden(test).assign(leak=test["label"])
    p2 = other.predict_proba(shown[shown.columns[::-1]])
    pd.testing.assert_series_equal(p1, p2)


def test_xgb_needs_every_feature_column():
    model = XGBContender()
    with pytest.raises(KeyError, match="rsi_14"):
        model.fit(_planted(200, 5).drop(columns=["rsi_14"]), ASOF)


def test_xgb_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="fit"):
        XGBContender().predict_proba(_hidden(_planted(10, 6)))


def test_xgb_search_space_matches_trd():
    """Depth, learning rate, trees, subsampling and class weight, over the config ranges."""
    names = [s[0] for s in config.XGB_SEARCH]
    assert names == ["max_depth", "learning_rate", "n_estimators", "subsample",
                     "scale_pos_weight"]
    assert [d[0] for d in config.XGB_DEFAULTS] == names
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=config.SEED))
    for _ in range(20):
        trial = study.ask()
        params = XGBContender.search_space(trial)
        assert list(params) == names
        for name, lo, hi, kind in config.XGB_SEARCH:
            assert lo <= params[name] <= hi
            assert isinstance(params[name], int) == (kind == "int")
            dist = trial.distributions[name]
            assert (dist.low, dist.high) == (lo, hi)
            assert dist.log == (kind == "log")
        study.tell(trial, 0.0)
    model = XGBContender(**params)
    assert model.params == params


def test_xgb_defaults_come_from_config():
    assert XGBContender().params == dict(config.XGB_DEFAULTS)


def test_xgb_with_and_without_garch_feature_flag():
    """The ablation variant drops `garch_vol_20` and says so in its name; a signal planted
    only in that column is learned with the flag on and invisible with it off."""
    train, test = _planted(3000, 7, signal=("garch_vol_20", "garch_vol_20"), noise=0.0), \
        _planted(1000, 8, signal=("garch_vol_20", "garch_vol_20"), noise=0.0)
    with_g, without = XGBContender(), XGBContender(use_garch=False)
    assert (with_g.name, without.name) == ("xgb", "xgb_no_garch")
    with_g.fit(train, ASOF)
    without.fit(train, ASOF)
    assert "garch_vol_20" in with_g.columns and "garch_vol_20" not in without.columns
    assert without.columns == [c for c in FEATURES if c != "garch_vol_20"]
    assert roc_auc_score(test["label"], with_g.predict_proba(_hidden(test))) > 0.95
    assert roc_auc_score(test["label"], without.predict_proba(_hidden(test))) < 0.6
    scrambled = _hidden(test).assign(garch_vol_20=0.0)
    pd.testing.assert_series_equal(without.predict_proba(scrambled),
                                   without.predict_proba(_hidden(test)))


def test_xgb_save_load_keeps_flag_and_params(tmp_path):
    model = XGBContender(use_garch=False, max_depth=3, learning_rate=0.1, n_estimators=50,
                         subsample=0.9, scale_pos_weight=2.0)
    model.fit(_planted(400, 9), ASOF)
    model.save(tmp_path / "m")
    loaded = XGBContender.load(tmp_path / "m")
    assert loaded.name == "xgb_no_garch" and loaded.params == model.params
    test = _hidden(_planted(100, 10))
    pd.testing.assert_series_equal(loaded.predict_proba(test), model.predict_proba(test))


def test_xgb_is_deterministic():
    train, test = _planted(600, 11), _hidden(_planted(200, 12))
    a, b = XGBContender(subsample=0.6), XGBContender(subsample=0.6)
    a.fit(train, ASOF)
    b.fit(train, ASOF)
    pd.testing.assert_series_equal(a.predict_proba(test), b.predict_proba(test))


@pytest.mark.parametrize("name, low, high", [
    ("max_depth", 2, 7), ("learning_rate", 0.02, 0.25), ("n_estimators", 100, 400),
    ("subsample", 0.5, 1.0), ("scale_pos_weight", 0.5, 3.0)])
def test_each_parameter_reaches_the_trees(name, low, high):
    train, test = _planted(800, 13, noise=0.2), _hidden(_planted(200, 14))
    a, b = XGBContender(**{name: low}), XGBContender(**{name: high})
    a.fit(train, ASOF)
    b.fit(train, ASOF)
    assert not np.allclose(a.predict_proba(test), b.predict_proba(test))
    if name == "scale_pos_weight":                    # heavier positives, higher probabilities
        assert b.predict_proba(test).mean() > a.predict_proba(test).mean()


def test_xgb_seed_comes_from_config(monkeypatch):
    train, test = _planted(600, 15, noise=0.2), _hidden(_planted(200, 16))
    a = XGBContender(subsample=0.5)
    a.fit(train, ASOF)
    monkeypatch.setattr(config, "SEED", config.SEED + 1)
    b = XGBContender(subsample=0.5)
    b.fit(train, ASOF)
    assert not np.allclose(a.predict_proba(test), b.predict_proba(test))


def test_xgb_rejects_unknown_parameters():
    with pytest.raises(TypeError, match="colsample"):
        XGBContender(colsample_bytree=0.5)
