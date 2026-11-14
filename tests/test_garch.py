"""Task 2.6: the zero-drift GARCH(1,1) contender (TRD 9.1, D35)."""
import numpy as np
import optuna
import pandas as pd
import pytest

import config
from conftest import FakeReader, synthetic_ohlcv
from models.base import SetupModel
from models.contenders import garch as garch_module
from models.contenders.garch import GarchContender
from models.path_sim import hit_probability, trade_barriers, trailing_log_returns
from models.registry import CONTENDERS, contender_class
from models.volatility import garch_variance_path

pytestmark = pytest.mark.phase2

N = 900


@pytest.fixture(scope="module")
def frames():
    calm = synthetic_ohlcv(n=N, seed=21, vol=0.01)
    wild = synthetic_ohlcv(n=N, seed=22, vol=0.035)
    return {"CALM.NS": calm, "WILD.NS": wild}


def _events(frames, at=(600, 700, 800), tickers=("CALM.NS", "WILD.NS")):
    rows = [(t, frames[t].index[i]) for t in tickers for i in at]
    return pd.DataFrame({"event_id": [f"{t}:{d:%Y-%m-%d}" for t, d in rows],
                         "ticker": [t for t, _ in rows], "signal_date": [d for _, d in rows]})


def _fitted(frames, **kw):
    model = GarchContender(reader=FakeReader(frames), **kw)
    model.fit(pd.DataFrame({"label": [1, 0, 0, 0, 1]}), pd.Timestamp("2012-01-01"))
    return model


def test_registered_and_a_setup_model():
    assert CONTENDERS["garch"] == "models.contenders.garch:GarchContender"
    assert contender_class("garch") is GarchContender
    assert isinstance(GarchContender(), SetupModel)


def test_garch_uses_trailing_500_returns_ending_at_signal_date(frames, monkeypatch):
    seen = []
    real = garch_module.garch_variance_path

    def spy(returns, horizon, dist):
        seen.append((returns.copy(), horizon, dist))
        return real(returns, horizon, dist)

    monkeypatch.setattr(garch_module, "garch_variance_path", spy)
    reader = FakeReader(frames)
    model = GarchContender(reader=reader)
    model.fit(pd.DataFrame({"label": [1, 0]}), pd.Timestamp("2012-01-01"))
    events = _events(frames, at=(650,), tickers=("CALM.NS",))
    model.predict_proba(events)
    (returns, horizon, dist), = seen
    day = events["signal_date"].iloc[0]
    assert config.GARCH_WINDOW == 500 and len(returns) == 500
    assert returns.index[-1] == day
    pd.testing.assert_series_equal(returns, trailing_log_returns(frames["CALM.NS"], day, 500))
    assert horizon == config.LABEL_WINDOW_DAYS and dist == "normal"
    assert all(pd.Timestamp(end) <= day and pd.Timestamp(asof) <= day
               for _, end, asof in reader.calls)


@pytest.mark.parametrize("dist", ["normal", "t"])
def test_probability_is_the_zero_drift_simulation(frames, dist):
    model = _fitted(frames, dist=dist)
    events = _events(frames)
    proba = model.predict_proba(events)
    for i, row in events.iterrows():
        ohlcv = frames[row.ticker].loc[:row.signal_date]
        returns = trailing_log_returns(ohlcv, row.signal_date, config.GARCH_WINDOW)
        sigma, df = garch_variance_path(returns, config.LABEL_WINDOW_DAYS, dist)
        assert (df is None) == (dist == "normal")
        up, down = trade_barriers(ohlcv, row.signal_date)
        assert proba[i] == hit_probability(sigma, up, down, mu=0.0, df=df)
    assert proba.index.equals(events.index) and ((proba >= 0) & (proba <= 1)).all()


def test_more_volatility_reaches_more_targets(frames):
    """With zero drift the stop is three times nearer than the target, so a calm stock
    rarely reaches the target in 60 days; a wild one more often."""
    proba = _fitted(frames).predict_proba(_events(frames))
    calm, wild = proba[:3].mean(), proba[3:].mean()
    assert wild > calm


def test_garch_distribution_option_normal_or_student_t(frames, monkeypatch):
    assert config.GARCH_DISTS == ("normal", "t") and config.GARCH_DEFAULT_DIST == "normal"
    assert GarchContender().dist == "normal" and GarchContender(dist="t").dist == "t"
    with pytest.raises(ValueError, match="cauchy"):
        GarchContender(dist="cauchy")
    trial = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=config.SEED)).ask()
    assert GarchContender.search_space(trial)["dist"] in ("normal", "t")
    assert trial.distributions["dist"].choices == ("normal", "t")
    seen = []
    real = garch_module.garch_variance_path
    monkeypatch.setattr(garch_module, "garch_variance_path",
                        lambda r, h, d: seen.append(d) or real(r, h, d))
    events = _events(frames, at=(700,), tickers=("WILD.NS",))
    p_t = _fitted(frames, dist="t").predict_proba(events)
    p_n = _fitted(frames, dist="normal").predict_proba(events)
    assert seen == ["t", "normal"] and p_t.iloc[0] != p_n.iloc[0]


def test_garch_variance_path_shapes_and_student_t_df():
    rng = np.random.default_rng(5)
    returns = pd.Series(rng.standard_t(4, 500) * 0.015)
    sigma, df = garch_variance_path(returns, 60, "normal")
    assert sigma.shape == (60,) and (sigma > 0).all() and df is None
    sigma_t, df_t = garch_variance_path(returns, 60, "t")
    assert sigma_t.shape == (60,) and df_t > 2
    assert 0.005 < sigma.mean() < 0.05                          # daily fractions, not percent


def test_short_history_returns_fallback_probability(frames):
    """Fewer than GARCH_WINDOW returns before the signal: the training hit rate."""
    model = _fitted(frames)
    proba = model.predict_proba(_events(frames, at=(100, 400), tickers=("CALM.NS",)))
    assert (proba == 0.4).all()


def test_unreadable_ticker_or_missing_bar_falls_back(frames):
    model = _fitted(frames)
    events = pd.DataFrame({"event_id": ["X:1", "CALM.NS:x"], "ticker": ["NOPE.NS", "CALM.NS"],
                           "signal_date": [frames["CALM.NS"].index[700],
                                           pd.Timestamp("2030-01-05")]})
    assert (model.predict_proba(events) == 0.4).all()


def test_failed_fit_falls_back(frames, monkeypatch):
    def broken(returns, horizon, dist):
        raise ValueError("did not converge")
    monkeypatch.setattr(garch_module, "garch_variance_path", broken)
    assert (_fitted(frames).predict_proba(_events(frames, at=(700,))) == 0.4).all()


def test_fit_needs_events_and_predict_needs_fit(frames):
    with pytest.raises(ValueError):
        GarchContender().fit(pd.DataFrame({"label": []}), pd.Timestamp("2012-01-01"))
    with pytest.raises(RuntimeError, match="fit"):
        GarchContender(reader=FakeReader(frames)).predict_proba(_events(frames))


def test_save_load_round_trip(frames, tmp_path):
    model = _fitted(frames, dist="t")
    model.save(tmp_path / "m")
    loaded = GarchContender.load(tmp_path / "m")
    assert (loaded.dist, loaded.hit_rate) == ("t", 0.4)
    loaded.reader = FakeReader(frames)
    events = _events(frames, at=(700,))
    pd.testing.assert_series_equal(loaded.predict_proba(events), model.predict_proba(events))
