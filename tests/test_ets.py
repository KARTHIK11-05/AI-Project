"""Task 2.8: the ETS contender (TRD 9.1, D37)."""
from statistics import NormalDist

import numpy as np
import optuna
import pandas as pd
import pytest

import config
from conftest import FakeReader, synthetic_ohlcv
from models.base import SetupModel
from models.contenders import ets as ets_module
from models.contenders.ets import EtsContender
from models.path_sim import hit_probability, trade_barriers
from models.registry import CONTENDERS, contender_class

pytestmark = pytest.mark.phase2

N = 800


@pytest.fixture(scope="module")
def frames():
    return {"UP.NS": synthetic_ohlcv(n=N, seed=41, drift=0.004, vol=0.01),
            "FLAT.NS": synthetic_ohlcv(n=N, seed=42, drift=0.0, vol=0.01)}


def _events(frames, at=(650,), tickers=("UP.NS", "FLAT.NS")):
    rows = [(t, frames[t].index[i]) for t in tickers for i in at]
    return pd.DataFrame({"event_id": [f"{t}:{d:%Y-%m-%d}" for t, d in rows],
                         "ticker": [t for t, _ in rows], "signal_date": [d for _, d in rows]})


def _fitted(frames, reader=None, **kw):
    model = EtsContender(reader=reader or FakeReader(frames), **kw)
    model.fit(pd.DataFrame({"label": [1, 0, 0, 0, 1]}), pd.Timestamp("2012-01-01"))
    return model


def test_registered_and_a_setup_model():
    assert CONTENDERS["ets"] == "models.contenders.ets:EtsContender"
    assert contender_class("ets") is EtsContender
    assert isinstance(EtsContender(), SetupModel)


def test_history_is_trailing_500_log_prices(frames):
    ohlcv = frames["UP.NS"]
    day = ohlcv.index[650]
    h = EtsContender().history(ohlcv, day)
    assert len(h) == config.GARCH_WINDOW and h.index[-1] == day
    assert np.allclose(h, np.log(ohlcv["close"].loc[:day].iloc[-500:]))


def test_ets_trend_series_gives_higher_probability_than_flat(frames):
    proba = _fitted(frames).predict_proba(_events(frames))
    assert proba.iloc[0] > proba.iloc[1] + 0.2


def test_path_comes_from_the_models_own_forecast_and_error_variance(frames):
    """Daily drift = steps of the mean forecast of log price from the last price; daily
    variance = steps of the forecast variance, read off the model's own interval."""
    ohlcv = frames["UP.NS"]
    day = ohlcv.index[650]
    model = EtsContender()
    history = model.history(ohlcv, day)
    mu, sigma, df = model.path(history)
    level = config.ETS_INTERVAL_LEVEL
    fc = ets_module.AutoETS(model="AAN", damped=False).forecast(
        y=history.to_numpy(), h=config.LABEL_WINDOW_DAYS, level=[level])
    z = NormalDist().inv_cdf(0.5 + level / 200)
    sd = (fc[f"hi-{level}"] - fc["mean"]) / z
    assert np.allclose(mu, np.diff(np.r_[history.iloc[-1], fc["mean"]]))
    assert np.allclose(sigma ** 2, np.maximum(np.diff(np.r_[0.0, sd ** 2]), 0.0))
    assert df is None and mu.shape == sigma.shape == (config.LABEL_WINDOW_DAYS,)
    assert mu.mean() == pytest.approx(0.004, abs=0.002)
    assert 0.005 < sigma.mean() < 0.02
    p = _fitted(frames).predict_proba(_events(frames, tickers=("UP.NS",))).iloc[0]
    up, down = trade_barriers(ohlcv.loc[:day], day)
    assert p == hit_probability(sigma, up, down, mu=mu)


def test_ets_model_form_additive_or_damped(monkeypatch):
    assert config.ETS_FORMS == ("additive", "damped") and config.ETS_DEFAULT_FORM == "additive"
    assert EtsContender().form == "additive" and EtsContender(form="damped").form == "damped"
    with pytest.raises(ValueError, match="multiplicative"):
        EtsContender(form="multiplicative")
    trial = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=config.SEED)).ask()
    assert EtsContender.search_space(trial)["form"] in config.ETS_FORMS
    assert trial.distributions["form"].choices == config.ETS_FORMS
    seen = []
    real = ets_module.AutoETS
    monkeypatch.setattr(ets_module, "AutoETS", lambda **kw: seen.append(kw) or real(**kw))
    history = pd.Series(np.log(100) + np.cumsum(np.random.default_rng(2).normal(0.002, 0.01, 500)))
    EtsContender(form="additive").path(history)
    EtsContender(form="damped").path(history)
    assert seen == [{"model": "AAN", "damped": False}, {"model": "AAN", "damped": True}]


def test_ets_reads_nothing_after_signal_date(frames):
    reader = FakeReader(frames)
    events = _events(frames, at=(600, 700))
    _fitted(frames, reader=reader).predict_proba(events)
    assert reader.calls
    for _, end, asof in reader.calls:
        assert pd.Timestamp(end) == pd.Timestamp(asof)
        assert any(pd.Timestamp(end) == d for d in events["signal_date"])
    cut = {t: f.loc[:events["signal_date"].max()] for t, f in frames.items()}
    pd.testing.assert_series_equal(_fitted(cut).predict_proba(events),
                                   _fitted(frames).predict_proba(events))


def test_ets_short_history_returns_fallback_probability(frames):
    proba = _fitted(frames).predict_proba(_events(frames, at=(50, 300)))
    assert (proba == 0.4).all()


def test_failed_fit_falls_back(frames, monkeypatch):
    class Broken:
        def __init__(self, **kw):
            pass

        def forecast(self, **kw):
            raise ValueError("no model")

    monkeypatch.setattr(ets_module, "AutoETS", Broken)
    assert (_fitted(frames).predict_proba(_events(frames)) == 0.4).all()


def test_save_load_round_trip(frames, tmp_path):
    model = _fitted(frames, form="damped")
    model.save(tmp_path / "m")
    loaded = EtsContender.load(tmp_path / "m")
    assert loaded.form == "damped" and loaded.hit_rate == 0.4
    loaded.reader = FakeReader(frames)
    events = _events(frames)
    pd.testing.assert_series_equal(loaded.predict_proba(events), model.predict_proba(events))
