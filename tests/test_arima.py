"""Task 2.7: the ARIMA contender (TRD 9.1, D36)."""
import numpy as np
import optuna
import pandas as pd
import pytest

import config
from conftest import FakeReader, synthetic_ohlcv
from models.base import SetupModel
from models.contenders import arima as arima_module
from models.contenders.arima import ArimaContender
from models.path_sim import hit_probability, trade_barriers, trailing_log_returns
from models.registry import CONTENDERS, contender_class

pytestmark = pytest.mark.phase2

N = 800


@pytest.fixture(scope="module")
def frames():
    return {"UP.NS": synthetic_ohlcv(n=N, seed=31, drift=0.004, vol=0.01),
            "FLAT.NS": synthetic_ohlcv(n=N, seed=32, drift=0.0, vol=0.01)}


def _events(frames, at=(650,), tickers=("UP.NS", "FLAT.NS")):
    rows = [(t, frames[t].index[i]) for t in tickers for i in at]
    return pd.DataFrame({"event_id": [f"{t}:{d:%Y-%m-%d}" for t, d in rows],
                         "ticker": [t for t, _ in rows], "signal_date": [d for _, d in rows]})


def _fitted(frames, reader=None, **kw):
    model = ArimaContender(reader=reader or FakeReader(frames), **kw)
    model.fit(pd.DataFrame({"label": [1, 0, 0, 0, 1]}), pd.Timestamp("2012-01-01"))
    return model


def test_registered_and_a_setup_model():
    assert CONTENDERS["arima"] == "models.contenders.arima:ArimaContender"
    assert contender_class("arima") is ArimaContender
    assert isinstance(ArimaContender(), SetupModel)


def test_arima_recovers_positive_drift_on_synthetic_series():
    rng = np.random.default_rng(3)
    returns = pd.Series(0.003 + rng.normal(0, 0.01, 500))
    mu, sigma, df = ArimaContender().path(returns)
    assert mu.shape == sigma.shape == (config.LABEL_WINDOW_DAYS,) and df is None
    assert mu.mean() == pytest.approx(0.003, abs=0.0015)
    flat = pd.Series(rng.normal(0, 0.01, 500))
    assert abs(ArimaContender().path(flat)[0].mean()) < 0.0015


def test_drift_raises_the_probability(frames):
    proba = _fitted(frames).predict_proba(_events(frames))
    assert proba.iloc[0] > proba.iloc[1] + 0.2          # trending stock vs flat one


def test_arima_uses_garch_variance(frames, monkeypatch):
    """The volatility path is a zero-mean GARCH(1,1) fit to the ARIMA residuals over the
    same trailing returns; the probability is the simulation with the ARIMA mean."""
    seen = []
    real = arima_module.garch_variance_path

    def spy(residuals, horizon, dist):
        seen.append((np.asarray(residuals, dtype=float), horizon, dist))
        return real(residuals, horizon, dist)

    monkeypatch.setattr(arima_module, "garch_variance_path", spy)
    model = _fitted(frames)
    events = _events(frames, tickers=("UP.NS",))
    p = model.predict_proba(events).iloc[0]
    (residuals, horizon, dist), = seen
    day = events["signal_date"].iloc[0]
    returns = trailing_log_returns(frames["UP.NS"], day, config.GARCH_WINDOW)
    fc = arima_module.AutoARIMA(max_p=model.params["max_p"], max_q=model.params["max_q"],
                                seasonal=False).forecast(y=returns.to_numpy(), h=60, fitted=True)
    expected = returns.to_numpy() - fc["fitted"]
    assert np.allclose(residuals, expected[np.isfinite(expected)])
    assert horizon == config.LABEL_WINDOW_DAYS and dist == "normal"
    sigma, _ = real(residuals, horizon, dist)
    up, down = trade_barriers(frames["UP.NS"].loc[:day], day)
    assert p == hit_probability(sigma, up, down, mu=fc["mean"])


def test_arima_reads_nothing_after_signal_date(frames):
    reader = FakeReader(frames)
    events = _events(frames, at=(600, 700))
    _fitted(frames, reader=reader).predict_proba(events)
    assert reader.calls
    for ticker, end, asof in reader.calls:
        assert pd.Timestamp(end) == pd.Timestamp(asof)
        assert any(pd.Timestamp(end) == d for d in events["signal_date"])
    # a series cut at the signal date gives the same probability
    cut = {t: f.loc[:events["signal_date"].max()] for t, f in frames.items()}
    pd.testing.assert_series_equal(_fitted(cut).predict_proba(events),
                                   _fitted(frames).predict_proba(events))


def test_arima_short_history_returns_fallback_probability(frames):
    proba = _fitted(frames).predict_proba(_events(frames, at=(50, 300)))
    assert (proba == 0.4).all()


def test_failed_fit_falls_back(frames, monkeypatch):
    class Broken:
        def __init__(self, **kw):
            pass

        def forecast(self, **kw):
            raise ValueError("no stationary model")

    monkeypatch.setattr(arima_module, "AutoARIMA", Broken)
    assert (_fitted(frames).predict_proba(_events(frames)) == 0.4).all()


def test_order_search_bounds_are_tuned():
    assert [s[0] for s in config.ARIMA_SEARCH] == ["max_p", "max_q"]
    assert ArimaContender().params == dict(config.ARIMA_DEFAULTS)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=config.SEED))
    for _ in range(10):
        trial = study.ask()
        params = ArimaContender.search_space(trial)
        for name, lo, hi, _ in config.ARIMA_SEARCH:
            assert isinstance(params[name], int) and lo <= params[name] <= hi
        study.tell(trial, 0.0)
    assert ArimaContender(**params).params == params
    with pytest.raises(TypeError, match="max_d"):
        ArimaContender(max_d=3)


def test_order_bounds_reach_autoarima(monkeypatch):
    seen = []
    real = arima_module.AutoARIMA
    monkeypatch.setattr(arima_module, "AutoARIMA", lambda **kw: seen.append(kw) or real(**kw))
    ArimaContender(max_p=1, max_q=2).path(pd.Series(np.random.default_rng(1).normal(0, 0.01, 500)))
    assert seen == [{"max_p": 1, "max_q": 2, "seasonal": False}]


def test_save_load_round_trip(frames, tmp_path):
    model = _fitted(frames, max_p=2, max_q=1)
    model.save(tmp_path / "m")
    loaded = ArimaContender.load(tmp_path / "m")
    assert loaded.params == {"max_p": 2, "max_q": 1} and loaded.hit_rate == 0.4
    loaded.reader = FakeReader(frames)
    events = _events(frames)
    pd.testing.assert_series_equal(loaded.predict_proba(events), model.predict_proba(events))
