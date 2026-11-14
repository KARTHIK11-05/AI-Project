"""Task 2.9: the LSTM contender (TRD 9.1, D38)."""
import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import config
from conftest import FakeReader, synthetic_ohlcv
from features.ml_features import sequence_features
from models.base import SetupModel
from models.contenders.lstm import LstmContender
from models.registry import CONTENDERS, contender_class

pytestmark = pytest.mark.phase2

TICKERS = [f"S{i}.NS" for i in range(8)]
N = 900
ASOF = pd.Timestamp("2030-01-01")


@pytest.fixture(scope="module")
def frames():
    return {t: synthetic_ohlcv(n=N, seed=60 + i, vol=0.02) for i, t in enumerate(TICKERS)}


@pytest.fixture(scope="module")
def planted(frames):
    """Events every 3 days; label 1 when the close rose from day -60 to day -30 of the
    window: a fact deep inside the sequence, not on its last day."""
    rows = []
    for t, f in frames.items():
        c = f["close"].to_numpy()
        for i in range(120, N, 3):
            rows.append({"event_id": f"{t}:{f.index[i]:%Y-%m-%d}", "ticker": t,
                         "signal_date": f.index[i], "label": int(c[i - 30] > c[i - 59])})
    events = pd.DataFrame(rows).sort_values(["signal_date", "ticker"]).reset_index(drop=True)
    return events


def _model(frames, **kw):
    return LstmContender(reader=FakeReader(frames), **kw)


def test_registered_and_a_setup_model():
    assert CONTENDERS["lstm"] == "models.contenders.lstm:LstmContender"
    assert contender_class("lstm") is LstmContender
    assert isinstance(LstmContender(), SetupModel)
    assert len(config.SEQUENCE_FEATURES) == 20 and config.SEQUENCE_DAYS == 60


def test_sequence_window_ends_at_signal_date(frames):
    """Each event's window is the SEQUENCE_DAYS rows of `sequence_features` ending on its
    signal date, from prices read up to that date; a short history is padded with NaN at
    the start."""
    reader = FakeReader(frames)
    model = LstmContender(reader=reader)
    f = frames["S0.NS"]
    events = pd.DataFrame({"event_id": ["a", "b"], "ticker": ["S0.NS", "S0.NS"],
                           "signal_date": [f.index[500], f.index[30]]})
    X = model.sequences(events)
    assert X.shape == (2, config.SEQUENCE_DAYS, len(config.SEQUENCE_FEATURES))
    cut = sequence_features(f.loc[:f.index[500]]).to_numpy()
    np.testing.assert_array_equal(X[0], cut[-config.SEQUENCE_DAYS:])
    early = sequence_features(f.loc[:f.index[30]]).to_numpy()
    assert np.isnan(X[1][:config.SEQUENCE_DAYS - 31]).all()
    np.testing.assert_array_equal(X[1][-31:], early)
    assert all(pd.Timestamp(end) <= f.index[500] for _, end, _ in reader.calls)


def test_sequences_read_each_ticker_once_up_to_its_latest_signal(frames):
    reader = FakeReader(frames)
    f = frames["S1.NS"]
    events = pd.DataFrame({"event_id": list("abc"), "ticker": ["S1.NS", "S1.NS", "S2.NS"],
                           "signal_date": [f.index[400], f.index[450], f.index[420]]})
    LstmContender(reader=reader).sequences(events)
    assert sorted((t, pd.Timestamp(e)) for t, e, _ in reader.calls) == [
        ("S1.NS", f.index[450]), ("S2.NS", f.index[420])]


def test_unreadable_ticker_gives_an_empty_window(frames):
    events = pd.DataFrame({"event_id": ["x"], "ticker": ["NOPE.NS"],
                           "signal_date": [frames["S0.NS"].index[300]]})
    assert np.isnan(LstmContender(reader=FakeReader(frames)).sequences(events)).all()


def test_normalisation_fitted_on_training_events_only(frames, planted):
    train, test = planted.iloc[:300], planted.iloc[300:400]
    model = _model(frames)
    model.fit(train, ASOF)
    X = model.sequences(train).reshape(-1, len(config.SEQUENCE_FEATURES))
    np.testing.assert_allclose(model.mean, np.nanmean(X, axis=0))
    np.testing.assert_allclose(model.std, np.nanstd(X, axis=0))
    before = (model.mean.copy(), model.std.copy())
    model.predict_proba(test)
    np.testing.assert_array_equal(model.mean, before[0])
    np.testing.assert_array_equal(model.std, before[1])
    raw = model.sequences(test)
    Z = model.normalise(raw)
    assert np.isfinite(Z).all() and np.abs(Z).max() <= config.LSTM_CLIP
    expected = np.clip(np.nan_to_num((raw - model.mean) / model.std, nan=0.0),
                       -config.LSTM_CLIP, config.LSTM_CLIP)
    np.testing.assert_allclose(Z, expected)
    Zt = model.normalise(model.sequences(train)).reshape(-1, X.shape[1])
    assert np.abs(Zt.mean(axis=0)).max() < 0.5        # centred on the training windows


def test_lstm_learns_planted_sequence_signal(frames, planted):
    cut = int(len(planted) * 0.7)
    train, test = planted.iloc[:cut], planted.iloc[cut:]
    model = _model(frames, hidden=32, learning_rate=0.005)
    model.fit(train, ASOF)
    proba = model.predict_proba(test.drop(columns=["label"]))
    assert roc_auc_score(test["label"], proba) > 0.75
    assert proba.index.equals(test.index) and proba.dtype == "float64"


def test_three_seeds_averaged(frames, planted):
    model = _model(frames)
    model.fit(planted.iloc[:200], ASOF)
    assert config.LSTM_SEEDS == 3 and model.seeds == [config.SEED, config.SEED + 1, config.SEED + 2]
    test = planted.iloc[200:260]
    members = model.member_proba(test)
    assert members.shape == (len(test), 3)
    assert not np.allclose(members[:, 0], members[:, 1])
    np.testing.assert_allclose(model.predict_proba(test).to_numpy(), members.mean(axis=1))


def test_lstm_search_space_matches_trd():
    """Layers 1-2, hidden size 32-64, dropout and learning rate."""
    assert [s[0] for s in config.LSTM_SEARCH] == ["layers", "hidden", "dropout", "learning_rate"]
    ranges = {n: (lo, hi, k) for n, lo, hi, k in config.LSTM_SEARCH}
    assert ranges["layers"][:2] == (1, 2) and ranges["hidden"][:2] == (32, 64)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=config.SEED))
    for _ in range(10):
        trial = study.ask()
        params = LstmContender.search_space(trial)
        assert list(params) == list(ranges)
        for name, (lo, hi, kind) in ranges.items():
            assert lo <= params[name] <= hi and isinstance(params[name], int) == (kind == "int")
        study.tell(trial, 0.0)
    assert LstmContender(**params).params == params
    assert LstmContender().params == dict(config.LSTM_DEFAULTS)
    with pytest.raises(TypeError, match="epochs"):
        LstmContender(epochs=3)


def test_each_parameter_shapes_the_network(frames, planted):
    small, big = _model(frames, layers=1, hidden=32), _model(frames, layers=2, hidden=64)
    for m in (small, big):
        m.fit(planted.iloc[:100], ASOF)
    n_small = sum(p.numel() for p in small.nets[0].parameters())
    n_big = sum(p.numel() for p in big.nets[0].parameters())
    assert n_big > n_small
    assert big.nets[0].lstm.num_layers == 2 and big.nets[0].lstm.hidden_size == 64


def test_lstm_cpu_deterministic(frames, planted):
    a, b = _model(frames, dropout=0.3), _model(frames, dropout=0.3)
    a.fit(planted.iloc[:200], ASOF)
    b.fit(planted.iloc[:200], ASOF)
    test = planted.iloc[200:260]
    pd.testing.assert_series_equal(a.predict_proba(test), b.predict_proba(test))


def test_predict_before_fit_raises(frames, planted):
    with pytest.raises(RuntimeError, match="fit"):
        _model(frames).predict_proba(planted.iloc[:5])


def test_save_load_round_trip(frames, planted, tmp_path, monkeypatch):
    model = _model(frames, layers=2, hidden=40)
    model.fit(planted.iloc[:150], ASOF)
    model.save(tmp_path / "m")
    monkeypatch.setattr(config, "SEED", config.SEED + 100)      # the saved seeds still hold
    loaded = LstmContender.load(tmp_path / "m")
    loaded.reader = FakeReader(frames)
    assert loaded.params == model.params and loaded.seeds == model.seeds
    test = planted.iloc[150:200]
    pd.testing.assert_series_equal(loaded.predict_proba(test), model.predict_proba(test))
