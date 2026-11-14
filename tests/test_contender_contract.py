"""Task 2.4: the contract every contender passes (TRD 5.3, 9.1, D32).

Parametrised over `models.registry.CONTENDERS`, so registering a contender adds it here.
The contract: `name` equals the registry key; the constructor takes `reader=None` and the
hyperparameters as keywords; `search_space` is None or a function of an Optuna trial that
returns those keywords; `predict_proba` gives one value in [0, 1] per event, indexed like
its input; save then load (with the reader set again) gives identical predictions; two fits
on the same data give identical predictions; and neither `fit` nor `predict_proba` reads a
price past its as-of date (fit: the fit date; predict: the signal date).
"""
import numpy as np
import optuna
import pandas as pd
import pytest

import config
from conftest import FakeReader
from features import events as ev
from models.base import SetupModel
from models.registry import CONTENDERS, contender_class
from test_events import TICKERS, frames  # noqa: F401  (fixture: synthetic universe)

pytestmark = pytest.mark.phase2

NAMES = sorted(CONTENDERS)


def _trailing_std(returns, horizon):
    return float(returns.std() * horizon ** 0.5 * 100)


class Recording(FakeReader):
    """A FakeReader that keeps every (ticker, end, asof) it was asked for."""


@pytest.fixture(scope="module")
def table(frames):  # noqa: F811
    last = frames[config.BENCHMARK_TICKER].index[-1]
    events = ev.build_event_table(TICKERS, asof=last, reader=FakeReader(frames),
                                  vol_forecast=_trailing_std)
    assert len(events) >= 20
    cut = int(len(events) * 0.6)
    fit, rest = events.iloc[:cut], events.iloc[cut:]
    asof = pd.Timestamp(fit["exit_date"].max())
    rest = rest[rest["signal_date"] > asof]
    assert len(rest) >= 10 and fit["label"].nunique() == 2
    return fit, rest, asof


def _hidden(rows):
    return rows.drop(columns=list(ev.TRADE_COLUMNS))


def _fitted(name, frames, table, reader=None):  # noqa: F811
    fit, _, asof = table
    model = contender_class(name)(reader=reader or FakeReader(frames))
    model.fit(fit.copy(), asof)
    return model


def _predict_by_date(model, rows):
    parts = [model.predict_proba(g.copy()) for _, g in _hidden(rows).groupby("signal_date", sort=True)]
    return pd.concat(parts)


def test_suite_covers_every_registered_contender():
    assert NAMES == sorted(CONTENDERS) and "rule_baseline" in NAMES


@pytest.mark.parametrize("name", NAMES)
def test_contender_exposes_name(name):
    cls = contender_class(name)
    assert cls.name == name
    assert cls(reader=None).name == name
    assert isinstance(cls(reader=None), SetupModel)


@pytest.mark.parametrize("name", NAMES)
def test_search_space_is_none_or_gives_constructor_keywords(name, frames):  # noqa: F811
    cls = contender_class(name)
    assert cls.search_space is None or callable(cls.search_space)
    if cls.search_space is not None:
        trial = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=config.SEED)).ask()
        params = cls.search_space(trial)
        assert isinstance(params, dict) and params
        assert cls(reader=FakeReader(frames), **params).name == name


@pytest.mark.parametrize("name", NAMES)
def test_predict_proba_one_value_per_event_in_unit_interval(name, frames, table):  # noqa: F811
    _, rest, _ = table
    model = _fitted(name, frames, table)
    proba = model.predict_proba(_hidden(rest).copy())
    assert isinstance(proba, pd.Series)
    assert proba.index.equals(rest.index)
    assert proba.dtype == "float64"
    assert proba.notna().all() and ((proba >= 0) & (proba <= 1)).all()


@pytest.mark.parametrize("name", NAMES)
def test_save_then_load_gives_identical_predictions(name, frames, table, tmp_path):  # noqa: F811
    _, rest, _ = table
    model = _fitted(name, frames, table)
    path = tmp_path / "model"
    model.save(path)
    loaded = contender_class(name).load(path)
    if hasattr(loaded, "reader"):
        loaded.reader = FakeReader(frames)
    pd.testing.assert_series_equal(_predict_by_date(loaded, rest), _predict_by_date(model, rest))


@pytest.mark.parametrize("name", NAMES)
def test_fixed_seed_gives_identical_predictions(name, frames, table):  # noqa: F811
    _, rest, _ = table
    first = _predict_by_date(_fitted(name, frames, table), rest)
    second = _predict_by_date(_fitted(name, frames, table), rest)
    pd.testing.assert_series_equal(first, second)
    assert np.isfinite(first).all()


@pytest.mark.parametrize("name", NAMES)
def test_fit_reads_no_data_after_asof(name, frames, table):  # noqa: F811
    _, _, asof = table
    reader = Recording(frames)
    _fitted(name, frames, table, reader=reader)
    late = [c for c in reader.calls
            if pd.Timestamp(c[1]) > asof or pd.Timestamp(c[2]) > asof]
    assert late == []


@pytest.mark.parametrize("name", NAMES)
def test_predict_reads_nothing_after_the_signal_date(name, frames, table):  # noqa: F811
    _, rest, _ = table
    model = _fitted(name, frames, table)
    for day, group in _hidden(rest).groupby("signal_date", sort=True):
        reader = Recording(frames)
        if hasattr(model, "reader"):
            model.reader = reader
        model.predict_proba(group.copy())
        late = [c for c in reader.calls if pd.Timestamp(c[1]) > day or pd.Timestamp(c[2]) > day]
        assert late == [], day
