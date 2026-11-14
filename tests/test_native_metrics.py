"""Task 2.10: native forecasting metrics and the GARCH ablation (PRD 4, TRD 9.2, D40)."""
import math

import numpy as np
import pandas as pd
import pytest

import config
from conftest import FakeReader, synthetic_ohlcv
from models.contenders.arima import ArimaContender
from models.contenders.ets import EtsContender
from models.contenders.garch import GarchContender
from research.native_metrics import (FORECAST_COLUMNS, forecast_rows, garch_ablation,
                                     mae_vs_random_walk, native_table, qlike)
from test_harness_sim import DAYS, events, frames  # noqa: F401  (fixtures)

pytestmark = pytest.mark.phase2

N = 800


@pytest.fixture(scope="module")
def series():
    return {"UP.NS": synthetic_ohlcv(n=N, seed=71, drift=0.003, vol=0.01),
            "VOL.NS": synthetic_ohlcv(n=N, seed=72, drift=0.0, vol=0.03)}


def _events(series, at=(600, 650, 700)):
    rows = [(t, series[t].index[i]) for t in series for i in at]
    return pd.DataFrame({"event_id": [f"{t}:{d:%Y-%m-%d}" for t, d in rows],
                         "ticker": [t for t, _ in rows], "signal_date": [d for _, d in rows]})


# --- the metrics on known numbers -----------------------------------------------------

def test_mae_vs_random_walk_on_known_series():
    actual = pd.Series([0.01, -0.02, 0.03])
    forecast = pd.Series([0.01, 0.0, 0.0])
    out = mae_vs_random_walk(actual, forecast)
    assert out["mae"] == pytest.approx(0.05 / 3)
    assert out["mae_random_walk"] == pytest.approx(0.06 / 3)        # the walk forecasts 0
    assert out["ratio"] == pytest.approx(5 / 6)
    assert mae_vs_random_walk(actual, pd.Series(0.0, index=actual.index))["ratio"] == 1.0


def test_qlike_on_known_series():
    assert qlike(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0])) == 0.0
    assert qlike(pd.Series([1.0]), pd.Series([2.0])) == pytest.approx(2 - math.log(2) - 1)
    assert qlike(pd.Series([4.0]), pd.Series([1.0])) == pytest.approx(0.25 - math.log(0.25) - 1)
    # rows with no realised movement are left out, not scored as infinite
    assert qlike(pd.Series([1.0, 1.0]), pd.Series([2.0, 0.0])) == pytest.approx(2 - math.log(2) - 1)


# --- forecasts made at the signal date, scored on what followed ------------------------

def test_forecast_rows_schema_and_values(series):
    events = _events(series)
    rows = forecast_rows(EtsContender(), events, reader=FakeReader(series))
    assert list(rows.columns) == list(FORECAST_COLUMNS)
    assert set(rows["horizon"]) == set(config.NATIVE_HORIZONS) == {1, 20}
    assert len(rows) == len(events) * 2 and set(rows["model"]) == {"ets"}
    r = rows[(rows["event_id"] == events["event_id"].iloc[0]) & (rows["horizon"] == 20)].iloc[0]
    close = series["UP.NS"]["close"]
    i = close.index.get_loc(events["signal_date"].iloc[0])
    assert r.actual_return == pytest.approx(np.log(close.iloc[i + 20] / close.iloc[i]))
    daily = np.log(close).diff()
    assert r.realised_variance == pytest.approx((daily.iloc[i + 1: i + 21] ** 2).sum())
    history = EtsContender().history(series["UP.NS"], events["signal_date"].iloc[0])
    mu, sigma, _ = EtsContender().path(history)
    assert r.forecast_return == pytest.approx(mu[:20].sum())
    assert r.forecast_variance == pytest.approx((sigma[:20] ** 2).sum())
    trailing = daily.iloc[i - config.GARCH_WINDOW + 1: i + 1]
    assert r.naive_variance == pytest.approx(trailing.var(ddof=1) * 20)


def test_native_metrics_use_out_of_sample_forecasts_only(series):
    """The forecast is made from prices read with the signal date as the as-of date; only
    the scoring reads later prices. A series cut at the signal date gives the same
    forecasts."""
    events = _events(series, at=(650,))
    reader = FakeReader(series)
    rows = forecast_rows(GarchContender(), events, reader=reader)
    forecast_reads = [c for c in reader.calls if pd.Timestamp(c[2]) in set(events["signal_date"])]
    assert len(forecast_reads) == len(events)
    assert all(pd.Timestamp(end) == pd.Timestamp(asof) for _, end, asof in forecast_reads)
    day = events["signal_date"].iloc[0]
    cut = {t: f.loc[:day] for t, f in series.items()}

    class Split:
        """Forecasts from the cut series, scoring from the full one."""
        calls = []

        def __call__(self, ticker, start, end, asof):
            src = cut if pd.Timestamp(asof) <= day else series
            return FakeReader(src)(ticker, start, end, asof)

    again = forecast_rows(GarchContender(), events, reader=Split())
    pd.testing.assert_frame_equal(rows, again)


@pytest.mark.parametrize("model", [ArimaContender, EtsContender, GarchContender])
def test_events_without_history_or_future_are_skipped(series, model):
    events = _events(series, at=(100, N - 5))      # short history; no 20 days after
    rows = forecast_rows(model(), events, reader=FakeReader(series))
    assert rows[rows["horizon"] == 20].empty
    assert set(rows["signal_date"]) <= {series["UP.NS"].index[N - 5]}


def test_native_table(series):
    events = _events(series)
    rows = pd.concat([forecast_rows(m, events, reader=FakeReader(series))
                      for m in (ArimaContender(), EtsContender(), GarchContender())],
                     ignore_index=True)
    table = native_table(rows)
    assert list(table.columns) == ["model", "horizon", "n", "mae", "mae_random_walk",
                                   "mae_ratio", "qlike", "qlike_naive"]
    assert list(zip(table["model"], table["horizon"])) == [
        (m, h) for m in ("arima", "ets", "garch") for h in (1, 20)]
    g = table[(table["model"] == "garch") & (table["horizon"] == 20)].iloc[0]
    sub = rows[(rows["model"] == "garch") & (rows["horizon"] == 20)]
    assert g.n == len(sub)
    assert g.qlike == pytest.approx(qlike(sub["forecast_variance"], sub["realised_variance"]))
    assert g.mae_ratio == pytest.approx(1.0)                         # zero drift = the walk


# --- the GARCH ablation ---------------------------------------------------------------

def test_ablation_runs_on_same_event_ids(frames, events):  # noqa: F811
    from research.harness import make_folds
    folds = make_folds(DAYS)[:2]
    data = events.copy()
    for column in config.FEATURE_COLUMNS:
        if column not in data:
            data[column] = np.random.default_rng(len(column)).normal(size=len(data))
    params = {f.name: {"n_estimators": 50 + 10 * k} for k, f in enumerate(folds)}
    out = garch_ablation(data, folds, reader=FakeReader(frames), sample_cap=40, params=params)
    res = out.results
    assert set(res["model"]) == {"xgb", "xgb_no_garch"}
    for fold in folds:
        ids = {m: set(r["event_id"]) for m, r in res[res["fold"] == fold.name].groupby("model")}
        assert ids["xgb"] == ids["xgb_no_garch"] and ids["xgb"]
    assert out.params == {"xgb": params, "xgb_no_garch": params}
