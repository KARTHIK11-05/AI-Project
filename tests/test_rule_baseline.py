"""Task 1.20: the rule baseline contender (TRD 9.1), the floor every model must beat."""
from functools import partial

import numpy as np
import pandas as pd
import pytest

import data.downloader as downloader
from conftest import FakeReader, synthetic_ohlcv
from core.state import StateStore
from core.trade_rule import simulate_trade
from data.db import get_ohlcv
from features.events import regime_of
from features.price_action import support_bounce, trend_state
from models.base import SetupModel
from models.contenders.rule_baseline import RuleBaseline
from research.harness import make_folds, run_backtest, split_fold

pytestmark = pytest.mark.phase1

N_BARS = 3200                                              # 2011-01-03 to early 2023: four folds


@pytest.fixture(scope="module")
def frames():
    return {f"B{s}.NS": synthetic_ohlcv(n=N_BARS, seed=s, start="2011-01-03", drift=0.0006)
            for s in (31, 32, 33)}


@pytest.fixture(scope="module")
def flags(frames):
    """Per ticker: the support bounce and the trend on every date, on the full series."""
    return {t: pd.DataFrame({"bounce": support_bounce(f), "trend": trend_state(f)})
            for t, f in frames.items()}


def _rows(pairs, labels=None):
    df = pd.DataFrame({"event_id": [f"{t}:{d:%Y-%m-%d}" for t, d in pairs],
                       "ticker": [t for t, _ in pairs],
                       "signal_date": [d for _, d in pairs]})
    if labels is not None:
        df["label"] = labels
    return df


def test_baseline_is_a_setup_model():
    assert isinstance(RuleBaseline(), SetupModel)
    assert RuleBaseline.name == "rule_baseline"


def test_baseline_fires_only_on_support_bounce_in_uptrend(frames, flags):
    picks = {}
    for ticker, f in flags.items():
        f = f.iloc[300:]
        for key, mask in {"both": f["bounce"] & (f["trend"] == "up"),
                          "bounce_only": f["bounce"] & (f["trend"] != "up"),
                          "trend_only": ~f["bounce"] & (f["trend"] == "up"),
                          "neither": ~f["bounce"] & (f["trend"] != "up")}.items():
            picks.setdefault(key, []).extend((ticker, d) for d in f.index[mask][:2])
    assert all(len(v) >= 2 for v in picks.values()), {k: len(v) for k, v in picks.items()}
    model = RuleBaseline(reader=FakeReader(frames))
    model.fit(_rows([("X", pd.Timestamp("2012-01-02"))] * 4, labels=[1, 0, 0, 0]), pd.Timestamp("2012-02-01"))
    for key, pairs in picks.items():
        proba = model.predict_proba(_rows(pairs))
        expected = 0.25 if key == "both" else 0.0
        assert (proba == expected).all(), key


def test_baseline_probability_is_training_hit_rate(frames, flags):
    model = RuleBaseline(reader=FakeReader(frames))
    model.fit(_rows([("X", pd.Timestamp("2012-01-02"))] * 5, labels=[1, 0, 0, 1, 0]), pd.Timestamp("2012-02-01"))
    assert model.hit_rate == pytest.approx(0.4)
    ticker, f = next(iter(flags.items()))
    day = f.index[(f["bounce"] & (f["trend"] == "up")).to_numpy()][0]
    proba = model.predict_proba(_rows([(ticker, day)]))
    assert proba.iloc[0] == pytest.approx(0.4)
    assert proba.index.equals(_rows([(ticker, day)]).index)


def test_baseline_needs_fitting_and_labels():
    with pytest.raises(RuntimeError, match="fit"):
        RuleBaseline().predict_proba(_rows([("X", pd.Timestamp("2012-01-02"))]))
    with pytest.raises(ValueError):
        RuleBaseline().fit(_rows([]), pd.Timestamp("2012-01-02"))


def test_unreadable_or_missing_date_does_not_fire(frames):
    model = RuleBaseline(reader=FakeReader(frames, quarantined={"B31.NS"}))
    model.hit_rate = 0.3
    weekend = pd.Timestamp("2015-01-03")                       # no bar on a Saturday
    proba = model.predict_proba(_rows([("B31.NS", pd.Timestamp("2015-01-05")),
                                       ("NOPE.NS", pd.Timestamp("2015-01-05")),
                                       ("B32.NS", weekend)]))
    assert (proba == 0.0).all()


def test_baseline_reads_each_ticker_only_up_to_its_signal_date(frames, flags):
    reader = FakeReader(frames)
    model = RuleBaseline(reader=reader)
    model.hit_rate = 0.3
    day = pd.Timestamp("2015-06-01")
    model.predict_proba(_rows([(t, day) for t in frames]))
    assert {(t, pd.Timestamp(end), pd.Timestamp(asof)) for t, end, asof in reader.calls} == {
        (t, day, day) for t in frames}


def test_baseline_save_load_roundtrip(tmp_path):
    model = RuleBaseline()
    model.fit(_rows([("X", pd.Timestamp("2012-01-02"))] * 3, labels=[1, 1, 0]), pd.Timestamp("2012-02-01"))
    model.save(tmp_path / "baseline.json")
    loaded = RuleBaseline.load(tmp_path / "baseline.json")
    assert isinstance(loaded, RuleBaseline)
    assert loaded.hit_rate == model.hit_rate and loaded.name == model.name
    first = (tmp_path / "baseline.json").read_bytes()
    loaded.save(tmp_path / "baseline.json")
    assert (tmp_path / "baseline.json").read_bytes() == first


# --- through the harness, with the real reader and its as-of guard ------------------

@pytest.fixture(scope="module")
def lake(tmp_path_factory, frames):
    root = tmp_path_factory.mktemp("baseline")
    for ticker, f in frames.items():
        downloader.write_atomic(f.reset_index(), downloader.lake_path(ticker, root / "lake"))
    return root / "lake", StateStore(root / "state.sqlite")


@pytest.fixture(scope="module")
def events(frames, flags):
    rows = []
    for ticker, f in flags.items():
        dates = f.index[(f["bounce"] & (f["trend"] == "up")).to_numpy()]
        for day in dates[dates >= "2012-01-01"]:
            t = simulate_trade(frames[ticker], day)
            if t.outcome in ("target", "stop", "timeout"):
                rows.append({"event_id": f"{ticker}:{day:%Y-%m-%d}", "ticker": ticker,
                             "signal_date": day, "label": t.label, "r_multiple": t.r_multiple,
                             "days_held": t.days_held, "outcome": t.outcome,
                             "entry_date": t.entry_date, "exit_date": t.exit_date,
                             "risk_pct": t.risk_pct, "return_pct": t.return_pct})
    df = pd.DataFrame(rows).sort_values(["signal_date", "ticker"]).reset_index(drop=True)
    df.insert(3, "regime", regime_of(df["signal_date"]))
    return df


def test_baseline_uses_no_test_period_data(lake, frames, events):
    """Run through the harness with every price read capped at the simulated date: nothing
    raises, every test event fires at the hit rate of that fold's training rows, and
    changing test-period outcomes changes no probability."""
    lake_dir, store = lake
    read = partial(get_ohlcv, lake_dir=lake_dir, store=store)
    days = pd.bdate_range("2011-01-03", periods=N_BARS)
    folds = make_folds(days)[:1]
    report = run_backtest(RuleBaseline(reader=read), events, folds, reader=read)
    split = split_fold(events, folds[0])
    test = report.predictions[report.predictions["slice"] == "test"]
    assert len(test) == len(split.test) > 5
    assert np.allclose(test["proba"], split.train["label"].mean())
    assert report.folds[0].threshold == 0.0 and test["taken"].all()

    changed = events.copy()
    in_test = changed["event_id"].isin(split.test["event_id"])
    changed.loc[in_test, "label"] = 1 - changed.loc[in_test, "label"]
    again = run_backtest(RuleBaseline(reader=read), changed, folds, reader=read)
    pd.testing.assert_series_equal(
        again.predictions["proba"], report.predictions["proba"])
