"""Task 1.16: the SetupModel protocol and the harness's simulation loop (TRD 5.3, 8.2)."""
import inspect
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
import data.downloader as downloader
from conftest import FakeReader, synthetic_ohlcv
from core.state import StateStore
from core.trade_rule import simulate_trade
from data.db import LookaheadError, get_ohlcv
from features.events import TRADE_COLUMNS, regime_of
from models.base import SetupModel
from research import harness
from research.harness import (HarnessError, PerformanceReport, choose_threshold, make_folds,
                              run_backtest, split_fold)

pytestmark = pytest.mark.phase1

TICKERS = [f"T{i}.NS" for i in range(6)]
N_BARS = 4100                                   # 2011-01-03 to about mid-2026
DAYS = pd.bdate_range("2011-01-03", periods=N_BARS, name="date")
STEP = 10                                       # one event every 10 trading days per ticker


def _event_rows(ticker, ohlcv, offset):
    rows = []
    for i in range(260 + offset, len(ohlcv) - 1, STEP):
        day = ohlcv.index[i]
        t = simulate_trade(ohlcv, day)
        if t.outcome not in ("target", "stop", "timeout"):
            continue
        rows.append({"event_id": f"{ticker}:{day:%Y-%m-%d}", "ticker": ticker,
                     "signal_date": day, "label": t.label, "r_multiple": t.r_multiple,
                     "days_held": t.days_held, "outcome": t.outcome,
                     "entry_date": t.entry_date, "exit_date": t.exit_date,
                     "risk_pct": t.risk_pct, "return_pct": t.return_pct})
    return rows


@pytest.fixture(scope="module")
def frames():
    return {t: synthetic_ohlcv(n=N_BARS, seed=200 + i, start="2011-01-03")
            for i, t in enumerate(TICKERS)}


@pytest.fixture(scope="module")
def events(frames):
    rows = [r for i, (t, f) in enumerate(frames.items()) for r in _event_rows(t, f, i)]
    df = pd.DataFrame(rows).sort_values(["signal_date", "ticker"]).reset_index(drop=True)
    df.insert(3, "regime", regime_of(df["signal_date"]))
    df.insert(4, "f1", np.random.default_rng(config.SEED).uniform(0, 1, len(df)))
    return df


@pytest.fixture(scope="module")
def folds():
    return make_folds(DAYS)


class Recorder:
    """A model that records what the harness hands it; its probability is column f1."""
    name = "recorder"

    def __init__(self):
        self.fits, self.predicts = [], []

    def fit(self, events, asof):
        self.fits.append((events.copy(), pd.Timestamp(asof)))

    def predict_proba(self, events):
        self.predicts.append(events.copy())
        return events["f1"].rename("proba")

    def save(self, path):
        Path(path).write_text(self.name)

    @classmethod
    def load(cls, path):
        return cls()


@pytest.fixture(scope="module")
def run(frames, events, folds):
    model = Recorder()
    report = run_backtest(model, events, folds, reader=FakeReader(frames))
    return model, report


def test_recorder_satisfies_the_protocol():
    assert isinstance(Recorder(), SetupModel)
    assert not isinstance(object(), SetupModel)


def test_run_backtest_matches_trd_signature():
    params = list(inspect.signature(run_backtest).parameters.values())
    assert [p.name for p in params[:3]] == ["model", "events", "folds"]
    assert all(p.kind is p.KEYWORD_ONLY for p in params[3:])


def test_fit_receives_only_training_events(run, events, folds):
    model, _ = run
    assert len(model.fits) == 2 * len(folds)
    for k, fold in enumerate(folds):
        split = split_fold(events, fold)
        (first, asof1), (second, asof2) = model.fits[2 * k], model.fits[2 * k + 1]
        assert list(first["event_id"]) == list(split.fit["event_id"])
        assert list(second["event_id"]) == list(split.train["event_id"])
        assert asof1 == fold.validation_start - pd.Timedelta(days=1)
        assert asof2 == fold.test_start - pd.Timedelta(days=1)
        assert first["exit_date"].max() <= asof1 and second["exit_date"].max() <= asof2
        assert not set(second["event_id"]) & set(split.test["event_id"])


def test_predict_called_once_per_test_event(run, events, folds):
    model, report = run
    calls = iter(model.predicts)
    for fold in folds:
        split = split_fold(events, fold)
        for part in (split.validation, split.test):
            seen = []
            for day in sorted(part["signal_date"].unique()):
                call = next(calls)
                assert set(call["signal_date"]) == {day}         # one simulated date per call
                seen += list(call["event_id"])
            assert sorted(seen) == sorted(part["event_id"])     # each event exactly once
    assert next(calls, None) is None
    test_ids = report.predictions.loc[report.predictions["slice"] == "test", "event_id"]
    assert test_ids.is_unique


def test_predict_never_sees_the_outcome(run):
    model, _ = run
    for call in model.predicts:
        assert not set(TRADE_COLUMNS) & set(call.columns)


def test_outcomes_equal_simulate_trade(run, frames):
    _, report = run
    assert len(report.trades) > 100
    for row in report.trades.itertuples():
        t = simulate_trade(frames[row.ticker], row.signal_date)
        assert (row.outcome, row.exit_date, row.days_held, row.label) == (
            t.outcome, t.exit_date, t.days_held, t.label)
        assert row.exit_price == pytest.approx(t.exit_price, rel=1e-12)
        assert row.r_multiple == pytest.approx(t.r_multiple, rel=1e-12)


def test_trades_are_the_test_events_at_or_above_threshold(run, events, folds):
    _, report = run
    for result in report.folds:
        test = split_fold(events, result.fold).test
        expected = test.loc[test["f1"] >= result.threshold, "event_id"]
        got = report.trades.loc[report.trades["fold"] == result.fold.name, "event_id"]
        assert list(got) == list(expected)
        assert result.n_taken == len(expected) and result.n_test == len(test)


def test_threshold_chosen_on_validation_slice_only(frames, events, folds):
    base = run_backtest(Recorder(), events, folds, reader=FakeReader(frames))
    for result in base.folds:
        val = split_fold(events, result.fold).validation
        assert result.threshold == choose_threshold(val["f1"], val["r_multiple"])
    # rewriting every outcome outside the validation slices changes no threshold
    fold1 = split_fold(events, folds[0])
    changed = events.copy()
    outside = ~changed["event_id"].isin(
        pd.concat([split_fold(events, f).validation for f in folds])["event_id"])
    changed.loc[outside, "r_multiple"] = np.where(changed.loc[outside, "f1"] > 0.5, -5.0, 5.0)
    other = run_backtest(Recorder(), changed, folds, reader=FakeReader(frames))
    assert [r.threshold for r in other.folds] == [r.threshold for r in base.folds]
    # rewriting fold 1's validation outcomes moves its threshold
    val = changed["event_id"].isin(fold1.validation["event_id"])
    changed.loc[val, "r_multiple"] = np.where(changed.loc[val, "f1"] >= 0.6, 3.0, -1.0)
    moved = run_backtest(Recorder(), changed, folds[:1], reader=FakeReader(frames))
    assert moved.folds[0].threshold == pytest.approx(0.6)


def test_choose_threshold():
    p = pd.Series(np.linspace(0, 0.99, 100))
    r = pd.Series(np.where(p >= 0.5, 2.0, -1.0))
    assert choose_threshold(p, r) == pytest.approx(0.5)
    assert choose_threshold(p, pd.Series(np.ones(100))) == 0.0          # ties: the lowest
    few = pd.Series(np.where(p >= 0.9, 10.0, -1.0))                     # 10 rows: too few
    assert choose_threshold(p, few) < 0.9
    assert choose_threshold(pd.Series(dtype=float), pd.Series(dtype=float)) == 0.0
    assert choose_threshold(p[:config.THRESHOLD_MIN_TRADES - 1],
                            r[:config.THRESHOLD_MIN_TRADES - 1]) == 0.0


def test_choose_threshold_includes_the_boundary():
    p = pd.Series([0.5] * config.THRESHOLD_MIN_TRADES + [0.45] * 50)   # just below the next
    r = pd.Series([1.0] * config.THRESHOLD_MIN_TRADES + [-1.0] * 50)
    assert choose_threshold(p, r) == pytest.approx(0.5)


def test_choose_threshold_grid():
    grid = harness.threshold_grid()
    assert grid[0] == 0.0 and grid[1] == pytest.approx(config.THRESHOLD_STEP)
    assert grid[-1] < 1.0 and len(grid) == round(1 / config.THRESHOLD_STEP)


def test_report_identifies_its_inputs(run, events):
    _, report = run
    assert isinstance(report, PerformanceReport)
    assert report.model_name == "recorder"
    assert report.config_hash == config.config_hash()
    from features.events import event_table_hash
    assert report.event_table_hash == event_table_hash(events)


def test_predictions_cover_validation_and_test(run, events, folds):
    _, report = run
    preds = report.predictions
    assert set(preds["slice"]) == {"validation", "test"}
    for result in report.folds:
        rows = preds[(preds["fold"] == result.fold.name) & (preds["slice"] == "test")]
        assert (rows["taken"] == (rows["proba"] >= result.threshold)).all()


def test_no_branch_on_model_name_or_type():
    source = inspect.getsource(harness)
    for banned in ("isinstance(model", "type(model", "model.name ==", "model.name in",
                   "hasattr(model", "getattr(model", "model.__class__"):
        assert banned not in source, banned


def test_bad_probabilities_rejected(frames, events, folds):
    class Bad(Recorder):
        def predict_proba(self, events):
            return pd.Series(1.5, index=events.index)

    class Short(Recorder):
        def predict_proba(self, events):
            return pd.Series(0.5, index=events.index[:-1])

    for model in (Bad(), Short()):
        with pytest.raises(HarnessError):
            run_backtest(model, events, folds[:1], reader=FakeReader(frames))


def test_holdout_fits_before_holdout_start_and_scores_from_score_start(frames, events):
    """D28: the holdout model is fit as of the day before HOLDOUT_START, so it reads no 2025
    price, and only signals from the scoring start are predicted and settled."""
    holdout = make_folds(DAYS, include_holdout=True)[-1]
    model = Recorder()
    report = run_backtest(model, events, [holdout], reader=FakeReader(frames))
    assert model.fits[-1][1] == pd.Timestamp(config.HOLDOUT_START) - pd.Timedelta(days=1)
    test = report.predictions[report.predictions["slice"] == "test"]
    assert len(test) and test["signal_date"].min() >= holdout.score_start
    early = events[(events["signal_date"] >= holdout.test_start)
                   & (events["signal_date"] < holdout.score_start)]
    assert len(early) and not set(early["event_id"]) & set(report.trades["event_id"])


def test_empty_training_window_raises(frames, events, folds):
    late = events[events["signal_date"] >= folds[0].test_start]
    with pytest.raises(HarnessError, match="training"):
        run_backtest(Recorder(), late, folds[:1], reader=FakeReader(frames))


def test_duplicate_index_rejected(frames, events, folds):
    with pytest.raises(HarnessError, match="index"):
        run_backtest(Recorder(), pd.concat([events, events.iloc[:1]]), folds[:1],
                     reader=FakeReader(frames))


def test_settlement_reads_once_per_ticker_up_to_the_last_exit(frames, events, folds):
    reader = FakeReader(frames)
    run_backtest(Recorder(), events, folds[:1], reader=reader)
    last_exit = events["exit_date"].max()
    assert all(pd.Timestamp(asof) == last_exit for _, _, asof in reader.calls)
    tickers = [t for t, _, _ in reader.calls]
    assert len(tickers) == len(set(tickers))


# --- the as-of guard ---------------------------------------------------------------

@pytest.fixture
def lake(tmp_path, frames):
    lake_dir = tmp_path / "lake"
    for ticker in TICKERS[:1]:
        downloader.write_atomic(frames[ticker].reset_index(),
                                downloader.lake_path(ticker, lake_dir))
    return lake_dir, StateStore(tmp_path / "state.sqlite")


class Reads(Recorder):
    """Reads prices through get_ohlcv, `shift` business days past the date it may know."""

    def __init__(self, lake, shift_fit=0, shift_predict=0):
        super().__init__()
        self.lake, self.store = lake
        self.shift_fit, self.shift_predict = shift_fit, shift_predict

    def _read(self, ticker, day, shift):
        end = (pd.Timestamp(day) + pd.offsets.BDay(shift)).date() if shift else pd.Timestamp(day).date()
        return get_ohlcv(ticker, None, end, end, lake_dir=self.lake, store=self.store)

    def fit(self, events, asof):
        self._read(TICKERS[0], asof, self.shift_fit)
        super().fit(events, asof)

    def predict_proba(self, events):
        day = events["signal_date"].iloc[0]
        closes = self._read(TICKERS[0], day, self.shift_predict)["close"]
        return pd.Series(float(closes.iloc[-1] > closes.iloc[-2]), index=events.index)


@pytest.fixture
def one_ticker(events):
    return events[events["ticker"] == TICKERS[0]]


@pytest.mark.gate
def test_lookahead_injection(lake, frames, one_ticker, folds):
    """A model, or a feature it computes, reading one day past the simulated date makes
    the run raise; reading up to the simulated date does not."""
    reader = FakeReader(frames)
    run_backtest(Reads(lake), one_ticker, folds[:1], reader=reader)               # control
    with pytest.raises(LookaheadError):
        run_backtest(Reads(lake, shift_predict=1), one_ticker, folds[:1], reader=reader)
    with pytest.raises(LookaheadError):
        run_backtest(Reads(lake, shift_fit=1), one_ticker, folds[:1], reader=reader)
    assert len(get_ohlcv(TICKERS[0], None, date(2026, 1, 1), date(2026, 1, 1),
                         lake_dir=lake[0], store=lake[1]))                     # guard lifted


@pytest.mark.gate
def test_lookahead_injection_through_a_shifted_feature(lake, frames, one_ticker, folds):
    """A feature computed with shift(-1) needs tomorrow's bar, so it has to read it."""
    class Shifted(Reads):
        def predict_proba(self, events):
            day = events["signal_date"].iloc[0]
            ohlcv = self._read(TICKERS[0], day, 1)
            feature = ohlcv["close"].shift(-1).loc[day]
            return pd.Series(float(feature > 0), index=events.index)

    with pytest.raises(LookaheadError):
        run_backtest(Shifted(lake), one_ticker, folds[:1], reader=FakeReader(frames))


def test_choose_threshold_minimum_trades_is_inclusive():
    n = config.THRESHOLD_MIN_TRADES
    for good, expect_high in ((n - 1, False), (n, True)):
        p = pd.Series([0.9] * good + [0.85] * 100)      # only 0.9 separates them
        r = pd.Series([10.0] * good + [-1.0] * 100)
        assert (choose_threshold(p, r) == pytest.approx(0.9)) is expect_high


class Rounded(Recorder):
    """Probabilities on the threshold grid, so some test events sit exactly on it."""

    def predict_proba(self, events):
        return (events["f1"] * 20).round() / 20


def test_event_exactly_at_threshold_is_taken(frames, events, folds):
    report = run_backtest(Rounded(), events, folds[:1], reader=FakeReader(frames))
    threshold = report.folds[0].threshold
    test = report.predictions[report.predictions["slice"] == "test"]
    on = test[np.isclose(test["proba"], threshold)]
    assert len(on) and on["taken"].all()
    assert set(on["event_id"]) <= set(report.trades["event_id"])


def test_a_model_cannot_change_the_callers_events(frames, events, folds):
    class Vandal(Recorder):
        def fit(self, events, asof):
            events["r_multiple"] = 99.0
            events.drop(events.index, inplace=True)

    before = events.copy()
    report = run_backtest(Vandal(), events, folds[:1], reader=FakeReader(frames))
    pd.testing.assert_frame_equal(events, before)
    split = split_fold(events, folds[0])
    assert (report.folds[0].n_fit, report.folds[0].n_train) == (len(split.fit), len(split.train))
