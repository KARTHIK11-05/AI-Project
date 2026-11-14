"""Task 1.15: the purged, expanding walk-forward splitter (TRD 8.1)."""
import re

import numpy as np
import pandas as pd
import pytest

import config
from conftest import FakeReader, repo_python_files, synthetic_ohlcv
from research.harness import Fold, make_folds, split_fold

pytestmark = pytest.mark.phase1

DAYS = pd.bdate_range("2011-01-03", "2026-10-30", name="date")


def _events(days=DAYS, step=1):
    """One event per `step` trading days; exits cycle from 1 to LABEL_WINDOW_DAYS + 1
    trading days after the signal, the longest a trade can last."""
    pos = np.arange(0, len(days) - config.LABEL_WINDOW_DAYS - 2, step)
    hold = 1 + pos % (config.LABEL_WINDOW_DAYS + 1)
    return pd.DataFrame({
        "event_id": [f"T:{d:%Y-%m-%d}" for d in days[pos]],
        "ticker": "T",
        "signal_date": days[pos],
        "exit_date": days[pos + hold],
        "label": pos % 2,
        "r_multiple": np.where(pos % 2 == 1, 2.9, -1.1),
    })


@pytest.fixture(scope="module")
def folds():
    return make_folds(DAYS, include_holdout=True)


@pytest.fixture(scope="module")
def events():
    return _events()


def _pos(day):
    return DAYS.searchsorted(day)


def test_folds_match_trd_table(folds):
    expected = [
        ("fold1", "2017-18", "2017-01-01", "2019-01-01"),
        ("fold2", "2019-20", "2019-01-01", "2021-01-01"),
        ("fold3", "2021-22", "2021-01-01", "2023-01-01"),
        ("fold4", "2023-24", "2023-01-01", "2025-01-01"),
        ("holdout", "holdout", "2025-01-01", DAYS[-(config.LABEL_WINDOW_DAYS + 1)]),
    ]
    assert [(f.name, f.regime, f.test_start, f.test_end) for f in folds] == [
        (n, r, pd.Timestamp(s), pd.Timestamp(e)) for n, r, s, e in expected]
    for fold in folds:
        assert fold.train_start == pd.Timestamp(config.DATA_START)
        assert fold.train_end.year == fold.test_start.year - 1     # e.g. trains on 2011-2016
    assert config.HOLDOUT_START == folds[-1].test_start.date()


def test_holdout_not_returned_by_default():
    folds = make_folds(DAYS)
    assert [f.name for f in folds] == ["fold1", "fold2", "fold3", "fold4"]
    assert all(f.test_end is not None and f.test_end <= pd.Timestamp(config.HOLDOUT_START)
               for f in folds)


@pytest.mark.gate
def test_purge(folds, events):
    """No training row's label window, the LABEL_WINDOW_DAYS trading days after its entry,
    reaches the test start, and no exit happens on or after it. The same holds for the
    fit rows against the validation slice."""
    for fold in folds:
        split = split_fold(events, fold)
        for rows, start in ((split.train, fold.test_start), (split.fit, fold.validation_start)):
            assert len(rows)
            window_end = DAYS[_pos(rows["signal_date"]) + 1 + config.LABEL_WINDOW_DAYS - 1]
            assert (window_end < start).all()
            assert (rows["exit_date"] < start).all()
        # exactly the last PURGE_DAYS trading days before the test start are dropped
        assert _pos(fold.test_start) - _pos(fold.train_end) == config.PURGE_DAYS
        assert _pos(fold.validation_start) - _pos(fold.fit_end) == config.PURGE_DAYS
        last = split.train["signal_date"].max()
        assert _pos(fold.test_start) - _pos(last) >= config.PURGE_DAYS + 1


def test_purge_drops_rows_by_exit_as_well_as_by_signal():
    """A row whose signal is before the purge but whose exit falls in the test period is
    dropped too (a stored exit date that disagrees with the window still cannot leak)."""
    fold = make_folds(DAYS)[0]
    late_exit = pd.DataFrame({"event_id": ["T:x"], "ticker": "T",
                              "signal_date": [fold.train_end - pd.Timedelta(days=30)],
                              "exit_date": [fold.test_start], "label": [1], "r_multiple": [2.9]})
    assert split_fold(late_exit, fold).train.empty


def test_validation_slice_is_last_20pct_by_date(folds, events):
    for fold in folds:
        window = DAYS[(DAYS >= fold.train_start) & (DAYS < fold.train_end)]
        validation_days = window[window >= fold.validation_start]
        assert len(validation_days) == len(window) - int(len(window) * (1 - config.VALIDATION_FRACTION))
        split = split_fold(events, fold)
        assert (split.validation["signal_date"] >= fold.validation_start).all()
        assert (split.validation["signal_date"] < fold.train_end).all()
        assert (split.fit["signal_date"] < fold.fit_end).all()
        assert set(split.fit["event_id"]) | set(split.validation["event_id"]) <= set(split.train["event_id"])
        assert not set(split.fit["event_id"]) & set(split.validation["event_id"])
        # every training row after the validation start is in the validation slice
        assert len(split.validation) == int((split.train["signal_date"] >= fold.validation_start).sum())


def test_train_always_before_test(folds, events):
    for fold in folds:
        split = split_fold(events, fold)
        assert split.train["signal_date"].max() < fold.test_start
        assert split.test["signal_date"].min() >= fold.test_start
        if fold.test_end is not None:
            assert split.test["signal_date"].max() < fold.test_end
        assert split.fit["signal_date"].max() < split.validation["signal_date"].min()
        assert not set(split.train["event_id"]) & set(split.test["event_id"])


def test_folds_expand(folds):
    assert all(f.train_start == folds[0].train_start for f in folds)
    assert [f.train_end for f in folds] == sorted(f.train_end for f in folds)
    assert len({f.train_end for f in folds}) == len(folds)


def test_test_periods_do_not_overlap_and_cover_the_regimes(folds, events):
    """Every signal from the first test start on is scored exactly once, except the
    holdout's first LABEL_WINDOW_DAYS trading days, which are never scored (D28)."""
    seen = set()
    for fold in folds:
        ids = set(split_fold(events, fold).test["event_id"])
        assert not ids & seen
        seen |= ids
    holdout = folds[-1]
    gap = ((events["signal_date"] >= holdout.test_start)
           & (events["signal_date"] < holdout.score_start))
    assert gap.sum() > 0
    after_first = events[(events["signal_date"] >= folds[0].test_start) & ~gap]
    assert seen == set(after_first["event_id"])


def test_holdout_scoring_starts_after_the_last_fold4_outcome(folds, events):
    """Review finding 3 (Task 1.23, owner chose (b), D28): a fold 4 trade signalled on the
    last day before HOLDOUT_START can exit as late as the open LABEL_WINDOW_DAYS + 1 trading
    days later. The holdout scores signals from that day on, so its first entry (the next
    open) comes after every fold 4 outcome and no price is shared. Training is anchored at
    HOLDOUT_START as before."""
    fold4, holdout = folds[-2], folds[-1]
    assert holdout.test_start == pd.Timestamp(config.HOLDOUT_START)
    assert _pos(holdout.score_start) - _pos(holdout.test_start) == config.LABEL_WINDOW_DAYS
    last_fold4_signal = DAYS[DAYS < holdout.test_start][-1]
    latest_fold4_exit = DAYS[_pos(last_fold4_signal) + 1 + config.LABEL_WINDOW_DAYS]
    assert latest_fold4_exit == holdout.score_start      # one day earlier would share an open
    assert split_fold(events, fold4).test["exit_date"].max() <= latest_fold4_exit
    scored = split_fold(events, holdout).test
    assert scored["signal_date"].min() == holdout.score_start
    first_entry = DAYS[_pos(scored["signal_date"].min()) + 1]
    assert first_entry > split_fold(events, fold4).test["exit_date"].max()
    # the holdout's training rows are cut at HOLDOUT_START, not at the scoring start
    train = split_fold(events, holdout).train
    assert (train["exit_date"] < holdout.test_start).all()
    assert _pos(holdout.test_start) - _pos(holdout.train_end) == config.PURGE_DAYS


@pytest.mark.parametrize("end", ["2025-02-15", "2025-06-15"])
def test_holdout_needs_calendar_past_its_scoring_window(end):
    """Too short to reach the scoring start, or to leave any signal with a complete label
    window after it: a clear error, not an IndexError or an empty holdout."""
    with pytest.raises(ValueError, match="trading days"):
        make_folds(DAYS[DAYS < end], include_holdout=True)


def test_holdout_calendar_boundary():
    """With 2 x LABEL_WINDOW_DAYS + 1 trading days from HOLDOUT_START the scoring window is
    empty; one more day gives exactly one scored signal date."""
    first = DAYS.searchsorted(pd.Timestamp(config.HOLDOUT_START))
    with pytest.raises(ValueError, match="trading days"):
        make_folds(DAYS[:first + 2 * config.LABEL_WINDOW_DAYS + 1], include_holdout=True)
    holdout = make_folds(DAYS[:first + 2 * config.LABEL_WINDOW_DAYS + 2], include_holdout=True)[-1]
    assert _pos(holdout.test_end) - _pos(holdout.score_start) == 1


def test_regime_folds_score_from_their_test_start(folds):
    assert all(f.score_start == f.test_start for f in folds[:-1])


def test_split_keeps_row_order_and_columns(events, folds):
    shuffled = events.iloc[::-1]
    split = split_fold(shuffled, folds[0])
    assert list(split.test.columns) == list(events.columns)
    assert split.test["signal_date"].is_monotonic_decreasing      # order is the caller's


def test_split_needs_dates(folds):
    with pytest.raises(ValueError, match="exit_date"):
        split_fold(pd.DataFrame({"signal_date": DAYS[:3]}), folds[0])


def test_calendar_must_reach_the_test_start():
    with pytest.raises(ValueError, match="trading days"):
        make_folds(DAYS[DAYS < "2022-12-01"])


def test_holdout_needs_calendar_past_its_start():
    with pytest.raises(ValueError, match="trading days"):
        make_folds(DAYS[DAYS < "2024-12-31"], include_holdout=True)


def test_default_calendar_is_the_benchmark_read_through_the_reader():
    bench = synthetic_ohlcv(n=len(DAYS), seed=7, start="2011-01-03")
    reader = FakeReader({config.BENCHMARK_TICKER: bench})
    folds = make_folds(reader=reader)
    assert folds == make_folds(bench.index)
    assert [c[0] for c in reader.calls] == [config.BENCHMARK_TICKER]


def test_fold_is_frozen(folds):
    with pytest.raises(Exception):
        folds[0].test_start = pd.Timestamp("2000-01-01")
    assert isinstance(folds[0], Fold)


_BANNED = [r"train_test_split", r"KFold", r"ShuffleSplit", r"random_split",
           r"shuffle\s*=\s*True"]


@pytest.mark.gate
def test_no_random_split():
    """Source scan: nothing in the repo splits rows into train and test at random."""
    me = "tests/test_harness_split.py"
    hits = []
    for rel, path in repo_python_files():
        if rel == me:
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in _BANNED:
            if re.search(pattern, text):
                hits.append(f"{rel}: {pattern}")
        if not rel.startswith("tests/") and re.search(r"\.sample\(\s*frac", text):
            hits.append(f"{rel}: .sample(frac=...)")
    assert hits == []


def test_fit_rows_purged_by_exit_against_validation():
    fold = make_folds(DAYS)[0]
    late_exit = pd.DataFrame({"event_id": ["T:x"], "ticker": "T",
                              "signal_date": [fold.fit_end - pd.Timedelta(days=30)],
                              "exit_date": [fold.validation_start], "label": [1], "r_multiple": [2.9]})
    split = split_fold(late_exit, fold)
    assert split.fit.empty and len(split.train) == 1 and split.validation.empty


def test_rows_before_the_training_window_are_not_trained_on():
    fold = make_folds(DAYS)[0]
    early = pd.DataFrame({"event_id": ["T:x"], "ticker": "T",
                          "signal_date": [fold.train_start - pd.Timedelta(days=1)],
                          "exit_date": [fold.train_start + pd.Timedelta(days=5)],
                          "label": [1], "r_multiple": [2.9]})
    assert split_fold(early, fold).train.empty


def test_calendar_order_does_not_matter():
    assert make_folds(DAYS[::-1]) == make_folds(DAYS)


def test_holdout_ends_when_its_last_outcome_is_known(folds):
    """Review finding (Task 1.23): a holdout signal in the last LABEL_WINDOW_DAYS + 1
    trading days cannot have resolved, and the event table keeps only resolved trades, so
    the quick trades among them would be scored and the slow ones dropped. The holdout ends
    where every signal before it has its whole label window inside the data."""
    holdout = folds[-1]
    last_signal = DAYS[DAYS < holdout.test_end][-1]
    assert _pos(last_signal) + 1 + config.LABEL_WINDOW_DAYS <= len(DAYS) - 1
    first_cut = holdout.test_end
    assert _pos(first_cut) + 1 + config.LABEL_WINDOW_DAYS > len(DAYS) - 1
