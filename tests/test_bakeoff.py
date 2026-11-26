"""Task 2.3: the bake-off runner (TRD 9, 9.3, 14)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from conftest import FakeReader
from features.events import event_table_hash
from models.contenders.rule_baseline import RuleBaseline
from models.registry import CONTENDERS, contender_class
from research import bakeoff
from research.bakeoff import (RESULT_COLUMNS, load_results, run_bakeoff, sample_test_events,
                              write_results)
from research.harness import make_folds, run_backtest, split_fold
from test_harness_sim import DAYS, events, frames  # noqa: F401  (fixtures)

pytestmark = pytest.mark.phase2

ROOT = Path(__file__).resolve().parents[1]
CAP = 40


class Column:
    """Probability = one feature column; enough to tell models apart."""

    def __init__(self, name, column):
        self.name, self.column = name, column

    def fit(self, events, asof):
        pass

    def predict_proba(self, events):
        return events[self.column].rename("proba")

    def save(self, path):
        Path(path).write_text(self.name)

    @classmethod
    def load(cls, path):
        return cls("x", "f1")


@pytest.fixture(scope="module")
def folds():
    return make_folds(DAYS)


@pytest.fixture(scope="module")
def ranked(events):  # noqa: F811
    out = events.copy()
    out["f2"] = 1 - out["f1"]
    return out


@pytest.fixture(scope="module")
def result(frames, ranked, folds):  # noqa: F811
    models = [Column("alpha", "f1"), Column("beta", "f2")]
    return run_bakeoff(models, ranked, folds, reader=FakeReader(frames), sample_cap=CAP)


# --- sampling -------------------------------------------------------------------------

def test_sample_cap_is_5000_in_config():
    assert config.BAKEOFF_SAMPLE_CAP == 5000


def test_sample_capped_at_5000_stratified_by_month_fixed_seed(events):  # noqa: F811
    test = events
    cap = 300
    sample = sample_test_events(test, cap)
    assert len(sample) == cap
    assert sample.index.isin(test.index).all() and sample.index.is_unique
    months = test["signal_date"].dt.to_period("M")
    share = months.value_counts() * cap / len(test)
    got = sample["signal_date"].dt.to_period("M").value_counts().reindex(share.index, fill_value=0)
    assert ((got - share).abs() < 1).all()                 # each month within one of its share
    assert sample_test_events(test, cap).equals(sample)    # fixed seed: same draw
    shuffled = test.sample(frac=1.0, random_state=1)
    assert set(sample_test_events(shuffled, cap).index) == set(sample.index)   # order-free
    assert list(sample.index) == sorted(sample.index)       # caller's order kept
    assert not set(sample_test_events(test, cap, seed=config.SEED + 1).index) == set(sample.index)


def test_sample_uses_config_cap_and_seed(events, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "BAKEOFF_SAMPLE_CAP", 100)
    assert len(sample_test_events(events)) == 100
    first = set(sample_test_events(events).index)
    monkeypatch.setattr(config, "SEED", config.SEED + 7)
    assert set(sample_test_events(events).index) != first


def test_small_test_period_is_taken_whole(events):  # noqa: F811
    test = events.iloc[:50]
    assert sample_test_events(test, 50).equals(test)
    assert sample_test_events(test, 5000).equals(test)


# --- the runner -----------------------------------------------------------------------

def test_same_events_all_models(result, ranked, folds):
    """Every model is scored on exactly the same event_id set in every fold: the fold's
    test events, sampled once."""
    res = result.results
    for fold in folds:
        expected = set(sample_test_events(split_fold(ranked, fold).test, CAP)["event_id"])
        per_model = {m: set(rows["event_id"]) for m, rows in res[res["fold"] == fold.name].groupby("model")}
        assert set(per_model) == {"alpha", "beta"}
        assert all(ids == expected for ids in per_model.values()), fold.name
        assert len(expected) == min(CAP, len(split_fold(ranked, fold).test))
    assert result.samples == {f.name: sorted(set(res.loc[res["fold"] == f.name, "event_id"]))
                              for f in folds}


def test_sampling_does_not_shrink_later_training_windows(result, ranked, folds):
    """Only a fold's own test rows are sampled; its unsampled test rows still train the
    next fold."""
    for model in ("alpha", "beta"):
        for fr, fold in zip(result.reports[model].folds, folds):
            split = split_fold(ranked, fold)
            assert (fr.n_fit, fr.n_validation, fr.n_train) == (
                len(split.fit), len(split.validation), len(split.train))
            assert fr.n_test == min(CAP, len(split.test))


def test_results_rows_come_from_the_reports(result, ranked):
    res = result.results
    for model, report in result.reports.items():
        test = report.predictions[report.predictions["slice"] == "test"]
        rows = res[res["model"] == model]
        assert list(rows["event_id"]) == list(test["event_id"])
        assert np.allclose(rows["proba"], test["proba"])
        assert list(rows["taken"]) == list(test["taken"])
        thresholds = {fr.fold.name: fr.threshold for fr in report.folds}
        assert list(rows["threshold"]) == [thresholds[f] for f in rows["fold"]]
    truth = ranked.set_index("event_id")
    assert list(res["label"]) == list(truth.loc[res["event_id"], "label"])
    assert np.allclose(res["r_multiple"], truth.loc[res["event_id"], "r_multiple"])
    assert set(res["model"]) == {"alpha", "beta"}


def test_reports_carry_the_full_table_hash(result, ranked):
    for report in result.reports.values():
        assert report.event_table_hash == event_table_hash(ranked)
        assert report.config_hash == config.config_hash()


def test_runtimes_recorded_per_model_and_fold(result, folds):
    rt = result.runtimes
    assert list(rt.columns) == ["model", "fold", "fit_seconds", "predict_seconds", "total_seconds"]
    assert len(rt) == 2 * len(folds)
    assert set(zip(rt["model"], rt["fold"])) == {(m, f.name) for m in ("alpha", "beta") for f in folds}
    assert (rt[["fit_seconds", "predict_seconds", "total_seconds"]] >= 0).all().all()
    assert (rt["total_seconds"] >= rt["fit_seconds"] + rt["predict_seconds"] - 1e-9).all()


def test_duplicate_model_names_rejected(ranked, folds, frames):  # noqa: F811
    with pytest.raises(ValueError, match="alpha"):
        run_bakeoff([Column("alpha", "f1"), Column("alpha", "f2")], ranked, folds,
                    reader=FakeReader(frames))


def test_no_models_rejected(ranked, folds):
    with pytest.raises(ValueError, match="model"):
        run_bakeoff([], ranked, folds)


def test_default_folds_are_the_four_regime_folds(ranked, frames, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(bakeoff, "make_folds", lambda reader=None: seen.append(reader) or make_folds(DAYS)[:1])
    reader = FakeReader(frames)
    out = run_bakeoff([Column("alpha", "f1")], ranked, reader=reader, sample_cap=CAP)
    assert seen == [reader] and set(out.results["fold"]) == {"fold1"}


# --- the results file -----------------------------------------------------------------

def test_results_parquet_schema(result, ranked, tmp_path):
    path = write_results(result, tmp_path / "bakeoff_results.parquet")
    loaded, meta = load_results(path)
    assert tuple(loaded.columns) == RESULT_COLUMNS
    assert RESULT_COLUMNS[:3] == ("event_id", "model", "fold")
    assert {"proba", "label", "r_multiple"} <= set(RESULT_COLUMNS)       # TRD section 14
    assert str(loaded["signal_date"].dtype) == "datetime64[ns]"
    assert loaded["proba"].dtype == "float64" and loaded["threshold"].dtype == "float64"
    assert loaded["taken"].dtype == "bool" and loaded["label"].dtype == "int64"
    pd.testing.assert_frame_equal(loaded, result.results.reset_index(drop=True))
    assert meta["event_table_hash"] == event_table_hash(ranked)
    assert meta["config_hash"] == config.config_hash()
    assert meta["harness_hash"] == bakeoff.harness_hash()
    assert re.fullmatch(r"[0-9a-f]{64}", meta["harness_hash"])
    pd.testing.assert_frame_equal(meta["runtimes"], result.runtimes.reset_index(drop=True))


def test_results_file_default_path(result, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    assert write_results(result) == tmp_path / "bakeoff_results.parquet"


def test_harness_hash_tracks_harness_and_trade_rule_sources():
    import hashlib
    digest = hashlib.sha256()
    for rel in bakeoff.HASHED_SOURCES:
        digest.update(rel.encode())
        digest.update((ROOT / rel).read_bytes().replace(b"\r\n", b"\n"))
    assert bakeoff.HASHED_SOURCES == ("research/harness.py", "core/trade_rule.py")
    assert bakeoff.harness_hash() == digest.hexdigest()


# --- source scan and end to end -------------------------------------------------------

CONTENDER_WORDS = sorted(set(CONTENDERS) | {"RuleBaseline", "xgb", "xgboost", "garch",
                                            "arima", "ets", "lstm"})


def test_no_model_specific_branches():
    """`bakeoff.py` and `harness.py` never name a contender: every model goes through the
    same calls."""
    hits = []
    for rel in ("research/bakeoff.py", "research/harness.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        for word in CONTENDER_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE):
                hits.append(f"{rel}: {word}")
    assert hits == []


def test_runner_works_with_rule_baseline_end_to_end(frames, events, folds):  # noqa: F811
    """With no sampling the bake-off gives the rule baseline exactly the report a direct
    `run_backtest` call gives."""
    sample = events.iloc[::8]
    out = run_bakeoff([RuleBaseline(reader=FakeReader(frames))], sample, folds,
                      reader=FakeReader(frames))
    direct = run_backtest(RuleBaseline(reader=FakeReader(frames)), sample, folds,
                          reader=FakeReader(frames))
    report = out.reports["rule_baseline"]
    assert [(f.fold, f.threshold, f.n_test, f.n_taken) for f in report.folds] == [
        (f.fold, f.threshold, f.n_test, f.n_taken) for f in direct.folds]
    pd.testing.assert_frame_equal(report.trades, direct.trades)
    pd.testing.assert_frame_equal(report.predictions, direct.predictions)
    pd.testing.assert_frame_equal(report.summary, direct.summary)
    assert report.event_table_hash == direct.event_table_hash
    assert set(out.results["model"]) == {"rule_baseline"}
    assert len(out.results) == sum(f.n_test for f in direct.folds)


@pytest.mark.slow
@pytest.mark.usefixtures("research_lake")
def test_bakeoff_reproduces_baseline_report():
    """Checkpoint 2A: the rule baseline through `run_bakeoff` on the saved table gives
    `reports/baseline.md` line for line, except the config hash, which moves whenever a
    parameter is added."""
    from features.events import load_event_table
    from research.report import render_backtest
    assert config.EVENTS_PATH.exists(), "build the event table first: python -m research.baseline"
    events, _ = load_event_table()
    out = run_bakeoff([RuleBaseline()], events)
    text = render_backtest(out.reports["rule_baseline"])
    saved = (config.REPORTS_DIR / "baseline.md").read_text(encoding="utf-8")
    keep = lambda t: [ln for ln in t.splitlines() if not ln.startswith("- Config hash:")]
    assert keep(text) == keep(saved)
    assert out.samples == {f.name: sorted(split_fold(events, f).test["event_id"])
                           for f in make_folds()}


# --- the timing run (Checkpoint 2B) ---------------------------------------------------

def test_timing_report_lists_every_model_and_projects_the_full_run(result, ranked, folds):
    from research.report import render_timing
    text = render_timing(result, ranked, folds, sample_cap=CAP)
    assert text.startswith("# Bake-off timing\n")
    rt = result.runtimes
    for model in ("alpha", "beta"):
        rows = rt[rt["model"] == model]
        assert f"| {model} |" in text
    predicted = sum(len(split_fold(ranked, f).validation) + len(split_fold(ranked, f).test)
                    for f in folds)
    assert f"{predicted} validation and test events" in text
    assert f"at most {CAP} test events" in text
    assert f"{config.TUNING_TRIALS} trials or {config.TUNING_HOURS} hours" in text
    import dataclasses
    slow = dataclasses.replace(result, runtimes=result.runtimes.assign(
        fit_seconds=100.0, predict_seconds=100.0, total_seconds=200.0))
    text = render_timing(slow, ranked, folds, sample_cap=CAP)
    once = render_timing(slow, ranked, folds, sample_cap=CAP, untuned=("alpha",))
    tuning = lambda t, m: float(next(ln for ln in t.splitlines()
                                     if ln.startswith(f"| {m} |")).split("|")[8])
    assert tuning(once, "alpha") < tuning(text, "alpha")
    assert tuning(once, "beta") == tuning(text, "beta")


def test_main_timing_runs_every_registered_contender_on_fold1(monkeypatch, tmp_path, ranked, folds,
                                                             stub_snapshot):
    calls = {}
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(bakeoff, "load_event_table", lambda: (ranked, "h"))
    monkeypatch.setattr(bakeoff, "make_folds", lambda reader=None: folds)

    def fake_run(models, events, folds, *, reader=None, sample_cap=None):
        calls.update(names=[m.name for m in models], folds=[f.name for f in folds], cap=sample_cap)
        return "result"

    monkeypatch.setattr(bakeoff, "run_bakeoff", fake_run)
    monkeypatch.setattr(bakeoff, "render_timing",
                        lambda *a, **k: calls.update(untuned=k["untuned"]) or "# Bake-off timing\n")
    assert bakeoff.main(["timing", "--sample", "500"]) == 0
    assert calls == {"names": sorted(CONTENDERS), "folds": ["fold1"], "cap": 500,
                     "untuned": tuple(n for n in sorted(CONTENDERS)
                                      if contender_class(n).search_space is None)}
    assert calls["untuned"] == ("rule_baseline",)
    assert (tmp_path / "bakeoff_timing.md").read_text(encoding="utf-8") == "# Bake-off timing\n"


# --- models built per fold (Task 2.10, for tuned parameters) ---------------------------

def test_per_fold_models_are_built_for_each_fold(frames, ranked, folds):  # noqa: F811
    from research.bakeoff import PerFold
    built = []

    def build(fold):
        built.append(fold.name)
        return Column("alpha", "f1" if fold.name == "fold1" else "f2")

    params = {f.name: {"k": i} for i, f in enumerate(folds)}
    out = run_bakeoff([PerFold("alpha", build, params), Column("beta", "f2")], ranked, folds,
                      reader=FakeReader(frames), sample_cap=CAP)
    assert built == [f.name for f in folds]
    assert out.params == {"alpha": params, "beta": {f.name: {} for f in folds}}
    res = out.results
    a1 = res[(res["model"] == "alpha") & (res["fold"] == "fold1")]
    a2 = res[(res["model"] == "alpha") & (res["fold"] == "fold2")]
    assert np.allclose(a1["proba"], ranked.set_index("event_id").loc[a1["event_id"], "f1"])
    assert np.allclose(a2["proba"], ranked.set_index("event_id").loc[a2["event_id"], "f2"])


def test_per_fold_model_must_keep_its_name(frames, ranked, folds):  # noqa: F811
    from research.bakeoff import PerFold
    with pytest.raises(ValueError, match="gamma"):
        run_bakeoff([PerFold("gamma", lambda f: Column("alpha", "f1"))], ranked, folds[:1],
                    reader=FakeReader(frames), sample_cap=CAP)
