"""Task 2.14: the bake-off report, TRD section 9.4 layout (D44)."""
import json

import numpy as np
import pandas as pd
import pytest

import config
from research.bakeoff import BakeoffResult, RESULT_COLUMNS, write_results
from research.harness import make_folds, split_fold
from research.native_metrics import FORECAST_COLUMNS
from research.report import render_bakeoff, write_bakeoff_report
from research.selection import select_champion
from research.tuning import TuningResult
from test_harness_sim import DAYS, events, frames  # noqa: F401  (fixtures)

pytestmark = pytest.mark.phase2

MODELS = ["rule_baseline", "garch", "ets", "arima", "xgb", "lstm"]
SECTIONS = ["## 1. Setup", "## 2. Overall", "## 3. Per regime", "## 4. Probability quality",
            "## 5. Native forecasting metrics", "## 6. Runtime", "## 7. Holdout",
            "## 8. Recommendation"]
COMMIT = "b66078e"


@pytest.fixture(scope="module")
def folds():
    return make_folds(DAYS, include_holdout=True)


def _rows(events, fold, models, seed):
    test = split_fold(events, fold).test
    out = []
    for k, m in enumerate(models):
        rng = np.random.default_rng(seed + k)
        proba = np.clip(0.3 + 0.2 * test["label"].to_numpy() * (k % 3) / 2
                        + rng.normal(0, 0.15, len(test)), 0, 1)
        out.append(pd.DataFrame({
            "event_id": test["event_id"].to_numpy(), "model": m, "fold": fold.name,
            "regime": test["regime"].to_numpy(), "signal_date": test["signal_date"].to_numpy(),
            "proba": proba, "threshold": 0.3, "taken": proba >= 0.3,
            "label": test["label"].to_numpy(), "r_multiple": test["r_multiple"].to_numpy()}))
    return pd.concat(out, ignore_index=True)[list(RESULT_COLUMNS)]


@pytest.fixture(scope="module")
def inputs(events, folds):  # noqa: F811
    results = pd.concat([_rows(events, f, MODELS, 10 * i) for i, f in enumerate(folds[:-1])],
                        ignore_index=True)
    holdout = _rows(events, folds[-1], MODELS, 99)
    runtimes = pd.DataFrame([[m, f.name, 1.0 + i, 2.0 + i, 4.0 + i] for i, m in enumerate(MODELS)
                             for f in folds[:-1]],
                            columns=["model", "fold", "fit_seconds", "predict_seconds",
                                     "total_seconds"])
    native = []
    for m in ("arima", "ets", "garch"):
        for h in (1, 20):
            ids = results.loc[results["model"] == m, ["event_id", "signal_date"]].head(30)
            rng = np.random.default_rng(h)
            native.append(pd.DataFrame({
                "event_id": ids["event_id"].to_numpy(), "ticker": "T0.NS",
                "signal_date": ids["signal_date"].to_numpy(), "model": m, "horizon": h,
                "forecast_return": rng.normal(0, 0.01, 30) if m != "garch" else 0.0,
                "forecast_variance": rng.uniform(1e-4, 4e-4, 30) * h,
                "naive_variance": np.full(30, 2e-4 * h),
                "actual_return": rng.normal(0, 0.02, 30) * np.sqrt(h),
                "realised_variance": rng.uniform(1e-4, 4e-4, 30) * h}))
    native = pd.concat(native, ignore_index=True)[list(FORECAST_COLUMNS)].assign(fold="fold1")
    ablation = pd.concat([_rows(events, f, ["xgb", "xgb_no_garch"], 50 + i)
                          for i, f in enumerate(folds[:-1])], ignore_index=True)
    tuning = {m: {f.name: TuningResult({}, 0.2, 1 if m == "rule_baseline" else 50, 60.0 * (i + 1),
                                       "no_space" if m == "rule_baseline" else "trials", [])
                  for f in folds} for i, m in enumerate(MODELS)}
    return dict(results=results, holdout=holdout, runtimes=runtimes, native=native,
                ablation=ablation, tuning=tuning)


def _render(events, folds, inputs, **changes):  # noqa: F811
    kw = {**inputs, **changes}
    return render_bakeoff(kw["results"], events, folds=folds, holdout=kw["holdout"],
                          runtimes=kw["runtimes"], native=kw["native"], ablation=kw["ablation"],
                          tuning=kw["tuning"], selection_commit=COMMIT,
                          universe_date="2026-11-13")


def test_bakeoff_report_has_all_eight_sections(events, folds, inputs):  # noqa: F811
    text = _render(events, folds, inputs)
    assert text.startswith("# Bake-off report\n")
    positions = [text.index(s) for s in SECTIONS]
    assert positions == sorted(positions)
    assert "Universe as of 2026-11-13" in text and COMMIT in text
    for model in MODELS:
        assert f"| {model} |" in text
    for regime in ("2017-18", "2019-20", "2021-22", "2023-24"):
        assert f"### {regime}" in text
    for f in folds[:-1]:
        split = split_fold(events, f)
        assert f"| {f.name} | {len(split.train)} | {len(split.test)} |" in text


def test_report_notes_close_only_barriers_for_classical_models(events, folds, inputs):  # noqa: F811
    text = _render(events, folds, inputs)
    note = ("ARIMA, ETS and GARCH check both barriers on daily closes: simulated paths have no "
            "intraday highs, so their target hits are slightly understated.")
    assert text.count(note) >= 2                       # beside the main table and the native one


def test_report_recommendation_equals_selection_rule_output(events, folds, inputs):  # noqa: F811
    text = _render(events, folds, inputs)
    totals = inputs["runtimes"].groupby("model")["total_seconds"].sum().to_dict()
    sel = select_champion(inputs["results"], inputs["holdout"], runtimes=totals)
    section = text.split("## 8. Recommendation", 1)[1]
    assert f"**Recommended champion: {sel.champion}**" in section
    for finding in sel.findings:
        assert f"- {finding}" in section
    for model, v in sel.verdicts.items():
        assert f"| {model} | {v.advantage:+.3f} | {v.ci_low:+.3f} to {v.ci_high:+.3f} |" in section
        assert ("| yes |" if v.passes else "| no |") in section


def test_unscored_holdout_is_stated_and_blocks_replacement(events, folds, inputs):  # noqa: F811
    text = _render(events, folds, inputs, holdout=None)
    assert "The holdout has not been scored yet." in text
    assert "**Recommended champion: xgb**" in text


def test_report_rebuilds_from_parquet_without_refitting(events, folds, inputs, tmp_path,  # noqa: F811
                                                        monkeypatch):
    """Everything comes from the saved files; nothing is fitted, predicted or tuned."""
    def forbid(*a, **k):
        raise AssertionError("the report must not refit")

    import models.registry
    import research.bakeoff
    import research.harness
    import research.tuning
    for module, name in [(research.harness, "run_backtest"), (research.bakeoff, "run_bakeoff"),
                         (research.tuning, "tune"), (models.registry, "contender_class")]:
        monkeypatch.setattr(module, name, forbid)
    digest = "ab" * 32
    write_results(BakeoffResult(inputs["results"], {}, inputs["runtimes"], {}, digest),
                  tmp_path / "bakeoff_results.parquet")
    write_results(BakeoffResult(inputs["holdout"], {}, inputs["runtimes"].iloc[:0], {}, digest),
                  tmp_path / "holdout_results.parquet")
    write_results(BakeoffResult(inputs["ablation"], {}, inputs["runtimes"].iloc[:0], {}, digest),
                  tmp_path / "ablation_results.parquet")
    inputs["native"].to_parquet(tmp_path / "native_forecasts.parquet", index=False)
    (tmp_path / "tuning_results.json").write_text(json.dumps({"results": {
        m: {f: r.to_dict() for f, r in fs.items()} for m, fs in inputs["tuning"].items()}}))
    path = write_bakeoff_report(tmp_path / "bakeoff.md", reports_dir=tmp_path, events=events,
                                folds=folds, selection_commit=COMMIT, universe_date="2026-11-13")
    text = path.read_text(encoding="utf-8")
    assert b"\r\n" not in path.read_bytes()
    assert all(s in text for s in SECTIONS)
    assert f"- Event table hash: `{digest}`" in text
    assert "## 7. Holdout" in text and "has not been scored" not in text


def test_bakeoff_report_deterministic(events, folds, inputs):  # noqa: F811
    first = _render(events, folds, inputs)
    shuffled = {k: (v.iloc[::-1] if isinstance(v, pd.DataFrame) else v) for k, v in inputs.items()}
    assert _render(events, folds, shuffled) == first
    assert _render(events.iloc[::-1], folds, inputs) == first


def test_main_table_counts_only_taken_trades(events, folds, inputs):  # noqa: F811
    text = _render(events, folds, inputs)
    overall = text.split("## 2. Overall", 1)[1].split("## 3.", 1)[0]
    res = inputs["results"]
    for m in MODELS:
        n = int(res.loc[res["model"] == m, "taken"].sum())
        assert f"| {m} | {n} |" in overall
        assert n < int((res["model"] == m).sum())          # some events were not taken


def test_findings_are_listed(events, folds, inputs):  # noqa: F811
    xgb = inputs["results"][inputs["results"]["model"] == "xgb"]
    same = pd.concat([xgb.assign(model=m) for m in MODELS], ignore_index=True)
    hold = inputs["holdout"][inputs["holdout"]["model"] == "xgb"]
    same_hold = pd.concat([hold.assign(model=m) for m in MODELS], ignore_index=True)
    text = _render(events, folds, inputs, results=same, holdout=same_hold)
    section = text.split("## 8. Recommendation", 1)[1]
    assert "**Recommended champion: xgb**" in section
    assert "- No model beats xgb." in section and "- Nothing beats the rule baseline." in section


# --- the champion is refitted on 2011-2024 and recorded (Task 2.14) ----------------------

def test_record_champion_refits_on_the_holdout_folds_training_rows(tmp_path, monkeypatch,
                                                                   frames, events, folds):  # noqa: F811
    from conftest import FakeReader
    from features.events import event_table_hash
    from models import registry
    from research import fold_runs
    from research.bakeoff import harness_hash
    from research.selection import Selection
    from test_holdout_lock import Recorder
    monkeypatch.setattr(registry, "CONTENDERS", {"fake_tuned": "test_holdout_lock:Recorder"})
    Recorder.fits.clear()
    root = tmp_path / "registry"
    params = {"fake_tuned": {f.name: {"c": 0.2} for f in folds}}
    params["fake_tuned"]["holdout"] = {"c": 0.66}
    registry.write_frozen_params(params, event_table_hash=event_table_hash(events),
                                 config_hash=config.config_hash(), harness_hash=harness_hash(),
                                 root=root)
    selection = Selection("fake_tuned", "xgb", {}, ["fake_tuned"], True, None, [])
    champion = fold_runs.record_champion(events, selection, reader=FakeReader(frames),
                                         fold=folds[-1], registry_root=root)
    assert champion == registry.read_champion(root=root)
    assert (champion.model_name, champion.version) == ("fake_tuned", "v1")
    assert champion.trained_through == "2024-12-31" and champion.threshold is None
    assert champion.calibration_path is None and champion.quadrant_medians is None
    assert champion.event_table_hash == event_table_hash(events)
    model = registry.load_champion(root=root)
    assert model.c == 0.66
    (fitted, asof), = [f for f in Recorder.fits]
    assert asof == pd.Timestamp("2024-12-31")
    assert list(fitted["event_id"]) == list(split_fold(events, folds[-1]).train["event_id"])
