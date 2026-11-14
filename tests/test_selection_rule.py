"""Task 2.11: the PRD section 4 selection rule, fixed before any results exist (D41)."""
import numpy as np
import pandas as pd
import pytest

import config
from research.selection import Selection, paired_advantage, select_champion

pytestmark = pytest.mark.phase2

REGIMES = {"2017-18": "2017-01-01", "2019-20": "2019-01-01", "2021-22": "2021-01-01",
           "2023-24": "2023-01-01"}
N = 240                                      # trades per regime per model


def _trades(model, regime, start, r):
    days = pd.date_range(start, periods=len(r), freq="3D")
    return pd.DataFrame({"event_id": [f"E{regime}:{i}" for i in range(len(r))], "model": model,
                         "fold": regime, "regime": regime, "signal_date": days,
                         "proba": 0.5, "threshold": 0.0, "taken": True,
                         "label": (np.asarray(r) > 0).astype("int64"),
                         "r_multiple": np.asarray(r, dtype=float)})


def _base(seed=0):
    rng = np.random.default_rng(seed)
    return {regime: rng.choice([2.9, -1.1], size=N, p=[0.3, 0.7]) for regime in REGIMES}


def _results(spec, holdout_spec=None):
    """spec: model -> regime -> R array. Holdout: model -> R array."""
    frames = [_trades(m, reg, REGIMES[reg], r) for m, regs in spec.items() for reg, r in regs.items()]
    results = pd.concat(frames, ignore_index=True)
    holdout = None
    if holdout_spec is not None:
        holdout = pd.concat([_trades(m, "holdout", "2025-04-01", r) for m, r in holdout_spec.items()],
                            ignore_index=True)
    return results, holdout


def _shift(base, by, regimes=None):
    return {reg: r + (by if regimes is None or reg in regimes else 0.0) for reg, r in base.items()}


def _holdout_base(seed=9):
    return np.random.default_rng(seed).choice([2.9, -1.1], size=N, p=[0.3, 0.7])


def test_paired_advantage_on_known_trades():
    a = _trades("a", "x", "2020-01-01", np.full(60, 1.0))
    b = _trades("b", "x", "2020-01-01", np.full(60, 0.4))
    adv, draws = paired_advantage(a, b)
    assert adv == pytest.approx(0.6)
    assert np.allclose(draws, 0.6) and len(draws) == config.BOOTSTRAP_DRAWS


def test_challenger_wins_when_all_three_conditions_hold():
    base = _base()
    results, holdout = _results({"xgb": base, "ets": _shift(base, 0.5), "rule_baseline": base},
                                {"xgb": _holdout_base(), "ets": _holdout_base() + 0.5,
                                 "rule_baseline": _holdout_base()})
    sel = select_champion(results, holdout)
    assert isinstance(sel, Selection) and sel.champion == "ets" and sel.incumbent == "xgb"
    v = sel.verdicts["ets"]
    assert v.passes and v.ci_low > 0 and v.worse_regimes == [] and v.holdout_advantage > 0
    assert v.advantage == pytest.approx(0.5)


def test_fails_when_interval_includes_zero():
    base = _base()
    noisy = {reg: r + np.random.default_rng(3).normal(0.02, 2.0, len(r)) for reg, r in base.items()}
    results, holdout = _results({"xgb": base, "arima": noisy},
                                {"xgb": _holdout_base(), "arima": _holdout_base() + 0.5})
    sel = select_champion(results, holdout)
    v = sel.verdicts["arima"]
    assert v.ci_low <= 0 <= v.ci_high and not v.passes
    assert any("interval" in r for r in v.reasons) and sel.champion == "xgb"


def test_fails_when_worse_in_two_regimes():
    base = _base()
    two_up = _shift(_shift(base, 1.5, {"2017-18", "2019-20"}), -0.2, {"2021-22", "2023-24"})
    results, holdout = _results({"xgb": base, "lstm": two_up},
                                {"xgb": _holdout_base(), "lstm": _holdout_base() + 0.5})
    v = select_champion(results, holdout).verdicts["lstm"]
    assert v.ci_low > 0                                   # better overall ...
    assert v.worse_regimes == ["2021-22", "2023-24"]      # ... but worse in two regimes
    assert not v.passes and any("regime" in r for r in v.reasons)
    one_down = _shift(_shift(base, 1.5, {"2017-18", "2019-20", "2021-22"}), -0.2, {"2023-24"})
    results, holdout = _results({"xgb": base, "lstm": one_down},
                                {"xgb": _holdout_base(), "lstm": _holdout_base() + 0.5})
    assert select_champion(results, holdout).verdicts["lstm"].passes      # one is allowed


def test_fails_when_advantage_absent_on_holdout():
    base = _base()
    results, holdout = _results({"xgb": base, "garch": _shift(base, 0.5)},
                                {"xgb": _holdout_base(), "garch": _holdout_base() - 0.1})
    v = select_champion(results, holdout).verdicts["garch"]
    assert v.holdout_advantage < 0 and not v.passes and any("holdout" in r for r in v.reasons)
    results, _ = _results({"xgb": base, "garch": _shift(base, 0.5)})
    v = select_champion(results, None).verdicts["garch"]
    assert v.holdout_advantage is None and not v.passes
    assert any("holdout" in r for r in v.reasons)


def test_tie_goes_to_simpler_faster_model():
    """Two challengers pass and neither is clearly better than the other: the simpler one
    (SELECTION_COMPLEXITY order) wins; at equal complexity the faster one does."""
    base = _base()
    spec = {"xgb": base, "lstm": _shift(base, 0.5), "ets": _shift(base, 0.5)}
    hold = {"xgb": _holdout_base(), "lstm": _holdout_base() + 0.5, "ets": _holdout_base() + 0.5}
    results, holdout = _results(spec, hold)
    sel = select_champion(results, holdout)
    assert sorted(sel.tied) == ["ets", "lstm"] and sel.champion == "ets"
    assert config.SELECTION_COMPLEXITY.index("ets") < config.SELECTION_COMPLEXITY.index("lstm")
    same = {m: 1 for m in spec}
    sel = select_champion(results, holdout, complexity=same,
                          runtimes={"xgb": 5.0, "lstm": 10.0, "ets": 30.0})
    assert sel.champion == "lstm"


def test_clearly_better_challenger_beats_a_simpler_one():
    base = _base()
    spec = {"xgb": base, "lstm": _shift(base, 1.5), "ets": _shift(base, 0.5)}
    hold = {"xgb": _holdout_base(), "lstm": _holdout_base() + 1.5, "ets": _holdout_base() + 0.5}
    sel = select_champion(*_results(spec, hold))
    assert sel.tied == ["lstm"] and sel.champion == "lstm"


def test_reports_nothing_beats_baseline_as_valid_finding():
    base = _base()
    worse = _shift(base, -0.4)
    noisy = {reg: r + np.random.default_rng(5).normal(0.0, 2.0, len(r)) for reg, r in worse.items()}
    spec = {"rule_baseline": base, "xgb": worse, "arima": noisy}      # a small, unclear edge
    hold = {"rule_baseline": _holdout_base(), "xgb": _holdout_base() - 0.4,
            "arima": _holdout_base() - 0.35}
    sel = select_champion(*_results(spec, hold))
    assert sel.champion == "rule_baseline"                # the floor beats the incumbent
    assert not sel.verdicts["arima"].passes
    assert "No model beats xgb." in sel.findings
    assert "Nothing beats the rule baseline." in sel.findings
    assert not sel.beats_baseline


def test_incumbent_kept_and_finding_reported_when_no_challenger_passes():
    base = _base()
    spec = {"rule_baseline": _shift(base, -0.3), "xgb": base, "ets": _shift(base, -0.2)}
    hold = {"rule_baseline": _holdout_base() - 0.3, "xgb": _holdout_base(),
            "ets": _holdout_base() - 0.2}
    sel = select_champion(*_results(spec, hold))
    assert sel.champion == "xgb" and sel.tied == []
    assert sel.findings == ["No model beats xgb."]
    assert sel.beats_baseline and sel.baseline_verdict.ci_low > 0


def test_untaken_rows_are_not_trades_and_missing_regime_counts_as_worse():
    base = _base()
    ets = _shift(base, 0.8)
    results, holdout = _results({"xgb": base, "ets": ets},
                                {"xgb": _holdout_base(), "ets": _holdout_base() + 0.8})
    results.loc[(results["model"] == "ets") & (results["regime"] == "2019-20"), "taken"] = False
    v = select_champion(results, holdout).verdicts["ets"]
    assert "2019-20" in v.worse_regimes and v.passes          # one missing regime is allowed
    results.loc[(results["model"] == "ets") & (results["regime"] == "2021-22"), "taken"] = False
    assert not select_champion(results, holdout).verdicts["ets"].passes


def test_selection_is_pure_and_deterministic():
    base = _base()
    results, holdout = _results({"xgb": base, "ets": _shift(base, 0.5)},
                                {"xgb": _holdout_base(), "ets": _holdout_base() + 0.5})
    before = results.copy()
    a, b = select_champion(results, holdout), select_champion(results.iloc[::-1], holdout)
    assert a == b
    pd.testing.assert_frame_equal(results, before)


def test_missing_incumbent_raises():
    results, _ = _results({"ets": _base()})
    with pytest.raises(ValueError, match="xgb"):
        select_champion(results, None)


def test_bootstrap_is_paired_by_month():
    """Both models' trades are resampled with the same months, so swings that hit both in
    the same month cancel: a steady 0.1 R edge gives a narrow interval around 0.1."""
    days = pd.date_range("2020-01-01", periods=600, freq="D")
    month_effect = np.random.default_rng(8).normal(0, 3, 30)[days.month + 12 * (days.year - 2020) - 1]
    base = pd.DataFrame({"event_id": [f"E{i}" for i in range(600)], "signal_date": days,
                         "taken": True, "regime": "x"})
    a = base.assign(r_multiple=month_effect + 0.1)
    b = base.assign(r_multiple=month_effect)
    adv, draws = paired_advantage(a, b)
    assert adv == pytest.approx(0.1)
    assert np.nanpercentile(draws, 97.5) - np.nanpercentile(draws, 2.5) < 0.01
