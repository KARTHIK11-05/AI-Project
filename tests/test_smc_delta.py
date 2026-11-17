"""Task 3.2: the SMC/ICT confirmation delta (TRD 10 step 3, D48)."""
import numpy as np
import pandas as pd
import pytest

import config
from decision.smc_confirm import (SmcDelta, estimate_delta, event_statuses, measure_smc_delta,
                                  render_smc_delta)

pytestmark = pytest.mark.phase3

FOLDS = ["fold1", "fold2", "fold3", "fold4"]


def _sample(rates: dict, per_month: dict, months=48, seed=0):
    """Events with a status and a 0/1 label drawn at the given hit rate per status."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(months):
        start = pd.Timestamp("2017-01-01") + pd.DateOffset(months=m)
        for status, k in per_month.items():
            for i in range(k):
                rows.append((status, start + pd.Timedelta(days=i % 27),
                             int(rng.uniform() < rates[status])))
    return pd.DataFrame(rows, columns=["smc_status", "signal_date", "label"])


def test_delta_capped_at_0_05():
    rows = _sample({"confirm": 0.70, "neutral": 0.35, "conflict": 0.05},
                   {"confirm": 20, "neutral": 40, "conflict": 20})
    delta = estimate_delta(rows["label"], rows["smc_status"], rows["signal_date"])
    confirm, conflict = delta.effect("confirm"), delta.effect("conflict")
    assert confirm.diff > 0.2 and confirm.low > 0
    assert confirm.delta == pytest.approx(config.SMC_DELTA_CAP)
    assert conflict.diff < -0.2 and conflict.high < 0
    assert conflict.delta == pytest.approx(-config.SMC_DELTA_CAP)
    assert delta.scored
    assert delta.adjust(0.40, "confirm") == pytest.approx(0.45)
    assert delta.adjust(0.40, "conflict") == pytest.approx(0.35)
    assert delta.adjust(0.40, "neutral") == pytest.approx(0.40)
    assert delta.adjust(0.98, "confirm") == 1.0 and delta.adjust(0.02, "conflict") == 0.0
    with pytest.raises(ValueError):
        delta.adjust(0.4, "bullish")


def test_delta_below_cap_kept_as_measured():
    rows = _sample({"confirm": 0.39, "neutral": 0.36, "conflict": 0.36},
                   {"confirm": 400, "neutral": 400, "conflict": 10}, months=60, seed=2)
    confirm = estimate_delta(rows["label"], rows["smc_status"], rows["signal_date"]).effect("confirm")
    if confirm.low > 0:                                   # interval clear of zero
        assert confirm.delta == pytest.approx(confirm.diff)
        assert abs(confirm.delta) < config.SMC_DELTA_CAP


def test_delta_zero_when_interval_includes_zero():
    rows = _sample({"confirm": 0.38, "neutral": 0.35, "conflict": 0.33},
                   {"confirm": 3, "neutral": 10, "conflict": 3}, months=24, seed=1)
    delta = estimate_delta(rows["label"], rows["smc_status"], rows["signal_date"])
    for status in ("confirm", "conflict"):
        effect = delta.effect(status)
        assert effect.low <= 0 <= effect.high
        assert effect.delta == 0.0
        assert effect.diff != 0.0                       # the measured difference is still kept
    assert not delta.scored
    assert delta.adjust(0.4, "confirm") == 0.4
    text = render_smc_delta(delta, event_table_hash="ab" * 32, universe_date="2026-11-13")
    assert "display-only" in text


def test_status_with_no_events_gets_zero_delta():
    rows = _sample({"confirm": 0.5, "neutral": 0.35, "conflict": 0.2},
                   {"confirm": 10, "neutral": 30}, months=24)
    conflict = estimate_delta(rows["label"], rows["smc_status"], rows["signal_date"]).effect("conflict")
    assert conflict.n == 0 and conflict.delta == 0.0


def _events_and_results():
    events = pd.DataFrame({
        "event_id": ["A.NS:2016-05-02", "B.NS:2017-03-01", "C.NS:2019-06-03", "D.NS:2021-02-01",
                     "E.NS:2023-04-03", "F.NS:2025-05-02"],
        "ticker": ["A.NS", "B.NS", "C.NS", "D.NS", "E.NS", "F.NS"],
        "signal_date": pd.to_datetime(["2016-05-02", "2017-03-01", "2019-06-03", "2021-02-01",
                                       "2023-04-03", "2025-05-02"]),
        "label": [1, 0, 1, 0, 1, 0]})
    results = pd.DataFrame({
        "event_id": ["B.NS:2017-03-01", "C.NS:2019-06-03", "D.NS:2021-02-01",
                     "E.NS:2023-04-03", "F.NS:2025-05-02", "C.NS:2019-06-03"],
        "model": ["xgb", "xgb", "xgb", "xgb", "xgb", "lstm"],
        "fold": ["fold1", "fold2", "fold3", "fold4", "holdout", "fold2"],
        "label": [0, 1, 0, 1, 0, 1]})
    return events, results


def test_delta_measured_on_oos_events_only():
    events, results = _events_and_results()
    seen = []

    def status_fn(ticker, date):
        seen.append((ticker, pd.Timestamp(date)))
        return "neutral"

    delta, rows = measure_smc_delta(events, results, model_name="xgb", fold_names=FOLDS,
                                    status_fn=status_fn)
    assert sorted(t for t, _ in seen) == ["B.NS", "C.NS", "D.NS", "E.NS"]   # no training, no holdout
    assert delta.n_events == 4 and sorted(rows["event_id"]) == sorted(results.event_id[:4])
    with pytest.raises(ValueError, match="holdout"):
        measure_smc_delta(events, results, model_name="xgb", fold_names=FOLDS + ["holdout"],
                          status_fn=status_fn)


def test_status_only_computed_for_existing_events():
    events, _ = _events_and_results()
    calls = []

    def status_fn(ticker, date):
        calls.append((ticker, pd.Timestamp(date)))
        return {"A.NS": "confirm", "B.NS": "conflict"}.get(ticker, "neutral")

    statuses = event_statuses(events.iloc[:3], status_fn=status_fn)
    assert calls == list(zip(events.ticker[:3], events.signal_date[:3]))
    assert statuses.tolist() == ["confirm", "conflict", "neutral"]
    assert list(statuses.index) == list(events.index[:3])
    assert event_statuses(events.iloc[:0], status_fn=status_fn).empty
    with pytest.raises(ValueError, match="status"):
        event_statuses(events.iloc[:1], status_fn=lambda t, d: "strong")


def test_smc_delta_save_load_and_report(tmp_path):
    rows = _sample({"confirm": 0.70, "neutral": 0.35, "conflict": 0.05},
                   {"confirm": 20, "neutral": 40, "conflict": 20})
    delta = estimate_delta(rows["label"], rows["smc_status"], rows["signal_date"])
    path = delta.save(tmp_path / "smc_delta.json")
    assert SmcDelta.load(path) == delta
    assert b"\r\n" not in path.read_bytes()
    text = render_smc_delta(delta, event_table_hash="ab" * 32, universe_date="2026-11-13")
    assert text == render_smc_delta(delta, event_table_hash="ab" * 32, universe_date="2026-11-13")
    assert "SMC is scored" in text
    for status in ("confirm", "neutral", "conflict"):
        assert f"| {status} |" in text
