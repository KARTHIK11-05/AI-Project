"""The study PDFs (D95): `python -m research.study_pdfs`.

The bake-off report and its technical metrics as PDFs for readers outside the project, built
from the saved results only. The metrics are checked against their definitions (and
scikit-learn where it has them); the PDF layout is checked for pages, tables that do not fit
on one page, and identical bytes on a second run.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

from research import study_pdfs as sp

pytestmark = pytest.mark.phase5


def _results(model, proba, label, taken, *, start="2017-01-02"):
    n = len(proba)
    days = pd.bdate_range(start, periods=n, freq="7B")
    return pd.DataFrame({"event_id": [f"{model}-{i}" for i in range(n)], "model": model,
                         "fold": "fold1", "regime": "2017-18", "signal_date": days,
                         "proba": proba, "threshold": 0.5, "taken": taken, "label": label,
                         "r_multiple": np.where(np.asarray(label) == 1, 3.0, -1.0)})


def _events(results):
    ids = results["event_id"]
    sd = pd.to_datetime(results["signal_date"])
    return pd.DataFrame({"event_id": ids, "return_pct": np.where(results["label"] == 1, 12.0, -4.0),
                         "days_held": 5, "entry_date": sd + pd.Timedelta(days=1),
                         "exit_date": sd + pd.Timedelta(days=8), "outcome": "target"})


RNG = np.random.default_rng(7)
PROBA = RNG.uniform(0, 1, 60).round(3)
LABEL = (RNG.uniform(0, 1, 60) < 0.25 + 0.5 * PROBA).astype(int)
TAKEN = PROBA >= 0.5


def test_classification_matches_the_definitions():
    row = sp.classification_table(_results("m", PROBA, LABEL, TAKEN), ["m"]).iloc[0]
    tp = int((TAKEN & (LABEL == 1)).sum()); fp = int((TAKEN & (LABEL == 0)).sum())
    fn = int((~TAKEN & (LABEL == 1)).sum()); tn = int((~TAKEN & (LABEL == 0)).sum())
    assert (row.tp, row.fp, row.fn, row.tn, row.taken) == (tp, fp, fn, tn, tp + fp)
    assert row.precision == pytest.approx(tp / (tp + fp))
    assert row.recall == pytest.approx(tp / (tp + fn))
    assert row.specificity == pytest.approx(tn / (tn + fp))
    assert row.mcc == pytest.approx(matthews_corrcoef(LABEL, TAKEN.astype(int)))
    assert row.lift == pytest.approx(row.precision / LABEL.mean())


def test_a_model_that_takes_everything_has_no_mcc():
    row = sp.classification_table(_results("m", PROBA, LABEL, np.ones(60, bool)), ["m"]).iloc[0]
    assert row.recall == 1.0 and row.specificity == 0.0 and math.isnan(row.mcc)


def test_probability_quality_matches_sklearn():
    row = sp.probability_table(_results("m", PROBA, LABEL, TAKEN), ["m"]).iloc[0]
    assert row.roc_auc == pytest.approx(roc_auc_score(LABEL, PROBA))
    assert row.pr_auc == pytest.approx(average_precision_score(LABEL, PROBA))
    base = LABEL.mean()
    brier = np.mean((PROBA - LABEL) ** 2)
    assert row.brier == pytest.approx(brier)
    assert row.brier_skill == pytest.approx(1 - brier / (base * (1 - base)))


def test_constant_probabilities_have_no_roc_auc():
    row = sp.probability_table(_results("m", np.full(60, 0.4), LABEL, TAKEN), ["m"]).iloc[0]
    assert math.isnan(row.roc_auc)


def test_trading_table_profit_factor_and_payoff():
    results = _results("m", PROBA, LABEL, TAKEN)
    row = sp.trading_table(results, _events(results), ["m"]).iloc[0]
    wins, losses = int((TAKEN & (LABEL == 1)).sum()), int((TAKEN & (LABEL == 0)).sum())
    assert row.trades == wins + losses
    assert row.total_r == pytest.approx(3.0 * wins - losses)
    assert row.profit_factor == pytest.approx(3.0 * wins / losses)
    assert row.avg_win == 3.0 and row.avg_loss == -1.0 and row.payoff == 3.0


def test_metrics_report_states_key_points_from_the_numbers():
    a = _results("xgb", PROBA, LABEL, TAKEN)
    b = _results("rule_baseline", PROBA, LABEL, np.ones(60, bool))
    results = pd.concat([a, b], ignore_index=True)
    events = pd.concat([_events(a), _events(b)], ignore_index=True)
    text = sp.render_metrics(results, results.assign(fold="holdout"), events, champion="xgb",
                             meta={"event_table_hash": "e" * 64, "config_hash": "c" * 64},
                             universe_date="2026-11-13")
    precision = (TAKEN & (LABEL == 1)).sum() / TAKEN.sum() * 100
    assert f"precision {precision:.1f}%" in text
    assert "## 1. Walk-forward test folds" in text and "## 2. Holdout, scored once" in text
    assert "e" * 16 in text and "not a live track record" in text
    assert text == sp.render_metrics(results, results.assign(fold="holdout"), events,
                                     champion="xgb", meta={"event_table_hash": "e" * 64,
                                                           "config_hash": "c" * 64},
                                     universe_date="2026-11-13")


# --- the PDF layout ----------------------------------------------------------------------

MD = "\n".join(["# Title", "", "A paragraph with `code`, **bold** and a $ sign.", "",
                "- a bullet that is long enough " * 3, "", "## Table", "",
                "| A | B | C |", "| --- | --- | --- |"]
               + [f"| row {i} | {i * 1.5:.2f} | {'word ' * (i % 9)} |" for i in range(120)])


def test_blocks_parse_headings_bullets_and_tables():
    blocks = sp.parse_markdown(MD)
    kinds = [b[0] for b in blocks]
    assert kinds[:4] == ["heading", "paragraph", "bullet", "heading"]
    table = blocks[4]
    assert table[0] == "table" and table[1][0] == ["A", "B", "C"] and len(table[1]) == 121
    assert blocks[1][1] == "A paragraph with code, bold and a $ sign."


def test_a_long_table_spans_pages(tmp_path):
    pages = sp.layout(MD, title="Test")
    assert len(pages) >= 2
    first_column_headers = [op for page in pages for op in page
                            if op[0] == "text" and op[3] == "A" and op[5]]
    assert len(first_column_headers) >= 2                    # the header repeats on the next page
    assert sp.write_markdown_pdf(MD, tmp_path / "t.pdf", title="Test").read_bytes().startswith(b"%PDF")


def test_same_markdown_same_bytes(tmp_path):
    a = sp.write_markdown_pdf(MD, tmp_path / "a.pdf", title="Test").read_bytes()
    b = sp.write_markdown_pdf(MD, tmp_path / "b.pdf", title="Test").read_bytes()
    assert a == b
