"""Task 4.1: the labelled news set and its scoring runner (TRD 11.1, D57)."""
import json
import re
from collections import Counter

import pytest

import config
from agents import news_eval
from agents.news_eval import (INPUT_FIELDS, LABEL_FIELDS, LabelledSetError, inputs,
                              labelled_set_hash, load_labelled_set, majority_predictor, score,
                              validate_event)
from decision import vetoes

pytestmark = pytest.mark.phase4

TRD_CATEGORIES = ("leadership change", "executive death or tragedy", "governance or scandal",
                  "corporate action", "regulatory or legal", "macro shock",
                  "operational disruption")


@pytest.fixture(scope="module")
def events():
    return load_labelled_set()


def _event(i, category="other", state="confirmed", severity="low"):
    return {"id": f"T{i:02d}", "date": "2026-01-02", "tickers": ["AAA.NS"],
            "headline": f"Headline {i}", "summary": "Summary.",
            "sources": [{"name": "Exchange filing", "tier": 0}], "link": "https://example.com/a",
            "category": category, "state": state, "severity": severity, "note": "rule"}


def test_labelled_set_schema(events):
    for event in events:
        assert validate_event(event) == [], event["id"]
        assert set(event) == set(INPUT_FIELDS) | set(LABEL_FIELDS) | {"note"}
    ids = [event["id"] for event in events]
    assert len(ids) == len(set(ids))
    for event in events:
        names = [s["name"] for s in event["sources"]]
        assert len(names) == len(set(names)), event["id"]        # one entry per outlet
        for source in event["sources"]:
            if "repeats" in source:                              # repeats an outlet it is not
                assert source["repeats"] != source["name"], event["id"]


def test_labelled_set_has_at_least_45_events(events):
    assert config.NEWS_EVAL_MIN_EVENTS >= 45
    assert len(events) >= config.NEWS_EVAL_MIN_EVENTS


def test_every_category_has_at_least_3_examples(events):
    assert config.NEWS_EVAL_MIN_PER_CATEGORY >= 3
    counts = Counter(event["category"] for event in events)
    assert set(counts) == set(config.NEWS_CATEGORIES)
    assert min(counts[c] for c in config.NEWS_CATEGORIES) >= config.NEWS_EVAL_MIN_PER_CATEGORY, counts


def test_eval_runner_scores_a_dummy_classifier_correctly():
    events = [_event(1, "leadership change", "confirmed", "medium"),
              _event(2, "corporate action", "developing", "high"),
              _event(3, "corporate action", "confirmed", "low"),
              _event(4, "macro shock", "unconfirmed", "high")]
    seen = []

    def dummy(event):
        seen.append(set(event))
        return {"category": "corporate action", "severity": "high"}

    result = score(events, dummy)
    assert seen == [set(INPUT_FIELDS)] * 4               # never shown the labels or the note
    assert result.n == 4 and result.errors == 0
    assert result.fields == ("category", "severity")
    assert result.correct == {"category": 2, "severity": 2}
    assert result.accuracy == {"category": 0.5, "severity": 0.5}
    table = result.confusion["category"]
    assert list(table.index) == list(config.NEWS_CATEGORIES)
    assert list(table.columns) == list(config.NEWS_CATEGORIES)
    assert table.loc["corporate action", "corporate action"] == 2
    assert table.loc["leadership change", "corporate action"] == 1
    assert table.loc["macro shock", "corporate action"] == 1
    assert int(table.to_numpy().sum()) == 4
    assert result.misses.to_dict("records") == [
        {"id": "T01", "field": "category", "labelled": "leadership change", "answered": "corporate action"},
        {"id": "T01", "field": "severity", "labelled": "medium", "answered": "high"},
        {"id": "T03", "field": "severity", "labelled": "low", "answered": "high"},
        {"id": "T04", "field": "category", "labelled": "macro shock", "answered": "corporate action"}]


def test_invalid_missing_and_failing_answers_count_as_wrong():
    events = [_event(i, "leadership change") for i in range(1, 5)]
    answers = iter([{"category": "Leadership Change"}, {}, RuntimeError("boom"), "not a mapping"])

    def flaky(event):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    result = score(events, flaky, fields=("category",))
    assert result.correct == {"category": 0} and result.errors == 2
    assert list(result.misses["answered"]) == ["(invalid)", "(missing)", "(error)", "(error)"]
    assert list(result.confusion["category"].columns[-3:]) == ["(invalid)", "(missing)", "(error)"]
    with pytest.raises(ValueError, match="answered none"):
        score(events, lambda event: {"mood": "calm"})
    with pytest.raises(ValueError, match="not label fields"):
        score(events, lambda event: {}, fields=("mood",))


def test_labelled_set_is_frozen(tmp_path, events):
    assert labelled_set_hash(events) == news_eval.LABELLED_SET_HASH
    edited = [dict(event) for event in events]
    edited[0]["severity"] = "medium" if edited[0]["severity"] == "low" else "low"
    path = tmp_path / "edited.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in edited), encoding="utf-8")
    with pytest.raises(LabelledSetError, match="frozen"):
        load_labelled_set(path)
    # spacing, escaping and line endings do not change the hash
    crlf = tmp_path / "crlf.jsonl"
    crlf.write_bytes("\r\n".join(json.dumps(event, indent=None) for event in events).encode())
    assert load_labelled_set(crlf) == events


@pytest.mark.parametrize("change, problem", [
    (lambda e: e.pop("severity"), "missing severity"),
    (lambda e: e.update(category="gossip"), "category 'gossip'"),
    (lambda e: e.update(state="Confirmed"), "state 'Confirmed'"),
    (lambda e: e.update(date="19/11/2026"), "date"),
    (lambda e: e.update(tickers=[]), "tickers"),
    (lambda e: e.update(sources=[]), "sources"),
    (lambda e: e["sources"][0].update(tier=4), "tier"),
    (lambda e: e["sources"][0].update(tier=True), "tier"),
    (lambda e: e["sources"][0].update(names_company="no"), "names_company"),
    (lambda e: e["sources"][0].update(repeats=""), "repeats"),
    (lambda e: e["sources"][0].update(paywall=True), "unknown field(s) paywall"),
    (lambda e: e.update(link="http://example.com"), "link"),
    (lambda e: e.update(mood="calm"), "unknown field(s) mood"),
])
def test_validate_event_flags_problems(change, problem):
    event = _event(1)
    change(event)
    assert problem in " ".join(validate_event(event))


def test_small_unbalanced_or_repeated_set_is_refused(tmp_path):
    path = tmp_path / "small.jsonl"
    path.write_text("\n".join(json.dumps(_event(i)) for i in (1, 2, 2)), encoding="utf-8")
    with pytest.raises(LabelledSetError) as info:
        load_labelled_set(path, expected_hash=None)
    message = str(info.value)
    assert f"at least {config.NEWS_EVAL_MIN_EVENTS} are needed" in message
    assert "leadership change (0)" in message and "duplicate id(s): T02" in message
    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"id": "T01"}\nnot json\n', encoding="utf-8")
    with pytest.raises(LabelledSetError, match="line 2 is not JSON"):
        load_labelled_set(broken, expected_hash=None)


def _rule_state(sources):
    """TRD 11.1 (D57): count one source per outlet, leaving out repeats and official
    sources that do not name the company."""
    counted = {(s["name"], s["tier"]) for s in sources
               if "repeats" not in s and s.get("names_company", True)}
    tiers = Counter(tier for _, tier in counted)
    if tiers[0] or tiers[1] >= 2:
        return "confirmed"
    if tiers[1] or tiers[2] >= 2:
        return "developing"
    return "unconfirmed"


def test_labelled_states_follow_the_trust_rules(events):
    """The state labels are the mechanical result of the TRD 11.1 trust rules on each
    event's listed sources, and the set holds every state."""
    assert {event["id"]: _rule_state(event["sources"]) for event in events} == \
           {event["id"]: event["state"] for event in events}
    assert set(event["state"] for event in events) == set(config.NEWS_STATES)


def test_categories_match_trd_and_the_event_veto():
    assert config.NEWS_CATEGORIES == TRD_CATEGORIES + ("other",)
    assert vetoes.CONFIRMED in config.NEWS_STATES
    assert set(vetoes.VETO_SEVERITIES) <= set(config.NEWS_SEVERITIES)
    assert config.NEWS_SEVERITIES[-len(vetoes.VETO_SEVERITIES):] == vetoes.VETO_SEVERITIES
    assert len(config.NEWS_SOURCE_TIERS) == 4                  # TRD 11.1 tiers 0-3


def always_other(event):
    """A stand-in classifier for the command-line test."""
    return {"category": "other", "severity": "low"}


def always_confirmed(event):
    """A stand-in verifier for the command-line test."""
    return {"state": "confirmed"}


def test_majority_baseline(events):
    answer = majority_predictor(events)(inputs(events[0]))
    for field in LABEL_FIELDS:
        counts = Counter(event[field] for event in events)
        assert counts[answer[field]] == max(counts.values()), field


def test_command_prints_accuracy_tables(events, capsys):
    assert news_eval.main([]) == 0
    baseline = capsys.readouterr().out
    assert "## Majority baseline" in baseline and news_eval.LABELLED_SET_HASH in baseline
    assert all(f"| {field} |" in baseline for field in LABEL_FIELDS)
    assert news_eval.main([]) == 0
    assert capsys.readouterr().out == baseline                 # deterministic
    assert news_eval.main(["--classifier", "test_news_eval:always_other",
                           "--verifier", "test_news_eval:always_confirmed"]) == 0
    out = capsys.readouterr().out
    n = len(events)
    others = sum(event["category"] == "other" for event in events)
    confirmed = sum(event["state"] == "confirmed" for event in events)
    assert "## Classifier test_news_eval:always_other" in out
    assert f"| category | {others} of {n} |" in out
    assert "## Verifier test_news_eval:always_confirmed" in out
    assert f"| state | {confirmed} of {n} |" in out
    with pytest.raises(ValueError, match="MODULE:FUNC"):
        news_eval.main(["--classifier", "test_news_eval"])


# --- Task 4.9: the news evaluation report (reports/news_eval.md) --------------------------

def _report_runs(events, *, category_right=None):
    """Runs for the report from stand-in predictors: a perfect verifier, a rules classifier
    that gets the first `category_right` categories right, and the LLM run equal to it."""
    right = len(events) if category_right is None else category_right
    truth = {e["id"]: e for e in events}
    order = [e["id"] for e in events]

    def classifier(event):
        e = truth[event["id"]]
        wrong = next(c for c in config.NEWS_CATEGORIES if c != e["category"])
        return {"category": e["category"] if order.index(event["id"]) < right else wrong,
                "severity": e["severity"]}

    verifier = lambda event: {"state": truth[event["id"]]["state"]}
    return news_eval.report_runs(events, verifier=verifier, rules=classifier,
                                 with_llm=classifier, reset=lambda: None)


def test_news_eval_report_has_classification_and_verification_tables(events):
    short = len(events) - 5
    text = news_eval.render_news_report(_report_runs(events, category_right=short), events)
    assert text.startswith("# News evaluation\n")
    assert "## Summary" in text and "## Verification" in text and "## Classification" in text
    assert f"| Verification | state | {len(events)} of {len(events)} | 100.0% |" in text
    assert f"| category | {short} of {len(events)} |" in text
    for heading in ("### state", "### category", "### severity", "### Misses"):
        assert heading in text
    assert "| Labelled \\ answered |" in text                 # confusion tables
    # below the target: the shortfall is written up with the stories missed, for the owner
    target = config.NEWS_CLASSIFICATION_TARGET_PCT
    assert "## Shortfall against the target" in text and f"{target:.0f}%" in text
    missed = [e for e in events[short:]]
    assert all(e["id"] in text and e["headline"] in text for e in missed)
    assert "owner" in text.lower()
    met = news_eval.render_news_report(_report_runs(events), events)
    assert "## Shortfall against the target" not in met and "meets the target" in met


def test_news_eval_report_deterministic(events, tmp_path):
    runs = _report_runs(events, category_right=40)
    first = news_eval.render_news_report(runs, events)
    assert news_eval.render_news_report(_report_runs(events, category_right=40), events) == first
    assert news_eval.LABELLED_SET_HASH in first and config.config_hash() in first
    assert not re.search(r"\d{2}:\d{2}|20\d\d-\d\d-\d\dT", first)   # no timestamps
    path = news_eval.write_news_report(runs, events, tmp_path / "news_eval.md")
    assert path.read_text(encoding="utf-8") == first


def test_no_backtest_claim_statement_present(events):
    from decision.scanner import OVERLAY_NOTE, ScanResult, render_scan_timing
    assert "sentiment" in OVERLAY_NOTE.lower() and "fundamentals" in OVERLAY_NOTE.lower()
    assert "no backtest claim" in OVERLAY_NOTE.lower()
    assert OVERLAY_NOTE in news_eval.render_news_report(_report_runs(events), events)
    result = ScanResult(scan_id="2026-11-20:fake/v1", asof="2026-11-20", immediate=[],
                        watchlist=[], wait=True, stage_counts={"input": 1}, model_name="fake",
                        model_version="v1")
    assert result.note == OVERLAY_NOTE                        # every scan carries it
    timing = render_scan_timing(result, n_tickers=1, total_seconds=1.0, universe_date="2026-11-12",
                                fundamentals_live=False)
    assert OVERLAY_NOTE in timing


def test_report_command_writes_the_report(events, tmp_path, monkeypatch):
    runs = _report_runs(events, category_right=50)
    monkeypatch.setattr(news_eval, "report_runs", lambda evs, **kw: runs)
    out = tmp_path / "news_eval.md"
    assert news_eval.main(["--report", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == news_eval.render_news_report(runs, events)
