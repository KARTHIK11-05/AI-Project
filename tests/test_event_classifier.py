"""Task 4.4: the rule-based event classifier (TRD 11.1, D57, D60).

Every example here is invented ("Acme"); none is taken from the labelled set.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import config
from agents import event_classifier as ec
from agents import news_eval
from data.build_universe import read_universe

pytestmark = pytest.mark.phase4

SOURCE = Path(ec.__file__).read_text(encoding="utf-8")


def cat(headline, summary=""):
    return ec.classify(headline, summary).category


def sev(headline, summary=""):
    return ec.classify(headline, summary).severity


# --- One clear example per category -------------------------------------------------------

def test_leadership_change():
    assert cat("Acme Corp CEO resigns with immediate effect") == "leadership change"
    assert cat("Acme Corp appoints new chief financial officer") == "leadership change"


def test_executive_death_or_tragedy():
    assert cat("Acme Corp founder and chairman passes away at 72") == "executive death or tragedy"
    assert cat("Acme Corp managing director missing since Monday") == "executive death or tragedy"


def test_governance_or_scandal():
    assert cat("Short seller alleges accounting fraud at Acme Corp") == "governance or scandal"
    assert cat("Acme Corp discloses irregularities found in forensic audit") == "governance or scandal"


def test_corporate_action():
    assert cat("Acme Corp board approves 1:1 bonus issue") == "corporate action"
    assert cat("Acme Corp to acquire rival in all-cash deal") == "corporate action"


def test_regulatory_or_legal():
    assert cat("Court rules against Acme Corp in contract dispute") == "regulatory or legal"
    assert cat("Drug regulator issues warning letter to Acme Pharma plant") == "regulatory or legal"


def test_macro_shock():
    assert cat("Central bank unexpectedly raises repo rate by 50 basis points") == "macro shock"
    assert cat("Government imposes 20% export duty on steel") == "macro shock"


def test_operational_disruption():
    assert cat("Fire breaks out at Acme Corp main plant, production halted") == "operational disruption"
    assert cat("Ransomware attack hits Acme Corp systems") == "operational disruption"


def test_unrelated_headline_is_other():
    assert cat("Weather to stay sunny this weekend") == "other"
    assert cat("Acme Corp to be included in benchmark index") == "other"
    assert cat("") == "other"


# --- The TRD 11.1 tie rules ---------------------------------------------------------------

def test_tie_rules():
    # misconduct is governance even when an authority acts
    assert cat("Market regulator bars Acme promoters over fund diversion") == "governance or scandal"
    # workers killed in an accident are operational; a key person's death is not
    assert cat("Three workers killed in explosion at Acme plant") == "operational disruption"
    # a resignation is leadership change even when a scandal caused it
    assert cat("Acme CEO quits amid fraud probe") == "leadership change"
    # the headline is the main event; the summary is read only when it names none
    assert cat("Acme Corp announces dividend", "The chairman resigned last year.") == "corporate action"
    assert cat("Acme Corp update", "The company said its CFO has resigned.") == "leadership change"


def test_severity_levels_assigned():
    assert sev("Acme Corp declares interim dividend") == "low"
    assert sev("Acme Corp appoints new chief financial officer") == "medium"
    assert sev("Acme Corp CEO resigns with immediate effect") == "high"
    assert sev("Banking regulator cancels licence of Acme Bank") == "critical"
    assert sev("Acme Corp says outage fixed, services restored") == "medium"
    assert sev("Market crash wipes out investor wealth") == "critical"
    assert sev("Acme Corp to be included in benchmark index") == "low"
    for headline in ["Acme CEO quits", "Fire at Acme plant", "Weather update", "Acme bonus issue",
                     "Acme founder dies", "Repo rate raised", "Short seller report on Acme"]:
        c = ec.classify(headline)
        assert c.category in config.NEWS_CATEGORIES and c.severity in config.NEWS_SEVERITIES
        assert c.rule                                     # every answer names its rule


def test_classifier_deterministic():
    headline = "Acme Corp CEO resigns amid fraud probe; board appoints interim chief"
    assert len({ec.classify(headline, "x") for _ in range(5)}) == 1
    event = {"id": "z", "date": "2026-11-19", "tickers": ["ACME.NS"], "headline": headline,
             "summary": "x", "sources": [], "link": "https://x.example"}
    assert ec.predict(event) == ec.predict({**event, "id": "other", "tickers": ["B.NS"],
                                            "link": "https://y.example", "sources": [{"name": "X", "tier": 3}]})
    assert set(ec.predict(event)) == {"category", "severity"}


def test_rules_cover_config_categories():
    assert set(ec.category_rules()) <= set(config.NEWS_CATEGORIES)
    assert set(ec.category_rules()) | {ec.OTHER} == set(config.NEWS_CATEGORIES)


def test_classifier_has_no_text_from_the_labelled_set():
    """D57: no company name, ticker, id or headline phrase from the labelled set appears in
    the classifier's code, so the classifier cannot have been fitted to the set's stories."""
    events = news_eval.load_labelled_set()
    words = " ".join(re.findall(r"[a-z0-9]+", SOURCE.lower()))
    padded = f" {words} "

    symbols = {t.rsplit(".", 1)[0] for e in events for t in e["tickers"]}
    hits = [s for s in symbols if re.search(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", SOURCE)]
    assert not hits, f"tickers in the classifier: {hits}"

    ids = {e["id"] for e in events}
    assert not [i for i in ids if re.search(rf"\b{re.escape(i)}\b", SOURCE)]

    universe = read_universe()
    names = universe[universe["ticker"].isin({t for e in events for t in e["tickers"]})]["name"]
    suffix = re.compile(r"\b(limited|ltd|l)\b\.?$", re.IGNORECASE)
    cores = {" ".join(re.findall(r"[a-z0-9]+", suffix.sub("", n).lower())) for n in names}
    assert not [c for c in cores if c and f" {c} " in padded], "company names in the classifier"

    phrases = set()
    for e in events:
        w = re.findall(r"[a-z0-9]+", e["headline"].lower())
        phrases |= {" ".join(w[i:i + 4]) for i in range(len(w) - 3)}
    assert not [p for p in phrases if f" {p} " in padded], "headline phrases in the classifier"


def test_labelled_set_accuracy_is_recorded():
    """The first score on the labelled set (TRD 11.1, D60) is a floor: a later change to the
    rules may not lower it."""
    result = news_eval.score(news_eval.load_labelled_set(), ec.predict,
                             fields=news_eval.CLASSIFIER_FIELDS)
    assert result.correct["category"] >= RECORDED["category"]
    assert result.correct["severity"] >= RECORDED["severity"]


# correct of 52 on the first and only scoring run, before any rule saw a miss (D60):
# category 86.5%, severity 69.2%
RECORDED = {"category": 45, "severity": 36}


# --- The LLM for stories the rules are unsure of (D61) -------------------------------------

class FakeLLM:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_llm_asked_only_when_the_rules_are_unsure():
    llm = FakeLLM('{"category": "macro shock", "severity": "high"}')
    sure = ec.classify("Acme Corp board approves 1:1 bonus issue", llm=llm)
    assert llm.prompts == [] and sure.category == "corporate action" and sure.rule == "capital or ownership"

    none = ec.classify("Weather to stay sunny this weekend", llm=llm)          # no rule matches
    assert len(llm.prompts) == 1
    assert (none.category, none.severity, none.rule) == ("macro shock", "high", "llm")

    two = ec.classify("Acme CEO quits amid fraud probe", llm=llm)              # two categories match
    assert len(llm.prompts) == 2 and two.rule == "llm"
    assert ec.unsure("Acme CEO quits amid fraud probe")
    assert not ec.unsure("Three workers killed in explosion at Acme plant")    # one tie rule, one answer


def test_llm_failure_or_bad_answer_falls_back_to_rules():
    headline = "Weather to stay sunny this weekend"
    for answer in [ConnectionError("Ollama is not running"), "not json", '{"category": "gossip"}',
                   '{"category": "other", "severity": "huge"}', '["other", "low"]']:
        c = ec.classify(headline, llm=FakeLLM(answer))
        assert (c.category, c.severity) == ("other", "low")
        assert c.rule.startswith("rules (llm ")


def test_llm_prompt_holds_the_written_rules_and_the_story():
    llm = FakeLLM('{"category": "other", "severity": "low"}')
    ec.classify("Weather to stay sunny this weekend", "Rain expected next week.", llm=llm)
    (prompt,) = llm.prompts
    for name in config.NEWS_CATEGORIES + config.NEWS_SEVERITIES:
        assert f'"{name}"' in prompt
    assert "Weather to stay sunny this weekend" in prompt and "Rain expected next week." in prompt
    assert "misconduct is governance or scandal even when" in prompt          # the TRD tie rules
    assert ec.build_prompt("h", "s") == ec.build_prompt("h", "s")


def test_ollama_request_is_deterministic():
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": '{"category": "other", "severity": "low"}'}

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        return Response()

    assert ec.ollama_llm("hello", post=post) == '{"category": "other", "severity": "low"}'
    ((url, body, timeout),) = calls
    assert url == config.NEWS_LLM_URL and timeout == config.NEWS_LLM_TIMEOUT_SECONDS
    assert body["model"] == config.NEWS_LLM_MODEL and body["prompt"] == "hello"
    assert body["format"] == "json" and body["stream"] is False and body["think"] is False
    assert body["options"] == {"temperature": 0, "seed": config.SEED}


@pytest.mark.network
def test_real_llm_answers_in_the_allowed_labels():
    """Ollama with config.NEWS_LLM_MODEL must be running."""
    for headline in ["Weather to stay sunny this weekend", "Acme CEO quits amid fraud probe"]:
        c = ec.classify(headline, llm=ec.ollama_llm)
        assert c.rule == "llm", c
        assert c.category in config.NEWS_CATEGORIES and c.severity in config.NEWS_SEVERITIES


def cold_start():
    """Unload the model, so the next call loads it fresh. Ollama reuses the prompt's shared
    start (the label rules) from earlier calls, and a borderline answer can depend on which
    call computed it; from a cold start the run is always the same (D64)."""
    ec.unload_llm()


def test_unload_llm_asks_ollama_to_drop_the_model():
    calls = []

    class Reply:
        def raise_for_status(self):
            calls.append("checked")

    def post(url, *, json, timeout):
        calls.append((url, json, timeout))
        return Reply()

    ec.unload_llm(post=post)
    assert calls == [(config.NEWS_LLM_URL, {"model": config.NEWS_LLM_MODEL, "keep_alive": 0},
                      config.NEWS_LLM_TIMEOUT_SECONDS), "checked"]


@pytest.mark.network
def test_labelled_set_accuracy_with_llm_is_recorded():
    """The scoring run with config.NEWS_LLM_MODEL from a cold start (D61, model D62, D64) is
    a floor, and a second cold-start run gives the same answers."""
    runs = []
    for _ in range(2):
        cold_start()
        runs.append(news_eval.score(news_eval.load_labelled_set(), ec.predict_with_llm,
                                    fields=news_eval.CLASSIFIER_FIELDS))
    first, second = runs
    assert first.errors == 0
    assert first.correct == second.correct and first.misses.equals(second.misses)
    assert first.correct["category"] >= RECORDED_WITH_LLM["category"]
    assert first.correct["severity"] >= RECORDED_WITH_LLM["severity"]


# correct of 52 with qwen3.5:9b from a cold start (D62, D64): category 90.4%, severity 73.1%;
# 10 of the 52 stories went to the LLM. Qwen2.5 (D61) had given 48 and 37. The 39 first
# recorded for severity came from a warm model (one borderline story, S37, flips).
RECORDED_WITH_LLM = {"category": 47, "severity": 38}
RECORDED_WITH_LLM_MODEL = "qwen3.5:9b"


def test_llm_floor_belongs_to_the_configured_model():
    """A different NEWS_LLM_MODEL needs its own scoring run and decision row (D62)."""
    assert config.NEWS_LLM_MODEL == RECORDED_WITH_LLM_MODEL
