"""The labelled news set and its scoring runner (Task 4.1, TRD 11.1, D57).

The set at `config.NEWS_LABELLED_PATH` holds real Indian market news events, one JSON
object per line. Each event carries the fields a news module sees (`INPUT_FIELDS`) and
three labels (`LABEL_FIELDS`): a category from `config.NEWS_CATEGORIES`, the
verification state its listed sources support (`config.NEWS_STATES`) and a severity
(`config.NEWS_SEVERITIES`), set by the written rules in TRD 11.1 before any classifier
code existed, plus a `note` naming the rule that decided them. A source has a `name`
and a trust `tier` (its position in `config.NEWS_SOURCE_TIERS`); it may add a `note`,
say it only `repeats` another outlet's report, or say it does not name the company
(`names_company: false`).

The set is frozen: `load_labelled_set` refuses content whose canonical hash is not
`LABELLED_SET_HASH`, so a news module is scored against the set and the set is never
edited to raise a score. Changing it needs a decision-log row and a new hash.

`score` runs a predictor over the events. A predictor takes one event's input fields
(never its labels or note) and returns some of the label fields: a classifier returns
category and severity, a verifier returns state. An answer outside the allowed
values, a missing answer and a predictor error all count as wrong.

    python -m agents.news_eval [--classifier MODULE:FUNC] [--verifier MODULE:FUNC]
    python -m agents.news_eval --report [--out PATH]     # reports/news_eval.md (Task 4.9)

prints the accuracy tables. With no predictor it scores the majority baseline, which
gives every event the most common label of each field: the floor a module must beat.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import pandas as pd

import config

INPUT_FIELDS = ("id", "date", "tickers", "headline", "summary", "sources", "link")
LABEL_FIELDS = ("category", "state", "severity")
NOTE_FIELD = "note"
SOURCE_FIELDS = ("name", "tier", "note", "repeats", "names_company")   # name and tier required
ALLOWED = {"category": config.NEWS_CATEGORIES, "state": config.NEWS_STATES,
           "severity": config.NEWS_SEVERITIES}
CLASSIFIER_FIELDS = ("category", "severity")
VERIFIER_FIELDS = ("state",)
INVALID, MISSING, ERROR = "(invalid)", "(missing)", "(error)"   # wrong answers, as tabled

# Canonical hash of the frozen set (D57); it changes only with a decision-log row.
LABELLED_SET_HASH = "2da86441b5b2f68866ce088ee2da58786bef97c62d3ea0f4ff78c6777b797ec0"

Predictor = Callable[[Mapping[str, object]], Mapping[str, object]]

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class LabelledSetError(ValueError):
    """The labelled set is malformed, too small or unbalanced, or not the frozen one."""


@dataclass(frozen=True)
class EvalResult:
    """One predictor scored over labelled events."""
    n: int
    fields: tuple[str, ...]              # label fields scored, in LABEL_FIELDS order
    correct: dict[str, int]              # field -> events answered correctly
    accuracy: dict[str, float]           # field -> correct / n
    confusion: dict[str, pd.DataFrame]   # field -> counts, labelled (rows) by answered (columns)
    misses: pd.DataFrame                 # id, field, labelled, answered; event order, then field
    errors: int                          # events whose predictor raised or returned no mapping


# --- the labelled set -----------------------------------------------------------------
def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _source_problems(eid: str, i: int, source: object) -> list[str]:
    where = f"{eid}: source {i + 1}"
    if not isinstance(source, dict):
        return [f"{where} is not an object"]
    problems = []
    unknown = sorted(set(source) - set(SOURCE_FIELDS))
    if unknown:
        problems.append(f"{where} has unknown field(s) {', '.join(unknown)}")
    if not _text(source.get("name")):
        problems.append(f"{where} needs a name")
    tier = source.get("tier")
    if isinstance(tier, bool) or not isinstance(tier, int) or not 0 <= tier < len(config.NEWS_SOURCE_TIERS):
        problems.append(f"{where} tier must be an int from 0 to {len(config.NEWS_SOURCE_TIERS) - 1}")
    for key in ("note", "repeats"):
        if key in source and not _text(source[key]):
            problems.append(f"{where} {key} must be non-empty text")
    if "names_company" in source and not isinstance(source["names_company"], bool):
        problems.append(f"{where} names_company must be true or false")
    return problems


def validate_event(event: Mapping) -> list[str]:
    """Problems with one labelled event; empty when it is well formed."""
    eid = str(event.get("id", "?"))
    required = set(INPUT_FIELDS) | set(LABEL_FIELDS)
    problems = []
    missing = sorted(required - set(event))
    if missing:
        problems.append(f"{eid}: missing {', '.join(missing)}")
    unknown = sorted(set(event) - required - {NOTE_FIELD})
    if unknown:
        problems.append(f"{eid}: unknown field(s) {', '.join(unknown)}")
    if missing:
        return problems
    if not _text(event["id"]):
        problems.append(f"{eid}: id must be non-empty text")
    day = event["date"]
    try:
        ok_date = isinstance(day, str) and bool(_ISO_DATE.fullmatch(day)) and bool(date.fromisoformat(day))
    except ValueError:
        ok_date = False
    if not ok_date:
        problems.append(f"{eid}: date must be YYYY-MM-DD")
    tickers = event["tickers"]
    if not (isinstance(tickers, list) and tickers and all(_text(t) for t in tickers)):
        problems.append(f"{eid}: tickers must be a non-empty list of names")
    for key in ("headline", "summary"):
        if not _text(event[key]):
            problems.append(f"{eid}: {key} must be non-empty text")
    if not (isinstance(event["link"], str) and event["link"].startswith("https://")):
        problems.append(f"{eid}: link must be an https:// address")
    sources = event["sources"]
    if not (isinstance(sources, list) and sources):
        problems.append(f"{eid}: sources must be a non-empty list")
    else:
        for i, source in enumerate(sources):
            problems += _source_problems(eid, i, source)
    for key in LABEL_FIELDS:
        if event[key] not in ALLOWED[key]:
            problems.append(f"{eid}: {key} {event[key]!r} is not one of {', '.join(ALLOWED[key])}")
    if NOTE_FIELD in event and not isinstance(event[NOTE_FIELD], str):
        problems.append(f"{eid}: note must be text")
    return problems


def validate_set(events: Sequence[Mapping]) -> list[str]:
    """Problems with a whole labelled set: each event's, then duplicate ids, the size
    rule (`NEWS_EVAL_MIN_EVENTS`) and the balance rule (`NEWS_EVAL_MIN_PER_CATEGORY`)."""
    problems = [p for event in events for p in validate_event(event)]
    ids = Counter(str(event.get("id")) for event in events)
    repeated = sorted(i for i, n in ids.items() if n > 1)
    if repeated:
        problems.append(f"duplicate id(s): {', '.join(repeated)}")
    if len(events) < config.NEWS_EVAL_MIN_EVENTS:
        problems.append(f"{len(events)} events; at least {config.NEWS_EVAL_MIN_EVENTS} are needed")
    counts = Counter(event.get("category") for event in events)
    thin = [f"{c} ({counts[c]})" for c in config.NEWS_CATEGORIES
            if counts[c] < config.NEWS_EVAL_MIN_PER_CATEGORY]
    if thin:
        problems.append(f"fewer than {config.NEWS_EVAL_MIN_PER_CATEGORY} events in: {', '.join(thin)}")
    return problems


def labelled_set_hash(events: Iterable[Mapping]) -> str:
    """SHA-256 of the events in file order, each written as sorted, compact JSON, so
    spacing and line endings do not change it."""
    canonical = "\n".join(json.dumps(event, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          for event in events)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_events(path: Path) -> list[dict]:
    """The JSON objects of a JSON-lines file, in order; blank lines are skipped."""
    events = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LabelledSetError(f"line {number} is not JSON ({exc.msg})") from None
        if not isinstance(event, dict):
            raise LabelledSetError(f"line {number} is not a JSON object")
        events.append(event)
    return events


def load_labelled_set(path: Path | None = None, *,
                      expected_hash: str | None = LABELLED_SET_HASH) -> list[dict]:
    """The labelled events in file order. Raises LabelledSetError when the file is
    malformed, breaks the size or balance rule, or is not the set `expected_hash` names
    (None skips that check, for test sets)."""
    events = read_events(config.NEWS_LABELLED_PATH if path is None else path)
    problems = validate_set(events)
    if problems:
        raise LabelledSetError("; ".join(problems))
    if expected_hash is not None and labelled_set_hash(events) != expected_hash:
        raise LabelledSetError("the labelled set is not the frozen one (LABELLED_SET_HASH); "
                               "changing it needs a decision-log row and a new hash")
    return events


# --- scoring --------------------------------------------------------------------------
def inputs(event: Mapping) -> dict:
    """What a news module may see of an event: its input fields, never its labels."""
    return {key: event[key] for key in INPUT_FIELDS}


def _answer(answers: Mapping | None, field: str) -> str:
    if answers is None:
        return ERROR
    if field not in answers:
        return MISSING
    value = answers[field]
    return value if isinstance(value, str) and value in ALLOWED[field] else INVALID


def score(events: Sequence[Mapping], predict: Predictor, *,
          fields: Sequence[str] | None = None) -> EvalResult:
    """Run `predict` on every event and compare its answers with the labels. `fields`
    defaults to the label fields the predictor answered for any event."""
    if not events:
        raise ValueError("no events to score")
    answers: list[Mapping | None] = []
    for event in events:
        try:
            got = predict(inputs(event))
        except Exception:                    # a failing module scores as wrong, not as a crash
            got = None
        answers.append(got if isinstance(got, Mapping) else None)
    if fields is None:
        given = {key for got in answers if got is not None for key in got}
        fields = [f for f in LABEL_FIELDS if f in given]
    unknown = [f for f in fields if f not in LABEL_FIELDS]
    if unknown:
        raise ValueError(f"not label fields: {', '.join(unknown)}")
    if not fields:
        raise ValueError(f"the predictor answered none of {', '.join(LABEL_FIELDS)}")
    fields = tuple(f for f in LABEL_FIELDS if f in fields)
    rows = [{"id": event["id"], "field": f, "labelled": event[f], "answered": _answer(got, f)}
            for event, got in zip(events, answers) for f in fields]
    table = pd.DataFrame(rows, columns=["id", "field", "labelled", "answered"])
    correct, accuracy, confusion = {}, {}, {}
    for f in fields:
        part = table[table["field"] == f]
        correct[f] = int((part["labelled"] == part["answered"]).sum())
        accuracy[f] = correct[f] / len(events)
        wrong = [w for w in (INVALID, MISSING, ERROR) if (part["answered"] == w).any()]
        columns = list(ALLOWED[f]) + wrong
        pairs = Counter(zip(part["labelled"], part["answered"]))
        confusion[f] = pd.DataFrame([[pairs[(row, col)] for col in columns] for row in ALLOWED[f]],
                                    index=pd.Index(ALLOWED[f], name="labelled"),
                                    columns=pd.Index(columns, name="answered"))
    misses = table[table["labelled"] != table["answered"]].reset_index(drop=True)
    return EvalResult(n=len(events), fields=fields, correct=correct, accuracy=accuracy,
                      confusion=confusion, misses=misses,
                      errors=sum(got is None for got in answers))


def majority_predictor(events: Sequence[Mapping]) -> Predictor:
    """A predictor that gives every event the most common label of each field in
    `events` (a tie goes to the value listed first in config)."""
    labels = {}
    for f in LABEL_FIELDS:
        counts = Counter(event[f] for event in events)
        labels[f] = max(ALLOWED[f], key=lambda value: counts[value])

    def predict(event: Mapping) -> dict:
        return dict(labels)
    return predict


def _pct(share: float) -> str:
    return f"{100 * share:.1f}%"


def _run_body(result: EvalResult, *, level: int = 3) -> list[str]:
    """One run's accuracy table, a confusion table per field and the misses."""
    head = "#" * level
    lines = [f"Predictor errors: {result.errors} of {result.n} events.", "",
             "| Field | Correct | Accuracy |", "| --- | ---: | ---: |"]
    lines += [f"| {f} | {result.correct[f]} of {result.n} | {_pct(result.accuracy[f])} |"
              for f in result.fields]
    for f in result.fields:
        table = result.confusion[f]
        lines += ["", f"{head} {f}", "",
                  "| Labelled \\ answered | " + " | ".join(table.columns) + " | Right |",
                  "| --- | " + " | ".join("---:" for _ in table.columns) + " | ---: |"]
        for label, row in table.iterrows():
            total = int(row.sum())
            lines.append(f"| {label} | " + " | ".join(str(int(v)) for v in row)
                         + f" | {int(row[label])} of {total} |")
    misses = result.misses
    lines += ["", f"{head} Misses", ""]
    if misses.empty:
        lines.append("None.")
    else:
        lines += ["| Event | Field | Labelled | Answered |", "| --- | --- | --- | --- |"]
        lines += [f"| {m.id} | {m.field} | {m.labelled} | {m.answered} |"
                  for m in misses.itertuples(index=False)]
    return lines + [""]


def render_eval(results: Mapping[str, EvalResult], *, set_hash: str) -> str:
    """Markdown accuracy tables, one section per named predictor run. No timestamps."""
    first = next(iter(results.values()))
    lines = ["# News evaluation", "",
             f"Labelled set: {first.n} events, hash `{set_hash}`.",
             f"Config hash: `{config.config_hash()}`.", ""]
    for name, result in results.items():
        lines += [f"## {name}", ""] + _run_body(result)
    return "\n".join(lines)


# --- The report (Task 4.9): reports/news_eval.md ------------------------------------------

VERIFIER_SPEC = "agents.source_verifier:predict"
RULES_SPEC = "agents.event_classifier:predict"
LLM_SPEC = "agents.event_classifier:predict_with_llm"
REPORT_PATH = config.REPORTS_DIR / "news_eval.md"


@dataclass(frozen=True)
class ReportRuns:
    baseline: EvalResult          # majority labels: the floor
    verifier: EvalResult          # state
    rules: EvalResult             # category and severity, keyword rules alone
    with_llm: EvalResult          # rules, with the local LLM for the stories they are unsure of


def report_runs(events: Sequence[Mapping], *, verifier: Predictor | None = None,
                rules: Predictor | None = None, with_llm: Predictor | None = None,
                reset: Callable[[], None] | None = None) -> ReportRuns:
    """The four scoring runs behind the report. The LLM run starts from a cold model (`reset`,
    by default unloading it from Ollama), so it repeats exactly (D64)."""
    if reset is None:
        from agents.event_classifier import unload_llm as reset
    baseline = score(events, majority_predictor(events))
    checked = score(events, verifier or load_predictor(VERIFIER_SPEC), fields=VERIFIER_FIELDS)
    by_rules = score(events, rules or load_predictor(RULES_SPEC), fields=CLASSIFIER_FIELDS)
    reset()
    by_llm = score(events, with_llm or load_predictor(LLM_SPEC), fields=CLASSIFIER_FIELDS)
    return ReportRuns(baseline, checked, by_rules, by_llm)


def _needed(n: int, target_pct: float) -> int:
    """The fewest right answers out of n that reach target_pct."""
    return math.ceil(round(target_pct * n / 100, 9))


def render_news_report(runs: ReportRuns, events: Sequence[Mapping]) -> str:
    """`reports/news_eval.md`: verification and classification accuracy on the labelled set,
    against the target, with the shortfall written up for the owner. No timestamps."""
    from decision.scanner import OVERLAY_NOTE
    n, target = runs.verifier.n, config.NEWS_CLASSIFICATION_TARGET_PCT
    llm_name = f"Rules + {config.NEWS_LLM_MODEL} from a cold start"
    named = [("Majority baseline", runs.baseline, LABEL_FIELDS),
             ("Verification", runs.verifier, ("state",)),
             ("Rules alone", runs.rules, CLASSIFIER_FIELDS),
             (llm_name, runs.with_llm, CLASSIFIER_FIELDS)]
    lines = ["# News evaluation", "",
             f"Labelled set: {n} real Indian market news events, frozen, hash "
             f"`{labelled_set_hash(events)}`.",
             f"Config hash: `{config.config_hash()}`. Local model: `{config.NEWS_LLM_MODEL}`, "
             "temperature 0, unloaded before its run so the run starts cold (D64).", "",
             OVERLAY_NOTE, "", "## Summary", "",
             "| Run | Field | Correct | Accuracy |", "| --- | --- | ---: | ---: |"]
    for name, result, fields in named:
        lines += [f"| {name} | {f} | {result.correct[f]} of {n} | {_pct(result.accuracy[f])} |"
                  for f in fields]
    best_name, best = max([("Rules alone", runs.rules), (llm_name, runs.with_llm)],
                          key=lambda r: r[1].correct["category"])
    need, got = _needed(n, target), best.correct["category"]
    short = need - got
    verdict = ("which meets the target." if short <= 0 else
               f"{short} {'story' if short == 1 else 'stories'} short.")
    lines += ["", f"Target: category accuracy at or above {target:.0f}% ({need} of {n}), with "
              "verification reported beside it (PRD section 4). "
              f"Best classifier: {best_name}, {got} of {n} ({_pct(best.accuracy['category'])}), "
              + verdict, ""]
    if short > 0:
        headline = {e["id"]: e["headline"] for e in events}
        missed = best.misses[best.misses["field"] == "category"]
        lines += ["## Shortfall against the target", "",
                  f"{best_name} gives {got} of {n} stories the right category; the target "
                  f"needs {need}. The stories it gets wrong:", "",
                  "| Event | Headline | Labelled | Answered |", "| --- | --- | --- | --- |"]
        lines += [f"| {m.id} | {headline[m.id]} | {m.labelled} | {m.answered} |"
                  for m in missed.itertuples(index=False)]
        lines += ["", "The set is the classifier's only test, so the rules are not tuned on these "
                  "misses (D60). The owner decides the next step: accept the figure as the floor, "
                  "label a fresh set to score on, or try another local model (D60-D62).", ""]
    lines += ["## Verification", "",
              f"`{VERIFIER_SPEC}`: the state each event's sources support.", ""]
    lines += _run_body(runs.verifier)
    lines += ["## Classification", "", "### Rules alone", "", f"`{RULES_SPEC}`.", ""]
    lines += _run_body(runs.rules, level=4)
    lines += [f"### {llm_name}", "", f"`{LLM_SPEC}`: the rules answer first; a story goes to "
              "the model only when no category rule, or two, match (D61).", ""]
    lines += _run_body(runs.with_llm, level=4)
    lines += ["## Majority baseline", "", "Every event given the most common label of each "
              "field: the floor a module must beat.", ""]
    lines += _run_body(runs.baseline)
    return "\n".join(lines)


def write_news_report(runs: ReportRuns, events: Sequence[Mapping],
                      path: Path | None = None) -> Path:
    path = Path(path or REPORT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_news_report(runs, events), encoding="utf-8", newline="\n")
    return path


def load_predictor(spec: str) -> Predictor:
    """The function `MODULE:FUNC` names."""
    module, sep, name = spec.partition(":")
    if not (sep and module and name):
        raise ValueError(f"expected MODULE:FUNC, got {spec!r}")
    predictor = getattr(importlib.import_module(module), name)
    if not callable(predictor):
        raise TypeError(f"{spec} is not callable")
    return predictor


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agents.news_eval",
                                     description="Score news modules against the labelled news set.")
    parser.add_argument("--classifier", metavar="MODULE:FUNC",
                        help="a function returning category and severity for one event")
    parser.add_argument("--verifier", metavar="MODULE:FUNC",
                        help="a function returning the state for one event")
    parser.add_argument("--report", action="store_true",
                        help="run the verifier, the rules and the rules with the LLM, and write "
                             "reports/news_eval.md (needs Ollama)")
    parser.add_argument("--out", type=Path,
                        help="where --report writes (default reports/news_eval.md)")
    args = parser.parse_args(argv)
    events = load_labelled_set()
    if args.report:
        path = write_news_report(report_runs(events), events, args.out)
        print(f"wrote {path}")
        return 0
    runs: dict[str, EvalResult] = {}
    if args.classifier:
        runs[f"Classifier {args.classifier}"] = score(events, load_predictor(args.classifier),
                                                      fields=CLASSIFIER_FIELDS)
    if args.verifier:
        runs[f"Verifier {args.verifier}"] = score(events, load_predictor(args.verifier),
                                                  fields=VERIFIER_FIELDS)
    if not runs:
        runs["Majority baseline"] = score(events, majority_predictor(events))
    print(render_eval(runs, set_hash=labelled_set_hash(events)), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
