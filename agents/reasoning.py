"""Explanations for a candidate or an alert, with the number check (Task 5.6, TRD 13, rule 10, D78).

`explain(record, *, llm=...)` sends the record's display JSON (`explain_input`) to the local
model (`NEWS_LLM_MODEL` through Ollama, temperature 0) with an instruction to explain it in
plain words and add no figure. `number_check` then pulls every number out of the answer
and looks for it in the input JSON, numbers inside its text values (dates, tickers)
included. A number matches when an input value rounded to the decimals the text shows
equals it, so "0.43" matches 0.4321 and "1,250" matches 1250; percent signs and thousands
separators are ignored and signs are compared as magnitudes. If any number is missing,
or the model fails or is down, the text is discarded and `template(record)` is shown
instead: fixed words around the record's own fields, which passes the same check.

The display JSON adds the probabilities in percent (`p_cal_pct`, `p_adj_pct`), rounded to
one decimal, because a reader expects "43%" rather than 0.43; those figures are in the
input the model sees and the check uses, so they are not new numbers.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Callable, Iterable, Mapping

import config

log = logging.getLogger(__name__)

LLM = Callable[[str], str]
# a number not glued to a word before it ("Q2", "v1" and "TCS.NS" are not figures)
_NUMBER = re.compile(r"(?<![A-Za-z_\d.])\d(?:[\d,]*\d)?(?:\.\d+)?")
PROMPT = ("Explain this {kind} to a retail trader in three or four short sentences of plain "
          "English. Use only numbers that appear in the JSON, written as they appear there or "
          "rounded. Do not add any other number, date, count or price. Do not give advice to buy "
          "or sell.\n\nJSON:\n{payload}\n")


@dataclass(frozen=True)
class Explanation:
    text: str
    source: str                      # "llm" or "template"
    rejected: tuple[str, ...] = ()   # the numbers that failed the check, when the LLM text was discarded
    error: str | None = None


def ollama_text(prompt: str, *, post=None) -> str:
    """One deterministic Ollama call for plain text (temperature 0, SEED, thinking off)."""
    if post is None:
        import requests
        post = requests.post
    resp = post(config.NEWS_LLM_URL,
                json={"model": config.NEWS_LLM_MODEL, "prompt": prompt, "stream": False,
                      "think": False, "options": {"temperature": 0, "seed": config.SEED}},
                timeout=config.NEWS_LLM_TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.json()["response"]


def _round1(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x) * 100, 1)


def explain_input(record: Mapping) -> dict:
    """The record as the model and the check see it: probabilities also in percent."""
    out = dict(record)
    for key in ("p_cal", "p_adj"):
        if isinstance(record.get(key), (int, float)):
            out[f"{key}_pct"] = _round1(record[key])
    return out


def _walk(value) -> Iterable[Decimal]:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return
        yield abs(Decimal(repr(value)) if isinstance(value, float) else Decimal(value))
    elif isinstance(value, str):
        yield from (abs(n) for n in _numbers(value))
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _walk(v)


def _numbers(text: str) -> list[Decimal]:
    out = []
    for token in _NUMBER.findall(text):
        try:
            out.append(Decimal(token.replace(",", "")))
        except InvalidOperation:
            continue
    return out


def numbers_in(text: str) -> list[str]:
    """Every figure in `text`, as written (separators kept)."""
    return _NUMBER.findall(text)


def _matches(token: str, allowed: list[Decimal]) -> bool:
    shown = Decimal(token.replace(",", ""))
    places = -shown.as_tuple().exponent if shown.as_tuple().exponent < 0 else 0
    quantum = Decimal(1).scaleb(-places)
    return any(x == shown or x.quantize(quantum, rounding="ROUND_HALF_UP") == shown for x in allowed)


def number_check(text: str, record: Mapping) -> tuple[str, ...]:
    """The numbers in `text` that the input JSON does not hold; empty means it passes."""
    allowed = list(_walk(dict(record)))
    return tuple(t for t in numbers_in(text) if not _matches(t, allowed))


def _fmt(x, places: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{float(x):,.{places}f}"


def template(record: Mapping) -> str:
    """The fixed explanation, every figure taken from the record."""
    r = explain_input(record)
    if "category" in r and "state" in r and "entry" not in r:        # an alert
        impact = r.get("impact") or {}
        band = impact.get("band", "unknown")
        return (f"{r.get('ticker')}: a {r['state']} {r['category']} story. "
                f"Expected effect: {impact.get('direction', 'unknown')}, size band {band}, "
                f"{r.get('confidence') or 'no'} confidence. Review it before acting.")
    parts = [f"{r.get('ticker')}: a support bounce signalled on {r.get('signal_date')}.",
             f"Entry {_fmt(r.get('entry'))}, stop {_fmt(r.get('stop'))}, target {_fmt(r.get('target'))}: "
             f"risk {_fmt(r.get('risk_pct'))}% for a reward of {_fmt(r.get('rr'))} times that risk.",
             f"Calibrated chance of reaching the target: {_fmt(r.get('p_cal_pct'), 1)}%, "
             f"{_fmt(r.get('p_adj_pct'), 1)}% after the SMC check ({r.get('smc_status', 'n/a')})."]
    if r.get("predicted_roi_pct") is not None:
        parts.append(f"Similar past setups returned {_fmt(r.get('predicted_roi_pct'))}% on average, "
                     f"winners in about {_fmt(r.get('expected_days'), 0)} days ({r.get('quadrant', 'n/a')}).")
    return " ".join(parts)


def explain(record: Mapping, *, llm: LLM | None = ollama_text, kind: str = "trade candidate"
            ) -> Explanation:
    """The model's explanation if every number in it is in the input, else the template."""
    payload = explain_input(record)
    if llm is None:
        return Explanation(template(record), "template")
    try:
        text = llm(PROMPT.format(kind=kind, payload=json.dumps(payload, sort_keys=True, default=str))).strip()
    except Exception as exc:
        log.warning("explanation model unavailable: %s", exc)
        return Explanation(template(record), "template", error=f"{type(exc).__name__}: {exc}")
    bad = number_check(text, payload)
    if bad or not text:
        return Explanation(template(record), "template", rejected=bad)
    return Explanation(text, "llm")
