"""The event classifier: category and severity by written rules (Task 4.4, TRD 11.1, D60).

The rules follow the category and severity definitions in TRD 11.1, which were written
before the labelled set was labelled. They name no company, ticker or story from that set
(a test checks this, D57).

The headline carries the main event, so it is read first; the summary is read only when
the headline names no category. Category rules are tried in a fixed order that applies
the TRD tie rules: workers killed in an accident are operational disruption, the death of
anyone else named is executive death or tragedy, a resignation or appointment is
leadership change even when a scandal caused it, and misconduct is governance or scandal
even when an authority acts. Severity is then read from the headline and summary together
with the category's own rules, most severe first, falling back to the category's default.

When the rules are unsure, meaning no category rule or rules for two different categories
match the text read, and an `llm` is given, the story goes to a local LLM (Qwen3.5 9B
through Ollama, D61, D62) with the TRD 11.1 label rules; its category and severity are used.
A failed call or an answer outside the allowed labels falls back to the rules' answer.
`predict` is the rules alone; `predict_with_llm` adds Ollama.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Mapping

import config

LEADERSHIP = "leadership change"
DEATH = "executive death or tragedy"
GOVERNANCE = "governance or scandal"
CORPORATE = "corporate action"
REGULATORY = "regulatory or legal"
MACRO = "macro shock"
OPERATIONAL = "operational disruption"
OTHER = "other"
LOW, MEDIUM, HIGH, CRITICAL = config.NEWS_SEVERITIES

# --- word lists ---------------------------------------------------------------------------
_DEATH = r"(dies|died|death|dead|passes away|passed away|demise|killed|kills|missing|untraceable|body found|hospitali[sz]ed|critically ill|suicide)"
_CASUALTIES = r"(workers?|employees|labourers|staff|people|persons|passengers|casualt)"
_ROLE = (r"(ceo|chief executive|md|managing director|cfo|chief financial officer|coo|chief operating officer"
         r"|chairman|chairperson|chairwoman|chair|director|president|founder|promoter|top boss|head)")
_LEAVE_OR_JOIN = (r"(resigns?|resigned|resignation|quits?|quitting|steps? down|stepping down|step aside|"
                  r"ousted|sacked|fired|removed|replaced|replaces|appoints?|appointed|appointment|"
                  r"names|named|elevated|elevates|reappoint\w*|successor|succeeds?|to succeed|takes? charge|"
                  r"retires?|retirement|exit|leaves|departure|joins as|new (ceo|cfo|md|chairman|chief))")
_AUDITOR_LEAVES = r"auditors? (resigns?|resigned|quits?|resignation)"
_MISCONDUCT = (r"(fraud|scam|siphon\w*|diver(sion|ted|ting) (of )?funds|fund diversion|manipulat\w*|insider trading|"
               r"short seller|whistle-?blower|forensic audit|accounting (irregularit\w*|lapses|issues|problems)|"
               r"irregularit\w*|misstat\w*|brib\w*|kickbacks?|money laundering|enforcement directorate|cbi|"
               r"tax evasion|evaded tax|raids?|search operations?|governance (lapses|concerns|issues)|"
               r"wilful defaulter|embezzl\w*|ponzi|chargesheet\w*|arrest\w*|front-?running|"
               r"misappropriat\w*|falsif\w*|cheating case|criminal case|unfair trade practices?)")
_OPERATIONAL_STRONG = (r"(fire|blaze|explosion|blast|gas leak|leak|cyber ?attack|cyber incident|ransomware|"
                       r"hack(ed|ers?)?|data breach|outage|glitch|strike|lockout|derail\w*|accident|"
                       r"flight cancellations|cancels? flights|grounded|technical (issue|snag))")
_OPERATIONAL_WEAK = (r"(shut ?down|shuts|shut|halts? production|halted|suspends? (operations|production)|"
                     r"production (cut|halt|loss)|disruption|disrupted|stoppage|closure of plant|plant closed)")
_MACRO = (r"(repo rate|policy rate|interest rates?|rate (hike|cut)|monetary policy|inflation|gdp|recession|"
          r"union budget|budget|gst (rate|council)|tariffs?|import duty|export duty|customs duty|export ban|"
          r"windfall tax|excise duty|trade war|(?<!price )war\b|invasion|pandemic|covid|lockdown|crude (oil )?prices?|"
          r"oil prices?|rupee|federal reserve|fed\b|sanctions|demoneti[sz]ation|market crash|sensex crashes|"
          r"banking crisis|financial crisis|economy|economic)")
_REGULATORY = (r"(regulator|sebi|rbi|cci|competition commission|usfda|fda|dgca|trai|irdai|pfrda|nclt|nclat|"
               r"tribunal|court|ruling|rules against|verdict|judgment|order(s|ed)? |penalt\w*|fined?\b|"
               r"show[- ]cause|notice|warning letter|import alert|observations|form 483|inspection|licen[cs]e|"
               r"bars?\b|barred|bans?\b|banned|curbs?|restrictions?|directs?|directive|dues|demand notice|"
               r"tax demand|probe|investigation|blacklist\w*|debar\w*)")
_CORPORATE = (r"(merger|merge[sd]?|amalgamat\w*|acquir\w*|acquisition|takeover|take over|open offer|"
              r"stake sale|sells? (\w+ )?stake|buys? (\w+ )?stake|stake in|demerg\w*|spin-?off|buy-?back|"
              r"bonus (issue|shares)|bonus|stock split|share split|split|dividend|rights issue|qip|"
              r"ipo|fund ?rais\w*|raises? (rs|\$|usd|inr|funds|capital)|preferential (issue|allotment)|"
              r"delist\w*|divest\w*|block deal|scheme of arrangement|deal|joint venture|calls? off|"
              r"terminat\w* (the )?(deal|agreement)|talks to (buy|sell|acquire))")
_OTHER = (r"(index|nifty|sensex|msci|ftse|rebalanc\w*|order win|wins? (an? )?order|bags? (an? )?order|contract|"
          r"target price|upgrade|downgrade|rating|brokerage|rumou?rs?|clarif\w*|denies|share price)")

# category rules, tried in order (name, category, pattern, needs, unless)
_CATEGORY_RULES: tuple[tuple[str, str, str, str | None, str | None], ...] = (
    ("casualties", OPERATIONAL, _DEATH, _CASUALTIES, None),
    ("key person death", DEATH, _DEATH, None, _CASUALTIES),
    ("auditor resignation", GOVERNANCE, _AUDITOR_LEAVES, None, None),
    ("leadership move", LEADERSHIP, _LEAVE_OR_JOIN, _ROLE, None),
    ("misconduct", GOVERNANCE, _MISCONDUCT, None, None),
    ("operations stopped", OPERATIONAL, _OPERATIONAL_STRONG, None, None),
    ("economy-wide", MACRO, _MACRO, None, None),
    ("authority acts", REGULATORY, _REGULATORY, None, None),
    ("capital or ownership", CORPORATE, _CORPORATE, None, None),
    ("operations slowed", OPERATIONAL, _OPERATIONAL_WEAK, None, None),
    ("routine", OTHER, _OTHER, None, None),
)

# severity rules per category, most severe first: (severity, pattern); then the default
_AUTHORITY = r"(sebi|rbi|regulator|enforcement directorate|cbi|police|court|tax (department|authorit\w*)|income tax)"
_SEVERITY_RULES: dict[str, tuple[tuple[tuple[str, str], ...], str]] = {
    LEADERSHIP: ((
        (HIGH, r"(abrupt\w*|sudden\w*|unexpected\w*|with immediate effect|ousted|sacked|fired|removed|"
               r"amid (probe|allegations|fraud|scandal|investigation)|no successor)"),
        (MEDIUM, r"(appoints?|appointed|appointment|names|named|interim|successor|to succeed|succeeds?|"
                 r"reappoint\w*|retires?|retirement|takes? charge|elevat\w*|joins)"),
    ), HIGH),
    DEATH: ((
        (CRITICAL, r"(debt|lenders|default|crisis|liquidity|pledged?)"),
        (MEDIUM, r"(investor|shareholder|stakeholder)"),
    ), HIGH),
    GOVERNANCE: ((
        (CRITICAL, rf"(arrest\w*|chargesheet\w*|charged|found guilty|convicted|declares? .*fraud|"
                   rf"money laundering case|{_AUTHORITY}.*\b(orders?|ordered|bars?|barred|bans?|banned|finds|found|"
                   rf"penalt\w*|impounds?|attach\w*|freez\w*)\b)"),
    ), HIGH),
    CORPORATE: ((
        (HIGH, r"(takeover|take over|open offer|merger|merge[sd]?|amalgamat\w*|calls? off|scrap\w*|"
               r"terminat\w*|collapse\w*|hostile|talks to (buy|acquire)|to acquire|acquisition of|acquires? )"),
        (LOW, r"(dividend|bonus|stock split|share split|split|buy-?back|record date)"),
        (MEDIUM, r"(demerg\w*|spin-?off|stake|fund ?rais\w*|raises?|qip|rights issue|preferential|ipo|divest\w*|"
                 r"block deal|joint venture)"),
    ), MEDIUM),
    REGULATORY: ((
        (CRITICAL, r"(cancel\w* (the |its )?licen[cs]e|licen[cs]e (cancel\w*|revoked)|revok\w* .*licen[cs]e|"
                   r"insolvency|solvency|bankrupt\w*|stops? (all )?(business|operations)|wind(ing)? up)"),
        (HIGH, r"(bars?\b|barred|bans?\b|banned|curbs?|halt\w*|suspend\w*|warning letter|import alert|"
               r"official action indicated|restrict\w*|stop\w*|blacklist\w*|debar\w*|onboarding)"),
        (LOW, r"(approval|approves|approved|nod|clearance|clears)"),
    ), MEDIUM),
    OPERATIONAL: ((
        (MEDIUM, r"(outage|glitch|restored|resumed|resumes|partial\w*|minor|technical (issue|snag)|"
                 r"no (injuries|casualties)|temporar\w*)"),
    ), HIGH),
    MACRO: ((
        (CRITICAL, r"(market crash|crash\w*|banking crisis|financial crisis|pandemic|lockdown|meltdown|"
                   r"circuit breaker|collapse\w*)"),
        (HIGH, r"(surpris\w*|unexpected\w*|war\b|invasion|tariffs?|sanctions|demoneti[sz]ation|emergency|"
               r"windfall|export ban|sharp\w*|steep\w*)"),
    ), MEDIUM),
    OTHER: ((), LOW),
}


# The TRD 11.1 label rules (D57), given to the LLM word for word
_LABEL_RULES = """\
Category is the main event, meaning what happened on the story's date; earlier events mentioned as background do not count.
- "leadership change": someone joins, leaves or is removed from a top post (CEO, MD, CFO, chair, director).
- "executive death or tragedy": death, disappearance, serious illness or accident of a key person (promoter, chair, director, senior executive or large individual shareholder).
- "governance or scandal": alleged or found misconduct by the company or its insiders (fraud, fund diversion, accounting problems, manipulation, bribery, tax evasion).
- "corporate action": a change to ownership or capital (mergers, takeovers including talks, demergers, buybacks, bonus issues, splits, dividends, fund raising, stake sales, or a deal ending).
- "regulatory or legal": a regulator, court or government acting on named companies over something other than misconduct (business curbs, compliance findings, plant inspections, rulings in disputes, decisions on a company's dues).
- "macro shock": an economy-wide or sector-wide change from outside any one company (rates, taxes, duties, tariffs, budgets, wars, pandemics, commodity shocks).
- "operational disruption": something that stops or slows operations (fires, explosions, accidents, cyber attacks, outages, strikes, mass cancellations).
- "other": anything else (index changes, order wins, broker ratings, denials of rumours with no event behind them).
Ties: misconduct is governance or scandal even when a regulator, court or tax authority acts; the death of a key person is executive death or tragedy, while workers killed in an accident are operational disruption; a resignation or appointment is leadership change even when a scandal caused it.

Severity is the size of the likely effect on the stock, good or bad, judged from what was known on the story's date.
- "low": routine, no reason to change a trading decision (index changes, orders small for the company, broker ratings, regular buybacks and dividends, bonus issues and splits, denials of rumours).
- "medium": material, but the business and its outlook stay broadly intact (a leadership change with a named or interim successor; a curb on a small product line; a demerger; the death of a large shareholder with no management role; an outage the company expects to fix quickly; a moderate economy-wide policy change).
- "high": could change the outlook or move the stock sharply (a sudden departure with no successor or tied to wrongdoing; the death or disappearance of a chair, MD or controlling promoter; a regulator stopping a major activity or warning a main plant; a takeover of the company, talks included, or the collapse of a major deal; a very large merger; misconduct allegations from short sellers, whistle-blowers or social media; accounting problems the company discloses; a fatal accident or long shutdown at a main plant; a cyber attack that halts production; mass disruption of core operations; a large surprise in rates, taxes, tariffs or war).
- "critical": threatens survival, the licence for the main business, or trust in the controlling shareholders or management (a regulator stopping the main business; a regulator's order, tax finding or criminal charge about misconduct by the company, its promoters or management; the death or disappearance of the controlling promoter of a company in a debt crisis; a court ruling or new demand that threatens solvency; a systemic crisis such as a market crash, banking crisis or pandemic lockdown).
"""

LLM = Callable[[str], str]           # prompt -> raw answer text


@dataclass(frozen=True)
class Classification:
    category: str
    severity: str
    rule: str                         # the category rule that decided, "none", "llm", or "rules (llm ...)"


def _find(pattern: str, text: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){pattern}", text) is not None


def _matches(text: str) -> list[tuple[str, str]]:
    """Every (category, rule name) whose rule matches, in rule order."""
    return [(category, name) for name, category, pattern, needs, unless in _CATEGORY_RULES
            if _find(pattern, text) and (needs is None or _find(needs, text))
            and (unless is None or not _find(unless, text))]


def _texts(headline: str, summary: str) -> tuple[str, str]:
    head = (headline or "").lower()
    return head, f"{head} {(summary or '').lower()}".strip()


def _read(headline: str, summary: str) -> list[tuple[str, str]]:
    """The matches in the headline, or in headline and summary when the headline has none."""
    head, body = _texts(headline, summary)
    return _matches(head) or _matches(body)


def unsure(headline: str, summary: str = "") -> bool:
    """True when no category rule, or rules for two different categories, match."""
    return len({c for c, _ in _read(headline, summary)}) != 1


def classify(headline: str, summary: str = "", *, llm: LLM | None = None) -> Classification:
    found = _read(headline, summary)
    category, rule = found[0] if found else (OTHER, "none")
    rules, default = _SEVERITY_RULES[category]
    severity = next((s for s, p in rules if _find(p, _texts(headline, summary)[1])), default)
    by_rules = Classification(category, severity, rule)
    if llm is None or not unsure(headline, summary):
        return by_rules
    try:
        answer = json.loads(llm(build_prompt(headline, summary)))
        category, severity = answer["category"], answer["severity"]
    except Exception as exc:          # noqa: BLE001 - the LLM is optional; the rules stand in
        return Classification(by_rules.category, by_rules.severity, f"rules (llm {type(exc).__name__})")
    if category not in config.NEWS_CATEGORIES or severity not in config.NEWS_SEVERITIES:
        return Classification(by_rules.category, by_rules.severity, "rules (llm label not allowed)")
    return Classification(category, severity, "llm")


def build_prompt(headline: str, summary: str) -> str:
    return ("You label Indian stock market news. Apply these rules exactly.\n\n" + _LABEL_RULES
            + "\nStory\nHeadline: " + (headline or "").strip()
            + "\nSummary: " + (summary or "").strip()
            + '\n\nAnswer with JSON only: {"category": "<one category above>", '
              '"severity": "<one severity above>"}')


def ollama_llm(prompt: str, *, post=None) -> str:
    """One deterministic Ollama call (temperature 0, config.SEED) asking for JSON, with the
    model's thinking step off so it answers directly (D62)."""
    if post is None:
        import requests
        post = requests.post
    resp = post(config.NEWS_LLM_URL,
                json={"model": config.NEWS_LLM_MODEL, "prompt": prompt, "format": "json",
                      "stream": False, "think": False,
                      "options": {"temperature": 0, "seed": config.SEED}},
                timeout=config.NEWS_LLM_TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.json()["response"]


def unload_llm(*, post=None) -> None:
    """Unloads the model, so the next call starts cold. Ollama reuses the shared start of
    the prompt from earlier calls, and a borderline answer can depend on it; scoring runs
    start from a cold model so they repeat exactly (D64)."""
    if post is None:
        import requests
        post = requests.post
    post(config.NEWS_LLM_URL, json={"model": config.NEWS_LLM_MODEL, "keep_alive": 0},
         timeout=config.NEWS_LLM_TIMEOUT_SECONDS).raise_for_status()


def category_rules() -> tuple[str, ...]:
    """Categories that have a rule, in the order they are tried."""
    return tuple(dict.fromkeys(c for _, c, _, _, _ in _CATEGORY_RULES))


def predict(event: Mapping) -> dict:
    """The rules alone as a news_eval predictor; reads the headline and summary only.
    python -m agents.news_eval --classifier agents.event_classifier:predict"""
    c = classify(event.get("headline", ""), event.get("summary", ""))
    return {"category": c.category, "severity": c.severity}


def predict_with_llm(event: Mapping) -> dict:
    """Rules, with Ollama for the stories they are unsure of (D61).
    python -m agents.news_eval --classifier agents.event_classifier:predict_with_llm"""
    c = classify(event.get("headline", ""), event.get("summary", ""), llm=ollama_llm)
    return {"category": c.category, "severity": c.severity}
