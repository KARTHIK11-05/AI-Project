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

A local LLM fallback (Qwen2.5 zero-shot) is added only if these rules miss the target on
the labelled set and the owner agrees (Open question 6).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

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

# category rules, tried in order (name, category, pattern, needs)
_CATEGORY_RULES: tuple[tuple[str, str, str, str | None], ...] = (
    ("casualties", OPERATIONAL, _DEATH, _CASUALTIES),
    ("key person death", DEATH, _DEATH, None),
    ("auditor resignation", GOVERNANCE, _AUDITOR_LEAVES, None),
    ("leadership move", LEADERSHIP, _LEAVE_OR_JOIN, _ROLE),
    ("misconduct", GOVERNANCE, _MISCONDUCT, None),
    ("operations stopped", OPERATIONAL, _OPERATIONAL_STRONG, None),
    ("economy-wide", MACRO, _MACRO, None),
    ("authority acts", REGULATORY, _REGULATORY, None),
    ("capital or ownership", CORPORATE, _CORPORATE, None),
    ("operations slowed", OPERATIONAL, _OPERATIONAL_WEAK, None),
    ("routine", OTHER, _OTHER, None),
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


@dataclass(frozen=True)
class Classification:
    category: str
    severity: str
    rule: str                         # the category rule that decided, or "none"


def _find(pattern: str, text: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){pattern}", text) is not None


def _category(text: str) -> tuple[str, str] | None:
    for name, category, pattern, needs in _CATEGORY_RULES:
        if _find(pattern, text) and (needs is None or _find(needs, text)):
            return category, name
    return None


def classify(headline: str, summary: str = "") -> Classification:
    head = (headline or "").lower()
    body = f"{head} {(summary or '').lower()}".strip()
    found = _category(head) or _category(body) or (OTHER, "none")
    category, rule = found
    rules, default = _SEVERITY_RULES[category]
    severity = next((s for s, p in rules if _find(p, body)), default)
    return Classification(category, severity, rule)


def category_rules() -> tuple[str, ...]:
    """Categories that have a rule, in the order they are tried."""
    return tuple(dict.fromkeys(c for _, c, _, _ in _CATEGORY_RULES))


def predict(event: Mapping) -> dict:
    """The classifier as a news_eval predictor: it reads the headline and summary only.
    python -m agents.news_eval --classifier agents.event_classifier:predict"""
    c = classify(event.get("headline", ""), event.get("summary", ""))
    return {"category": c.category, "severity": c.severity}
