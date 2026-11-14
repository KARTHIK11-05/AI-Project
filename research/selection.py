"""The selection rule of PRD section 4, as a pure function (D41; Task 2.11).

Written and committed before any bake-off result exists. It reads only the results it is
given (one row per model and scored event, `research.bakeoff.RESULT_COLUMNS`; a trade is a
row with `taken`), never files, and gives the same answer for the same rows in any order.

A challenger (any model other than the incumbent, SELECTION_INCUMBENT, the rule baseline
included) replaces the incumbent only if all three hold:
1. the BOOTSTRAP_LEVEL interval of its expectancy advantage over the incumbent excludes zero
   (a paired month-block bootstrap: the same calendar months, drawn with SEED, are used for
   both models' trades in each of BOOTSTRAP_DRAWS draws);
2. its expectancy is below the incumbent's in at most SELECTION_MAX_WORSE_REGIMES of the
   tested regimes (a regime where it took no trade counts as worse);
3. its mean R on the holdout is above the incumbent's (not scored yet: the condition fails).

Challengers that pass are tied unless one is clearly better than another (the interval of
their own paired advantage excludes zero). Among the tied, the simplest wins
(SELECTION_COMPLEXITY order), then the fastest (lowest total runtime), then by name.

Two findings are reported when they hold: "No model beats <incumbent>." when no challenger
other than the rule baseline passes, and "Nothing beats the rule baseline." when no other
model's advantage over the baseline has an interval above zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config


@dataclass(frozen=True)
class Verdict:
    model: str
    against: str
    advantage: float                     # mean R difference, model minus `against`
    ci_low: float
    ci_high: float
    worse_regimes: list = field(default_factory=list)
    holdout_advantage: float | None = None
    passes: bool = False
    reasons: list = field(default_factory=list)


@dataclass(frozen=True)
class Selection:
    champion: str
    incumbent: str
    verdicts: dict                       # challenger -> Verdict against the incumbent
    tied: list                           # passing challengers not clearly beaten, by name
    beats_baseline: bool                 # the champion's advantage over the baseline is clear
    baseline_verdict: Verdict | None     # champion against the baseline (None if it is it)
    findings: list


def _trades(rows: pd.DataFrame) -> pd.DataFrame:
    t = rows[rows["taken"].astype(bool)]
    return t.sort_values(["signal_date", "event_id"], kind="stable")


def paired_advantage(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, np.ndarray]:
    """Mean R of `a`'s trades minus `b`'s, and BOOTSTRAP_DRAWS paired month-block draws of
    that difference (NaN where a draw picks no trade of one model)."""
    a, b = a.sort_values(["signal_date", "event_id"]), b.sort_values(["signal_date", "event_id"])
    point = float(a["r_multiple"].mean() - b["r_multiple"].mean())
    months = pd.DatetimeIndex(pd.to_datetime(pd.concat([a["signal_date"], b["signal_date"]])))
    uniques = np.unique(months.to_period("M").astype(str))

    def per_month(t):
        codes = np.searchsorted(uniques, pd.DatetimeIndex(t["signal_date"]).to_period("M").astype(str))
        r = t["r_multiple"].to_numpy(dtype=float)
        return (np.bincount(codes, weights=r, minlength=len(uniques)),
                np.bincount(codes, minlength=len(uniques)))

    (sa, ca), (sb, cb) = per_month(a), per_month(b)
    rng = np.random.default_rng(config.SEED)
    picks = rng.integers(0, len(uniques), size=(config.BOOTSTRAP_DRAWS, len(uniques)))
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = sa[picks].sum(1) / ca[picks].sum(1) - sb[picks].sum(1) / cb[picks].sum(1)
    return point, draws


def _interval(draws: np.ndarray) -> tuple[float, float]:
    tail = (1 - config.BOOTSTRAP_LEVEL) / 2 * 100
    return float(np.nanpercentile(draws, tail)), float(np.nanpercentile(draws, 100 - tail))


def _regime_means(trades: pd.DataFrame) -> dict:
    return trades.groupby("regime")["r_multiple"].mean().to_dict()


def _verdict(model: str, against: str, trades: dict, holdout: dict | None) -> Verdict:
    adv, draws = paired_advantage(trades[model], trades[against])
    low, high = _interval(draws)
    mine, theirs = _regime_means(trades[model]), _regime_means(trades[against])
    order = [r for r, _ in config.REGIMES]
    regimes = sorted(set(theirs) | set(mine), key=lambda r: order.index(r) if r in order else len(order))
    worse = [r for r in regimes if r not in mine or (r in theirs and mine[r] < theirs[r])]
    hold = None
    if holdout is not None and len(holdout.get(model, ())) and len(holdout.get(against, ())):
        hold = float(holdout[model]["r_multiple"].mean() - holdout[against]["r_multiple"].mean())
    reasons = []
    if not low > 0:
        reasons.append(f"the {config.BOOTSTRAP_LEVEL * 100:.0f}% interval of the advantage "
                       f"({low:+.3f} to {high:+.3f}) does not exclude zero")
    if len(worse) > config.SELECTION_MAX_WORSE_REGIMES:
        reasons.append(f"worse than {against} in {len(worse)} regimes ({', '.join(worse)})")
    if hold is None:
        reasons.append("the holdout has not been scored")
    elif not hold > 0:
        reasons.append(f"no advantage on the holdout ({hold:+.3f} R)")
    return Verdict(model, against, adv, low, high, worse, hold, not reasons, reasons)


def select_champion(results: pd.DataFrame, holdout: pd.DataFrame | None = None, *,
                    runtimes: dict | None = None, incumbent: str | None = None,
                    baseline: str | None = None, complexity: dict | None = None) -> Selection:
    """Applies the PRD section 4 rule to fold results and (optionally) holdout results."""
    incumbent = config.SELECTION_INCUMBENT if incumbent is None else incumbent
    baseline = config.SELECTION_BASELINE if baseline is None else baseline
    trades = {m: _trades(g) for m, g in results.groupby("model", sort=True)}
    if incumbent not in trades:
        raise ValueError(f"the results hold no rows for the incumbent {incumbent!r}")
    held = None if holdout is None else {m: _trades(g) for m, g in holdout.groupby("model", sort=True)}
    rank = complexity or {m: i for i, m in enumerate(config.SELECTION_COMPLEXITY)}
    runtimes = runtimes or {}

    verdicts = {m: _verdict(m, incumbent, trades, held) for m in trades if m != incumbent}
    passing = sorted(m for m, v in verdicts.items() if v.passes)
    tied = sorted(m for m in passing
                  if not any(o != m and _interval(paired_advantage(trades[o], trades[m])[1])[0] > 0
                             for o in passing))
    order = sorted(tied, key=lambda m: (rank.get(m, len(rank)), runtimes.get(m, float("inf")), m))
    champion = order[0] if order else incumbent

    findings = []
    if not [m for m in passing if m != baseline]:
        findings.append(f"No model beats {incumbent}.")
    baseline_verdict, beats = None, False
    if baseline in trades:
        others = [m for m in trades if m != baseline]
        if not any(_interval(paired_advantage(trades[m], trades[baseline])[1])[0] > 0 for m in others):
            findings.append("Nothing beats the rule baseline.")
        if champion != baseline:
            baseline_verdict = _verdict(champion, baseline, trades, held)
            beats = baseline_verdict.ci_low > 0
    return Selection(champion, incumbent, verdicts, tied, beats, baseline_verdict, findings)
