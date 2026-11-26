"""The holdout, scored once (PRD section 4 rule 4, D43; Task 2.13): `python -m research.holdout`.

`run_holdout` refuses to start until tuning is frozen (`models/registry/frozen_params.json`,
Task 2.12), and refuses when the event table or the harness has changed since it was
frozen. It builds every contender with its frozen holdout-fold parameters, runs them
through `run_bakeoff` on the holdout fold (trained as of the day before HOLDOUT_START,
scored from its scoring start to its end) and writes `reports/holdout_results.parquet`.

Every run is logged in `reports/holdout_runs.json` and `reports/holdout_run_log.md`: run
number, UTC timestamp, the event-table, config, harness and frozen-parameter hashes, the
frozen parameter set, the number of events scored and the decision id. The first run needs
no decision id; any later run is refused unless it names the decision-log row (`D<number>`)
that allowed it, so the holdout cannot be quietly re-scored.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import config
from features.events import event_table_hash, load_event_table
from models import registry
from research.bakeoff import BakeoffResult, PerFold, harness_hash, run_bakeoff, write_results
from research.harness import Fold, make_folds

_DECISION = re.compile(r"D[1-9][0-9]*")


class HoldoutError(Exception):
    """The holdout may not be run now; the message says why."""


def _paths() -> tuple[Path, Path, Path]:
    reports = Path(config.REPORTS_DIR)
    return (reports / "holdout_runs.json", reports / "holdout_run_log.md",
            reports / "holdout_results.parquet")


def _params_hash(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()


def render_run_log(runs: list[dict]) -> str:
    lines = [
        "# Holdout run log",
        "",
        "The holdout is scored once, after all tuning is frozen in "
        "`models/registry/frozen_params.json` (PRD section 4). A later run needs a "
        "decision-log row. Hashes are shown to 16 characters; `reports/holdout_runs.json` "
        "holds them in full.",
        "",
        "| Run | Timestamp (UTC) | Event table | Config | Harness | Frozen parameters | "
        "Events scored | Decision |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in runs:
        lines.append(f"| {r['run']} | {r['timestamp']} | {r['event_table_hash'][:16]} | "
                     f"{r['config_hash'][:16]} | {r['harness_hash'][:16]} | "
                     f"{r['frozen_params_hash'][:16]} | {r['scored_events']} | "
                     f"{r['decision_id'] or 'first run'} |")
    for r in runs:
        lines += ["", f"## Run {r['run']}: frozen holdout parameters", ""]
        for model, folds in sorted(r["frozen_params"].items()):
            p = folds.get("holdout", {})
            shown = ", ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}"
                              for k, v in sorted(p.items())) or "none"
            lines.append(f"- {model}: {shown}")
    return "\n".join(lines) + "\n"


def run_holdout(events: pd.DataFrame, *, reader=None, fold: Fold | None = None,
                registry_root: Path | None = None, decision_id: str | None = None,
                names: list[str] | None = None, now: datetime | None = None) -> BakeoffResult:
    """Scores the holdout with the frozen parameters and logs the run."""
    runs_path, log_path, results_path = _paths()
    try:
        frozen = registry.read_frozen_params(root=registry_root)
    except registry.RegistryError as exc:
        raise HoldoutError(f"tuning is not frozen yet, so the holdout may not run: {exc}") from None
    if frozen["event_table_hash"] != event_table_hash(events):
        raise HoldoutError("the event table differs from the one tuning was frozen on")
    if frozen["harness_hash"] != harness_hash():
        raise HoldoutError("the harness or trade rule changed after tuning was frozen")
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else []
    if runs and not (isinstance(decision_id, str) and _DECISION.fullmatch(decision_id)):
        raise HoldoutError(f"the holdout was already scored {len(runs)} time(s); a new run "
                           f"needs a decision-log id such as D44, got {decision_id!r}")
    fold = fold if fold is not None else make_folds(include_holdout=True, reader=reader)[-1]
    if fold.name != "holdout":
        raise HoldoutError(f"{fold.name} is not the holdout fold")
    names = sorted(frozen["params"]) if names is None else names
    params = frozen["params"]

    def entry(name):
        cls = registry.contender_class(name)
        chosen = params[name]["holdout"]

        def build(f):
            return cls(reader=reader, **chosen)
        return PerFold(name, build, {"holdout": chosen})

    result = run_bakeoff([entry(n) for n in names], events, [fold], reader=reader)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    write_results(result, results_path)
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds")
    runs.append({"run": len(runs) + 1, "timestamp": stamp, "decision_id": decision_id,
                 "event_table_hash": event_table_hash(events), "config_hash": config.config_hash(),
                 "harness_hash": harness_hash(), "frozen_params_hash": _params_hash(params),
                 "frozen_params": params,
                 "scored_events": int(result.results["event_id"].nunique())})
    runs_path.write_text(json.dumps(runs, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                         newline="\n")
    log_path.write_text(render_run_log(runs), encoding="utf-8", newline="\n")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="python -m research.holdout")
    parser.add_argument("--decision", default=None, help="decision-log id for a repeat run")
    args = parser.parse_args(argv)
    from data.db import use_research_lake
    use_research_lake()                 # research reads the frozen price snapshot (D81)
    events, _ = load_event_table()
    run_holdout(events, decision_id=args.decision)
    print("holdout scored: reports/holdout_results.parquet, reports/holdout_run_log.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
