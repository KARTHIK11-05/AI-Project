"""The phase tracker: `tracker/phase_status.json`, written only by this code.

Rules (PRD section 7):
- Status values are Not started, In progress, Complete and Reopened.
- A phase can start only when every earlier phase is Complete.
- A phase can be marked Complete only with evidence: files inside the repository that exist.
- Reopening a phase clears its evidence and also reopens every later phase that was started,
  so work on later phases stops until the earlier one is closed again.
`validate` checks the same rules on any state, so a hand-edit that breaks them is caught.
"""
from __future__ import annotations

import copy
import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import config


class TrackerError(Exception):
    """A status change or a tracker file that breaks the rules."""


NOT_STARTED, IN_PROGRESS, COMPLETE, REOPENED = "Not started", "In progress", "Complete", "Reopened"
STATUSES = (NOT_STARTED, IN_PROGRESS, COMPLETE, REOPENED)

PHASE_NAMES = [
    "Foundation",
    "Features, trade rule, funnel and harness",
    "Model bake-off (M1)",
    "Decision engine and scanner",
    "Event risk and live overlays",
    "Operations, dashboard and paper-trading gate",
]


def initial_state() -> dict[str, Any]:
    return {
        "phases": [
            {"phase": i, "name": name, "status": NOT_STARTED, "evidence": [], "verified": None}
            for i, name in enumerate(PHASE_NAMES)
        ],
        "history": [],
    }


def _label(phase: dict) -> str:
    return f"Phase {phase['phase']} ({phase['name']}) is {phase['status']}"


def _first_unfinished_before(state: dict, n: int) -> dict | None:
    return next((p for p in state["phases"][:n] if p["status"] != COMPLETE), None)


def validate(state: dict, root: Path | None = None) -> None:
    """Raises TrackerError if `state` breaks any tracker rule. With `root`, evidence must exist."""
    phases = state.get("phases")
    if not isinstance(phases, list) or len(phases) != len(PHASE_NAMES):
        raise TrackerError(f"tracker must list exactly {len(PHASE_NAMES)} phases")
    if not isinstance(state.get("history"), list):
        raise TrackerError("tracker must have a history list")
    for i, (phase, name) in enumerate(zip(phases, PHASE_NAMES)):
        if phase.get("phase") != i or phase.get("name") != name:
            raise TrackerError(f"entry {i} must be phase {i} named {name!r}")
        status = phase.get("status")
        if status not in STATUSES:
            raise TrackerError(f"phase {i} has unknown status {status!r}")
        evidence = phase.get("evidence")
        if not isinstance(evidence, list) or not all(isinstance(e, str) for e in evidence):
            raise TrackerError(f"phase {i} evidence must be a list of paths")
        if status in (IN_PROGRESS, COMPLETE):
            blocker = _first_unfinished_before(state, i)
            if blocker is not None:
                raise TrackerError(f"phase {i} is {status} but {_label(blocker)}")
        if status == COMPLETE:
            if not evidence:
                raise TrackerError(f"phase {i} is Complete with no evidence")
            if not phase.get("verified"):
                raise TrackerError(f"phase {i} is Complete with no verified date")
            if root is not None:
                for rel in evidence:
                    if not (Path(root) / rel).exists():
                        raise TrackerError(f"phase {i} evidence {rel} does not exist")


class Tracker:
    """Reads and changes the tracker file. Every change is validated, logged and saved."""

    def __init__(self, path: Path | None = None, root: Path | None = None) -> None:
        self.path = Path(path) if path is not None else config.TRACKER_PATH
        self.root = Path(root).resolve() if root is not None else config.ROOT

    # -- file -------------------------------------------------------------------------
    def load(self) -> dict:
        """Returns the tracker state, creating the file at its initial state if missing."""
        if not self.path.exists():
            self._save(initial_state())
        with open(self.path, encoding="utf-8") as fh:
            state = json.load(fh)
        validate(state)
        return state

    def _save(self, state: dict) -> None:
        validate(state, root=self.root)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def _change(self, phase: int, action: str, detail: str, today: date | None, fn) -> None:
        state = self.load()
        if not 0 <= phase < len(PHASE_NAMES):
            raise TrackerError(f"there is no phase {phase}")
        new = copy.deepcopy(state)
        fn(new, new["phases"][phase])
        new["history"].append({"date": (today or date.today()).isoformat(), "phase": phase,
                               "action": action, "detail": detail})
        self._save(new)

    def _evidence_paths(self, paths: Iterable[Path | str]) -> list[str]:
        out = []
        for p in paths:
            path = Path(p)
            path = (path if path.is_absolute() else self.root / path).resolve()
            if not path.is_relative_to(self.root):
                raise TrackerError(f"evidence {p} must be inside the repository {self.root}")
            if not path.exists():
                raise TrackerError(f"evidence {p} does not exist")
            out.append(path.relative_to(self.root).as_posix())
        return out

    # -- status changes ---------------------------------------------------------------
    def start(self, phase: int, today: date | None = None) -> None:
        def fn(state, p):
            if p["status"] not in (NOT_STARTED, REOPENED):
                raise TrackerError(f"cannot start: {_label(p)}")
            blocker = _first_unfinished_before(state, phase)
            if blocker is not None:
                raise TrackerError(f"cannot start phase {phase}: {_label(blocker)}")
            p["status"] = IN_PROGRESS
        self._change(phase, "start", "", today, fn)

    def add_evidence(self, phase: int, paths: list[Path], today: date | None = None) -> None:
        rel = self._evidence_paths(paths)

        def fn(state, p):
            if p["status"] != IN_PROGRESS:
                raise TrackerError(f"evidence can be added only while In progress: {_label(p)}")
            p["evidence"] += [r for r in rel if r not in p["evidence"]]
        self._change(phase, "evidence", ", ".join(rel), today, fn)

    def complete(self, phase: int, evidence: list[Path], today: date | None = None) -> None:
        rel = self._evidence_paths(evidence)
        day = (today or date.today()).isoformat()

        def fn(state, p):
            if p["status"] != IN_PROGRESS:
                raise TrackerError(f"cannot complete: {_label(p)}")
            p["evidence"] += [r for r in rel if r not in p["evidence"]]
            if not p["evidence"]:
                raise TrackerError(f"phase {phase} cannot be Complete without evidence")
            p["status"] = COMPLETE
            p["verified"] = day
        self._change(phase, "complete", ", ".join(rel), today, fn)

    def reopen(self, phase: int, reason: str, today: date | None = None) -> None:
        if not reason or not reason.strip():
            raise TrackerError("a reason is required to reopen a phase")

        def fn(state, p):
            if p["status"] != COMPLETE:
                raise TrackerError(f"only a Complete phase can be reopened: {_label(p)}")
            for later in [p] + state["phases"][phase + 1:]:
                if later is p or later["status"] in (IN_PROGRESS, COMPLETE):
                    later.update(status=REOPENED, evidence=[], verified=None)
        self._change(phase, "reopen", reason.strip(), today, fn)

    def summary(self) -> str:
        lines = []
        for p in self.load()["phases"]:
            ev = ", ".join(p["evidence"]) or "-"
            lines.append(f"{p['phase']}  {p['status']:<12} {p['name']}  [evidence: {ev}]"
                         + (f"  verified {p['verified']}" if p["verified"] else ""))
        return "\n".join(lines)
