"""Task 0.6: the phase tracker and the status rules from PRD section 7."""
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

import config
from tracker import (PHASE_NAMES, Tracker, TrackerError, initial_state, validate)

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 11, 13)


@pytest.fixture
def evidence(tmp_path):
    path = tmp_path / "reports" / "data_quality.txt"
    path.parent.mkdir()
    path.write_text("ok")
    return path


@pytest.fixture
def tracker(tmp_path):
    return Tracker(tmp_path / "phase_status.json", root=tmp_path)


def _status(tracker, phase):
    return tracker.load()["phases"][phase]["status"]


def test_tracker_initial_state(tracker):
    state = tracker.load()
    assert [p["phase"] for p in state["phases"]] == [0, 1, 2, 3, 4, 5]
    assert [p["name"] for p in state["phases"]] == PHASE_NAMES
    assert all(p["status"] == "Not started" for p in state["phases"])
    assert all(p["evidence"] == [] and p["verified"] is None for p in state["phases"])
    assert tracker.path.exists()


def test_start_then_complete_with_evidence(tracker, evidence):
    tracker.start(0, today=TODAY)
    tracker.complete(0, [evidence], today=TODAY)
    phase0 = tracker.load()["phases"][0]
    assert phase0["status"] == "Complete"
    assert phase0["evidence"] == ["reports/data_quality.txt"]
    assert phase0["verified"] == "2026-11-13"


def test_cannot_complete_without_evidence(tracker, tmp_path):
    tracker.start(0, today=TODAY)
    with pytest.raises(TrackerError, match="evidence"):
        tracker.complete(0, [], today=TODAY)
    with pytest.raises(TrackerError, match="does not exist"):
        tracker.complete(0, [tmp_path / "reports" / "missing.txt"], today=TODAY)
    assert _status(tracker, 0) == "In progress"


def test_evidence_must_sit_inside_repo(tracker, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere") / "x.txt"
    outside.write_text("x")
    tracker.start(0, today=TODAY)
    with pytest.raises(TrackerError, match="inside"):
        tracker.complete(0, [outside], today=TODAY)


def test_cannot_complete_a_phase_not_in_progress(tracker, evidence):
    with pytest.raises(TrackerError):
        tracker.complete(0, [evidence], today=TODAY)


def test_cannot_start_phase_before_previous_complete(tracker, evidence):
    with pytest.raises(TrackerError, match="Phase 0"):
        tracker.start(1, today=TODAY)
    tracker.start(0, today=TODAY)
    with pytest.raises(TrackerError, match="Phase 0"):
        tracker.start(1, today=TODAY)
    tracker.complete(0, [evidence], today=TODAY)
    tracker.start(1, today=TODAY)
    assert _status(tracker, 1) == "In progress"


def test_reopen_blocks_later_phases(tracker, evidence):
    tracker.start(0, today=TODAY)
    tracker.complete(0, [evidence], today=TODAY)
    tracker.start(1, today=TODAY)
    tracker.complete(1, [evidence], today=TODAY)
    tracker.start(2, today=TODAY)

    tracker.reopen(1, reason="harness flaw found in Phase 2", today=TODAY)
    phases = tracker.load()["phases"]
    assert phases[1]["status"] == "Reopened"
    assert phases[2]["status"] == "Reopened"   # work on later phases stops
    assert phases[0]["status"] == "Complete"
    with pytest.raises(TrackerError, match="Phase 1"):
        tracker.start(2, today=TODAY)

    tracker.start(1, today=TODAY)
    tracker.complete(1, [evidence], today=TODAY)
    tracker.start(2, today=TODAY)
    assert _status(tracker, 2) == "In progress"


def test_reopen_needs_reason_and_a_started_phase(tracker):
    with pytest.raises(TrackerError):
        tracker.reopen(0, reason="x", today=TODAY)       # not started
    tracker.start(0, today=TODAY)
    with pytest.raises(TrackerError, match="reason"):
        tracker.reopen(0, reason="  ", today=TODAY)


def test_history_records_every_change(tracker, evidence):
    tracker.start(0, today=TODAY)
    tracker.complete(0, [evidence], today=TODAY)
    actions = [h["action"] for h in tracker.load()["history"]]
    assert actions == ["start", "complete"]


@pytest.mark.parametrize(
    "edit",
    [
        lambda s: s["phases"][1].update(status="Complete", evidence=["x"], verified="2026-01-01"),
        lambda s: s["phases"][0].update(status="Complete"),             # no evidence
        lambda s: s["phases"][0].update(status="Done"),                 # unknown status
        lambda s: s["phases"].pop(),                                    # phase missing
        lambda s: s["phases"][2].update(name="Something else"),
    ],
)
def test_hand_edits_that_break_rules_are_detected(edit):
    state = initial_state()
    edit(state)
    with pytest.raises(TrackerError):
        validate(state)


def test_validate_with_root_detects_missing_evidence(tmp_path):
    state = initial_state()
    state["phases"][0].update(status="Complete", evidence=["reports/gone.txt"],
                              verified="2026-11-13")
    validate(state)                     # the rules hold without checking files
    with pytest.raises(TrackerError, match="does not exist"):
        validate(state, root=tmp_path)


def test_committed_tracker_file_obeys_rules():
    with open(config.TRACKER_PATH, encoding="utf-8") as fh:
        state = json.load(fh)
    validate(state, root=config.ROOT)


def test_cli_status_and_start(tmp_path):
    path = tmp_path / "phase_status.json"
    run = lambda *args: subprocess.run(
        [sys.executable, "-m", "tracker", "--file", str(path), "--root", str(tmp_path), *args],
        cwd=ROOT, capture_output=True, text=True)
    assert run("status").returncode == 0
    assert run("start", "0").returncode == 0
    refused = run("start", "1")
    assert refused.returncode != 0 and "Phase 0" in refused.stderr
    assert json.loads(path.read_text())["phases"][0]["status"] == "In progress"
