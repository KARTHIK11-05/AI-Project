"""The test-results report: python -m tracker.suite_report (D45)."""
import random

import pytest

from tracker import suite_report
from tracker.suite_report import CaseResult, render_suite_report, run_tests

pytestmark = pytest.mark.phase2

SAMPLE = '''
import pytest

@pytest.fixture
def broken():
    raise RuntimeError("fixture fails")

@pytest.mark.phase1
@pytest.mark.gate
def test_good():
    assert True

@pytest.mark.phase2
def test_bad():
    assert 1 == 2

@pytest.mark.skip(reason="not today")
def test_skipped():
    pass

def test_error(broken):
    pass
'''

INI = """[pytest]
addopts = -p no:cacheprovider
markers =
    phase1: phase 1
    phase2: phase 2
    gate: gate
"""

ROWS = [
    CaseResult("tests/test_a.py::test_one", "passed", 1.5, ("gate", "phase0")),
    CaseResult("tests/test_a.py::test_two", "passed", 0.25, ("phase0",)),
    CaseResult("tests/test_b.py::test_three", "failed", 2.0, ("phase1",)),
    CaseResult("tests/test_b.py::test_four", "skipped", 0.0, ("phase1",)),
    CaseResult("tests/test_c.py::test_five", "error", 0.5, ()),
]


def test_run_tests_records_outcomes_markers_and_durations(tmp_path):
    (tmp_path / "pytest.ini").write_text(INI, encoding="utf-8")
    (tmp_path / "test_sample_suite_run.py").write_text(SAMPLE, encoding="utf-8")
    rows, seconds, code = run_tests(["-q", "-c", str(tmp_path / "pytest.ini"),
                                     "--rootdir", str(tmp_path), str(tmp_path)])
    by_name = {r.nodeid.rsplit("::", 1)[1]: r for r in rows}
    assert {n: r.outcome for n, r in by_name.items()} == {
        "test_good": "passed", "test_bad": "failed", "test_skipped": "skipped",
        "test_error": "error"}
    assert by_name["test_good"].gate and by_name["test_good"].phase == "phase1"
    assert by_name["test_bad"].phase == "phase2" and not by_name["test_bad"].gate
    assert by_name["test_error"].phase == "none"
    assert all(r.seconds >= 0 for r in rows) and seconds > 0
    assert code == 1


def test_run_tests_honours_marker_selection(tmp_path):
    (tmp_path / "pytest.ini").write_text(INI, encoding="utf-8")
    (tmp_path / "test_sample_suite_select.py").write_text(SAMPLE, encoding="utf-8")
    rows, _, code = run_tests(["-q", "-c", str(tmp_path / "pytest.ini"), "--rootdir",
                               str(tmp_path), "-m", "gate", str(tmp_path)])
    assert [r.nodeid.rsplit("::", 1)[1] for r in rows] == ["test_good"]
    assert code == 0


def test_report_tables_count_every_outcome():
    text = render_suite_report(ROWS, selection="not network", seconds=125.0, exit_code=1)
    assert text.startswith("# Test results\n")
    for heading in ("## 1. Summary", "## 2. By phase", "## 3. Gate tests", "## 4. By file",
                    "## 5. Tests that did not pass"):
        assert heading in text
    assert '`pytest -m "not network"`' in text
    assert "| 5 | 2 | 1 | 1 | 1 | 2.1 min |" in text
    assert "| phase0 | 2 | 2 | 0 | 0 | 0 | 1 |" in text
    assert "| phase1 | 2 | 0 | 1 | 1 | 0 | 0 |" in text
    assert "| none | 1 | 0 | 0 | 0 | 1 | 0 |" in text
    assert "| `tests/test_a.py::test_one` | phase0 | passed | 1.5 |" in text
    gates = text.split("## 3. Gate tests", 1)[1].split("## 4.", 1)[0]
    assert "test_two" not in gates
    assert "| `tests/test_a.py` | 2 | 2 | 0 | 0 | 0 | 1.8 | `test_one` (1.5) |" in text
    failed = text.split("## 5. Tests that did not pass", 1)[1]
    assert "| `tests/test_b.py::test_three` | failed |" in failed
    assert "| `tests/test_b.py::test_four` | skipped |" in failed
    assert "| `tests/test_c.py::test_five` | error |" in failed
    assert "test_one" not in failed


def test_report_phases_sorted_numerically():
    rows = [CaseResult("t.py::a", "passed", 0.0, ("phase10",)),
            CaseResult("t.py::b", "passed", 0.0, ("phase2",))]
    text = render_suite_report(rows, selection=None, seconds=1.0, exit_code=0)
    assert text.index("| phase2 |") < text.index("| phase10 |")
    assert "`pytest` (everything)" in text


def test_report_deterministic():
    first = render_suite_report(ROWS, selection=None, seconds=10.0, exit_code=1)
    shuffled = ROWS[:]
    random.Random(3).shuffle(shuffled)
    assert render_suite_report(shuffled, selection=None, seconds=10.0, exit_code=1) == first
    assert render_suite_report(ROWS[::-1], selection=None, seconds=10.0, exit_code=1) == first


def test_all_passed_report_says_so():
    rows = [r for r in ROWS if r.outcome == "passed"]
    text = render_suite_report(rows, selection=None, seconds=1.0, exit_code=0)
    assert "Every selected test passed." in text
    assert "Result: **all passed**" in text
    bad = render_suite_report(ROWS, selection=None, seconds=1.0, exit_code=1)
    assert "Result: **3 not passed**" in bad


def test_main_writes_report(tmp_path, monkeypatch):
    seen = {}

    def fake_run(args):
        seen["args"] = args
        return ROWS, 60.0, 1

    monkeypatch.setattr(suite_report, "run_tests", fake_run)
    out = tmp_path / "test_results.md"
    code = suite_report.main(["-m", "not network", "--out", str(out)])
    assert code == 1
    assert seen["args"][-2:] == ["-m", "not network"]
    data = out.read_bytes()
    assert b"\r\n" not in data
    assert data.decode("utf-8") == render_suite_report(ROWS, selection="not network",
                                                      seconds=60.0, exit_code=1)
