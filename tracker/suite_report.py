"""The test-results report (D45).

    python -m tracker.suite_report                     # everything -> reports/test_results.md
    python -m tracker.suite_report -m "not network"    # a marker selection
    python -m tracker.suite_report --out PATH

Runs pytest in this process with a small recording plugin, keeps each test's outcome
(passed, failed, skipped or error), its time and its markers, and writes a Markdown report:
a summary, counts per phase marker, every gate test, counts per test file and every test
that did not pass. Reports are written by code only (CLAUDE.md rule 13). Rows are sorted
before anything is printed, so the same results give the same text; only the times vary
from run to run.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

import config

_PHASE = re.compile(r"phase(\d+)$")
OUTCOMES = ("passed", "failed", "skipped", "error")
REPORT_NAME = "test_results.md"


@dataclass(frozen=True)
class CaseResult:
    """One test: pytest node id, outcome, seconds over setup, call and teardown, markers."""
    nodeid: str
    outcome: str
    seconds: float
    markers: tuple[str, ...]

    @property
    def file(self) -> str:
        return self.nodeid.split("::", 1)[0]

    @property
    def name(self) -> str:
        return self.nodeid.split("::", 1)[-1]

    @property
    def phase(self) -> str:
        phases = sorted((int(m.group(1)), name) for name in self.markers
                        if (m := _PHASE.match(name)))
        return phases[0][1] if phases else "none"

    @property
    def gate(self) -> bool:
        return "gate" in self.markers


class _Recorder:
    """pytest plugin: markers of every test that runs, and its outcome and time."""

    def __init__(self) -> None:
        self.markers: dict[str, tuple[str, ...]] = {}
        self.outcome: dict[str, str] = {}
        self.seconds: dict[str, float] = {}

    def pytest_runtest_protocol(self, item, nextitem):   # noqa: ARG002  (pytest hook)
        self.markers[item.nodeid] = tuple(sorted({m.name for m in item.iter_markers()}))

    def pytest_runtest_logreport(self, report) -> None:
        nodeid = report.nodeid
        self.seconds[nodeid] = self.seconds.get(nodeid, 0.0) + report.duration
        if report.when == "call":
            self.outcome[nodeid] = "skipped" if report.skipped else report.outcome
        elif report.failed:
            self.outcome[nodeid] = "error"            # a fixture failed in setup or teardown
        elif report.skipped:
            self.outcome[nodeid] = "skipped"

    def results(self) -> list[CaseResult]:
        return [CaseResult(n, self.outcome[n], self.seconds.get(n, 0.0), self.markers.get(n, ()))
                for n in sorted(self.outcome)]


def run_tests(args: Sequence[str]) -> tuple[list[CaseResult], float, int]:
    """Runs pytest with `args` in this process; returns (results, wall seconds, exit code)."""
    recorder = _Recorder()
    start = time.monotonic()
    code = int(pytest.main(list(args), plugins=[recorder]))
    return recorder.results(), time.monotonic() - start, code


def _counts(rows: Iterable[CaseResult]) -> list[int]:
    rows = list(rows)
    return [len(rows)] + [sum(r.outcome == o for r in rows) for o in OUTCOMES]


def _cells(values: Iterable[object]) -> str:
    return "| " + " | ".join(str(v) for v in values) + " |"


def _phase_key(phase: str) -> tuple[int, int]:
    m = _PHASE.match(phase)
    return (0, int(m.group(1))) if m else (1, 0)


def render_suite_report(results: Iterable[CaseResult], *, selection: str | None,
                        seconds: float, exit_code: int) -> str:
    rows = sorted(results, key=lambda r: r.nodeid)
    counts = _counts(rows)
    not_passed = [r for r in rows if r.outcome != "passed"]
    command = f'`pytest -m "{selection}"`' if selection else "`pytest` (everything)"
    verdict = "all passed" if not not_passed else f"{len(not_passed)} not passed"
    lines = [
        "# Test results", "",
        f"- Command: {command}",
        f"- Result: **{verdict}** (pytest exit code {exit_code})",
        f"- Config hash: `{config.config_hash()}`",
        "- Times are wall-clock seconds and vary from run to run; counts do not.", "",
        "## 1. Summary", "",
        "| Tests | Passed | Failed | Skipped | Errors | Run time |",
        "| --- | --- | --- | --- | --- | --- |",
        _cells(counts + [f"{seconds / 60:.1f} min"]), "",
        "## 2. By phase", "",
        "Each test counts under its phase marker; `none` is a test with no phase marker.", "",
        "| Phase | Tests | Passed | Failed | Skipped | Errors | Gate tests |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for phase in sorted({r.phase for r in rows}, key=_phase_key):
        group = [r for r in rows if r.phase == phase]
        lines.append(_cells([phase] + _counts(group) + [sum(r.gate for r in group)]))

    gates = [r for r in rows if r.gate]
    lines += ["", "## 3. Gate tests", ""]
    if gates:
        lines += ["| Test | Phase | Result | Seconds |", "| --- | --- | --- | --- |"]
        lines += [_cells([f"`{r.nodeid}`", r.phase, r.outcome, f"{r.seconds:.1f}"])
                  for r in sorted(gates, key=lambda r: (_phase_key(r.phase), r.nodeid))]
    else:
        lines.append("No gate test was selected.")

    lines += ["", "## 4. By file", "",
              "| File | Tests | Passed | Failed | Skipped | Errors | Seconds | Slowest test (s) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for file in sorted({r.file for r in rows}):
        group = [r for r in rows if r.file == file]
        slowest = max(group, key=lambda r: (r.seconds, r.nodeid))
        lines.append(_cells([f"`{file}`"] + _counts(group)
                            + [f"{sum(r.seconds for r in group):.1f}",
                               f"`{slowest.name}` ({slowest.seconds:.1f})"]))

    lines += ["", "## 5. Tests that did not pass", ""]
    if not_passed:
        lines += ["| Test | Result |", "| --- | --- |"]
        lines += [_cells([f"`{r.nodeid}`", r.outcome]) for r in not_passed]
    else:
        lines.append("Every selected test passed.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tracker.suite_report", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", dest="markexpr", help="pytest marker expression (default: all)")
    parser.add_argument("--out", type=Path, help=f"report path (default: reports/{REPORT_NAME})")
    args = parser.parse_args(argv)
    pytest_args = ["-q"] + (["-m", args.markexpr] if args.markexpr else [])
    results, seconds, code = run_tests(pytest_args)
    out = args.out or Path(config.REPORTS_DIR) / REPORT_NAME
    out.write_text(render_suite_report(results, selection=args.markexpr, seconds=seconds,
                                       exit_code=code), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
