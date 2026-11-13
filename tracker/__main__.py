"""Command line for the phase tracker.

    python -m tracker status
    python -m tracker start 1
    python -m tracker evidence 1 reports/baseline.md
    python -m tracker complete 1 reports/baseline.md reports/charts
    python -m tracker reopen 1 --reason "harness flaw found in Phase 2"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tracker import Tracker, TrackerError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tracker", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, help="tracker file (default: config.TRACKER_PATH)")
    parser.add_argument("--root", type=Path, help="repository root (default: config.ROOT)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="show every phase")
    p = sub.add_parser("start", help="mark a phase In progress")
    p.add_argument("phase", type=int)
    p = sub.add_parser("evidence", help="attach evidence to the phase in progress")
    p.add_argument("phase", type=int)
    p.add_argument("paths", nargs="+", type=Path)
    p = sub.add_parser("complete", help="mark a phase Complete with its evidence")
    p.add_argument("phase", type=int)
    p.add_argument("paths", nargs="*", type=Path)
    p = sub.add_parser("reopen", help="reopen a Complete phase (and stop later phases)")
    p.add_argument("phase", type=int)
    p.add_argument("--reason", required=True)
    args = parser.parse_args(argv)

    tracker = Tracker(args.file, args.root)
    try:
        if args.command == "start":
            tracker.start(args.phase)
        elif args.command == "evidence":
            tracker.add_evidence(args.phase, args.paths)
        elif args.command == "complete":
            tracker.complete(args.phase, args.paths)
        elif args.command == "reopen":
            tracker.reopen(args.phase, args.reason)
    except TrackerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(tracker.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
