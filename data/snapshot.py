"""The frozen research copy of the price lake (D81): `python -m data.snapshot freeze | verify`.

Yahoo revises old prices (dividend re-adjustments, replaced histories), and the weekly
refresh rewrites the live lake in full (TRD 6), so a result built on the live lake cannot be
re-run later. Research therefore reads a frozen copy: `freeze` copies every price file and
`universe.csv` from `config.LAKE_DIR` into `config.RESEARCH_LAKE_DIR`, runs the quality gate
on the copy into its own `config.RESEARCH_QUALITY_PATH`, and writes `MANIFEST.json` with one
SHA-256 over every file. `verify` recomputes it. `reports/research_snapshot.md` records the
snapshot for the paper.

A snapshot is frozen once. Replacing it needs a decision-log id (`--decision D<n>`); the old
copy is kept beside it as `lake_research_<first 12 of its digest>`. Nothing else writes here:
the downloader and the maintenance refresh only know `config.LAKE_DIR`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import config
from core.state import StateStore
from data.build_universe import read_universe
from data.db import _load
from data.quality_checker import run_quality_gate

MANIFEST = "MANIFEST.json"
QUALITY_REPORT = "data_quality.txt"
UNIVERSE_FILE = "universe.csv"
_DECISION = re.compile(r"D[1-9][0-9]*")


class SnapshotError(Exception):
    """No snapshot, a changed snapshot, or a replacement without a decision id."""


def _files(folder: Path) -> list[Path]:
    return sorted([*folder.glob("*.parquet"), *folder.glob(UNIVERSE_FILE)], key=lambda p: p.name)


def lake_digest(folder: Path) -> tuple[int, str]:
    """(file count, SHA-256 over every file's name and SHA-256, in name order)."""
    outer = hashlib.sha256()
    files = _files(Path(folder))
    for path in files:
        outer.update(path.name.encode("utf-8") + b"\0")
        outer.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii") + b"\n")
    return len(files), outer.hexdigest()


def read_manifest(target: Path | None = None) -> dict:
    path = Path(target if target is not None else config.RESEARCH_LAKE_DIR) / MANIFEST
    if not path.exists():
        raise SnapshotError(f"no research snapshot at {path.parent}; "
                            f"freeze one: python -m data.snapshot freeze")
    return json.loads(path.read_text(encoding="utf-8"))


def verify(target: Path | None = None) -> dict:
    """The manifest, if every file still matches it; SnapshotError otherwise."""
    target = Path(target if target is not None else config.RESEARCH_LAKE_DIR)
    manifest = read_manifest(target)
    n, digest = lake_digest(target)
    if (n, digest) != (manifest["files"], manifest["lake_digest"]):
        raise SnapshotError(f"the research snapshot at {target} changed since it was frozen: "
                            f"{n} files, digest {digest[:12]}; the manifest says "
                            f"{manifest['files']} files, {manifest['lake_digest'][:12]}")
    return manifest


def render_snapshot(manifest: dict) -> str:
    q = manifest["quality"]
    return "\n".join([
        "# Research price snapshot",
        "",
        "Research (the event table, the bake-off, the holdout, calibration, the SMC delta and the "
        "analog pool) and the tests that rebuild its results read this frozen copy of the price "
        "lake, never the live lake that the weekly refresh rewrites (D81).",
        "",
        f"- Prices up to: {manifest['asof']}",
        f"- Files: {manifest['files']} (price files and `universe.csv`)",
        f"- Snapshot digest (SHA-256): `{manifest['lake_digest']}`",
        f"- Frozen under: {manifest['decision_id']}",
        f"- Quality gate on the copy: {q['checked']} checked, {q['clean']} clean, "
        f"{q['trimmed']} used from a later date, {q['quarantined']} quarantined, "
        f"{q['missing']} in the universe with no data",
        "",
        "Check it with `python -m data.snapshot verify`.",
        "",
    ])


def freeze(*, source: Path | None = None, target: Path | None = None,
           decision_id: str | None = None, report_path: Path | None = None) -> dict:
    """Copies the live lake into the research snapshot, runs the quality gate on the copy and
    writes the manifest and `reports/research_snapshot.md`. Returns the manifest."""
    source = Path(source if source is not None else config.LAKE_DIR)
    target = Path(target if target is not None else config.RESEARCH_LAKE_DIR)
    if not (isinstance(decision_id, str) and _DECISION.fullmatch(decision_id)):
        raise SnapshotError(f"freezing a snapshot needs a decision-log id such as D81, "
                            f"got {decision_id!r}")
    old = None
    if target.exists():
        old = read_manifest(target)
        if old["decision_id"] == decision_id:
            raise SnapshotError(f"a snapshot was already frozen under {decision_id}; "
                                f"replacing it needs a new decision-log id")
    files = sorted(source.glob("*.parquet"))
    if not files:
        raise SnapshotError(f"no price files in {source}")
    staging = target.with_name(target.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, staging / path.name)
    shutil.copy2(config.UNIVERSE_PATH, staging / UNIVERSE_FILE)
    bench = staging / f"{config.BENCHMARK_TICKER}.parquet"
    if not bench.exists():
        shutil.rmtree(staging)
        raise SnapshotError(f"the benchmark {config.BENCHMARK_TICKER} is not in {source}")
    asof = _load(bench).index[-1].date()
    store = StateStore(staging / Path(config.RESEARCH_QUALITY_PATH).name)
    try:
        quality = run_quality_gate(asof=asof, lake_dir=staging, store=store,
                                   universe=read_universe(staging / UNIVERSE_FILE),
                                   report_path=staging / QUALITY_REPORT)
    finally:
        store.close()
    n, digest = lake_digest(staging)
    manifest = {"asof": asof.isoformat(), "files": n, "lake_digest": digest,
                "decision_id": decision_id, "replaces": old["lake_digest"] if old else None,
                "quality": {"checked": quality.checked, "clean": quality.clean,
                            "trimmed": len(quality.trimmed),
                            "quarantined": len(quality.quarantined),
                            "missing": len(quality.missing)}}
    (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                    encoding="utf-8", newline="\n")
    if old:
        target.rename(target.with_name(f"{target.name}_{old['lake_digest'][:12]}"))
    staging.rename(target)
    report = Path(report_path if report_path is not None
                  else config.REPORTS_DIR / "research_snapshot.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_snapshot(manifest), encoding="utf-8", newline="\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m data.snapshot")
    parser.add_argument("command", choices=["freeze", "verify"])
    parser.add_argument("--decision", default=None, help="decision-log id, such as D81")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        m = freeze(decision_id=args.decision)
        print(f"froze {m['files']} files up to {m['asof']}: {m['lake_digest'][:16]}; "
              f"{m['quality']['quarantined']} quarantined; reports/research_snapshot.md")
    else:
        m = verify()
        print(f"research snapshot intact: {m['files']} files up to {m['asof']}, "
              f"{m['lake_digest'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
