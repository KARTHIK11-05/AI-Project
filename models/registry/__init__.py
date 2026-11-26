"""The model registry (TRD 5.3, 14, D29).

Contenders are listed by name in `CONTENDERS` and imported only when asked for, so loading
the registry pulls in no model library. A saved model lives in
`REGISTRY_DIR/<name>/<version>/model`, written by the model's own `save`; versions are
`v1`, `v2`, ... and are never overwritten. `champion.json` in `REGISTRY_DIR` names the model
the scanner uses, with exactly the TRD section 14 fields; it is validated when written and
when read, and lanes 4-7 reach a model only through `load_champion`.

`frozen_params.json` records every contender's tuned parameters per fold, written once when
tuning ends (Task 2.12, D42) with the hashes of the table, config and harness they were
tuned on; the holdout run refuses to start without it.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import re
import shutil
from datetime import date
from pathlib import Path, PurePosixPath

import config
from models.base import SetupModel

# name -> "module:Class". Adding a contender here adds it to the contract suite (Task 2.4).
CONTENDERS: dict[str, str] = {
    "rule_baseline": "models.contenders.rule_baseline:RuleBaseline",
    "xgb": "models.contenders.xgb:XGBContender",
    "garch": "models.contenders.garch:GarchContender",
    "arima": "models.contenders.arima:ArimaContender",
    "ets": "models.contenders.ets:EtsContender",
    "lstm": "models.contenders.lstm:LstmContender",
}

CHAMPION_FILE = "champion.json"
FROZEN_FILE = "frozen_params.json"
MODEL_FILE = "model"
_VERSION = re.compile(r"v[1-9][0-9]*")
_HASH = re.compile(r"[0-9a-f]{64}")


class RegistryError(Exception):
    """A registry or champion.json problem, with a message that says what to do."""


@dataclasses.dataclass(frozen=True)
class Champion:
    model_name: str
    version: str
    model_path: str                       # relative to REGISTRY_DIR: <name>/<version>/model
    calibration_path: str | None          # relative to REGISTRY_DIR; set in Phase 3
    threshold: float | None               # set in Phase 3
    quadrant_medians: dict | None         # set in Phase 3
    trained_through: str                  # ISO date of the last training signal window
    event_table_hash: str                 # full SHA-256 of the event table trained on


CHAMPION_FIELDS = tuple(f.name for f in dataclasses.fields(Champion))


def _root(root: Path | None) -> Path:
    return Path(root) if root is not None else Path(config.REGISTRY_DIR)


def contender_class(name: str) -> type:
    """The contender class registered under `name`, imported on first use."""
    if name not in CONTENDERS:
        raise RegistryError(f"{name!r} is not a registered contender ({sorted(CONTENDERS)})")
    module, cls = CONTENDERS[name].split(":")
    return getattr(importlib.import_module(module), cls)


def versions(name: str, *, root: Path | None = None) -> list[str]:
    """Saved versions of `name`, oldest first."""
    folder = _root(root) / name
    if not folder.is_dir():
        return []
    found = [p.name for p in folder.iterdir() if p.is_dir() and _VERSION.fullmatch(p.name)]
    return sorted(found, key=lambda v: int(v[1:]))


def save_model(model: SetupModel, version: str | None = None, *,
               root: Path | None = None) -> str:
    """Saves `model` as a new version of its name and returns the version."""
    contender_class(model.name)
    if version is None:
        existing = versions(model.name, root=root)
        version = f"v{int(existing[-1][1:]) + 1}" if existing else "v1"
    elif not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise RegistryError(f"version must look like v1, v2, ...; got {version!r}")
    folder = _root(root) / model.name / version
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        folder.mkdir()
    except FileExistsError:
        raise RegistryError(f"{model.name} {version} exists; versions are never overwritten") from None
    try:
        model.save(folder / MODEL_FILE)
        if not (folder / MODEL_FILE).exists():
            raise RegistryError(f"{model.name}.save wrote nothing at {folder / MODEL_FILE}")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return version


def load_model(name: str, version: str, *, root: Path | None = None) -> SetupModel:
    cls = contender_class(name)
    path = _root(root) / name / version / MODEL_FILE
    if not path.exists():
        raise RegistryError(f"no saved model {name} {version} at {path}")
    return cls.load(path)


# --- champion.json ---------------------------------------------------------------------

def _relative_inside(value) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    p = PurePosixPath(value)
    return not p.is_absolute() and ".." not in p.parts and ":" not in value


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate(data: dict) -> Champion:
    if not isinstance(data, dict) or set(data) != set(CHAMPION_FIELDS):
        got = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise RegistryError(f"champion.json must have exactly the fields {list(CHAMPION_FIELDS)}; "
                            f"got {got}")
    name, version = data["model_name"], data["version"]
    if name not in CONTENDERS:
        raise RegistryError(f"champion.json: model_name {name!r} is not a registered contender")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise RegistryError(f"champion.json: version must look like v1, v2, ...; got {version!r}")
    if data["model_path"] != f"{name}/{version}/{MODEL_FILE}":
        raise RegistryError(f"champion.json: model_path must be {name}/{version}/{MODEL_FILE}; "
                            f"got {data['model_path']!r}")
    cal = data["calibration_path"]
    if cal is not None and not _relative_inside(cal):
        raise RegistryError(f"champion.json: calibration_path must be null or a path inside the "
                            f"registry; got {cal!r}")
    thr = data["threshold"]
    if thr is not None and not (_is_number(thr) and 0 <= thr <= 1):
        raise RegistryError(f"champion.json: threshold must be null or a number in [0, 1]; got {thr!r}")
    med = data["quadrant_medians"]
    if med is not None and not (isinstance(med, dict)
                                and all(isinstance(k, str) and _is_number(v) for k, v in med.items())):
        raise RegistryError(f"champion.json: quadrant_medians must be null or names to numbers; "
                            f"got {med!r}")
    through = data["trained_through"]
    try:
        ok = isinstance(through, str) and date.fromisoformat(through).isoformat() == through
    except ValueError:
        ok = False
    if not ok:
        raise RegistryError(f"champion.json: trained_through must be a YYYY-MM-DD date; got {through!r}")
    if not isinstance(data["event_table_hash"], str) or not _HASH.fullmatch(data["event_table_hash"]):
        raise RegistryError("champion.json: event_table_hash must be the full 64-character "
                            "SHA-256 of the event table")
    return Champion(**{**data, "threshold": None if thr is None else float(thr)})


def write_champion(champion: Champion, *, root: Path | None = None) -> Path:
    """Validates and writes `champion.json` (sorted keys, LF) and returns its path."""
    data = dataclasses.asdict(champion)
    _validate(data)
    path = _root(root) / CHAMPION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return path


def read_champion(*, root: Path | None = None) -> Champion:
    path = _root(root) / CHAMPION_FILE
    if not path.exists():
        raise RegistryError(f"no champion: {path} does not exist; the bake-off (Task 2.14) "
                            f"names the first one")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RegistryError(f"champion.json is not valid JSON: {exc}") from None
    return _validate(data)


def load_champion(*, root: Path | None = None) -> SetupModel:
    """The model `champion.json` names. The only way lanes 4-7 reach a model."""
    champion = read_champion(root=root)
    return load_model(champion.model_name, champion.version, root=root)


# --- frozen tuning parameters (Task 2.12, D42) ------------------------------------------

def write_frozen_params(params: dict, *, event_table_hash: str, config_hash: str,
                        harness_hash: str, root: Path | None = None) -> Path:
    """Writes `frozen_params.json` once: model -> fold name -> parameters, with the hashes
    they were tuned under. A second write is refused; tuning is frozen."""
    for name, folds in params.items():
        if name not in CONTENDERS:
            raise RegistryError(f"frozen params: {name!r} is not a registered contender")
        if not isinstance(folds, dict) or not folds or not all(
                isinstance(f, str) and isinstance(p, dict) for f, p in folds.items()):
            raise RegistryError(f"frozen params: {name} needs fold name -> parameter dict")
    hashes = {"event_table_hash": event_table_hash, "config_hash": config_hash,
              "harness_hash": harness_hash}
    for key, value in hashes.items():
        if not isinstance(value, str) or not _HASH.fullmatch(value):
            raise RegistryError(f"frozen params: {key} must be a full 64-character SHA-256")
    path = _root(root) / FROZEN_FILE
    if path.exists():
        raise RegistryError(f"tuning is already frozen in {path}; it is written once")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps({**hashes, "params": params}, indent=2, sort_keys=True)
                      + "\n").encode("utf-8"))
    return path


_DECISION = re.compile(r"D[1-9][0-9]*")


def rebind_frozen_params(*, decision_id: str, event_table_hash: str, config_hash: str,
                         harness_hash: str, root: Path | None = None) -> Path:
    """Moves the frozen parameters, unchanged, to a rebuilt event table (D81). The old hashes
    and the decision id are appended to `rebound`; the parameters are never retuned here."""
    if not (isinstance(decision_id, str) and _DECISION.fullmatch(decision_id)):
        raise RegistryError(f"rebinding frozen params needs a decision-log id, got {decision_id!r}")
    frozen = read_frozen_params(root=root)
    hashes = {"event_table_hash": event_table_hash, "config_hash": config_hash,
              "harness_hash": harness_hash}
    for key, value in hashes.items():
        if not isinstance(value, str) or not _HASH.fullmatch(value):
            raise RegistryError(f"frozen params: {key} must be a full 64-character SHA-256")
    history = list(frozen.get("rebound", []))
    if any(r["decision_id"] == decision_id for r in history):
        raise RegistryError(f"frozen params were already rebound under {decision_id}")
    history.append({"decision_id": decision_id, **{k: frozen[k] for k in hashes}})
    path = _root(root) / FROZEN_FILE
    path.write_bytes((json.dumps({**frozen, **hashes, "rebound": history}, indent=2,
                                 sort_keys=True) + "\n").encode("utf-8"))
    return path


def read_frozen_params(*, root: Path | None = None) -> dict:
    path = _root(root) / FROZEN_FILE
    if not path.exists():
        raise RegistryError(f"tuning is not frozen: {path} does not exist (Task 2.12 writes it)")
    return json.loads(path.read_text(encoding="utf-8"))
