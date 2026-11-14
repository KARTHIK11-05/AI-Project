"""Task 2.1: the model registry and `champion.json` (TRD 5.3, 14)."""
import json

import pandas as pd
import pytest

from models.base import SetupModel
from models.contenders.rule_baseline import RuleBaseline
from models.registry import (CHAMPION_FIELDS, CONTENDERS, Champion, RegistryError,
                             contender_class, load_champion, load_model, read_champion,
                             save_model, versions, write_champion)

pytestmark = pytest.mark.phase2

HASH = "ab" * 32


@pytest.fixture
def root(tmp_path):
    return tmp_path / "registry"


def _fitted(rate_labels=(1, 0, 0, 1)):
    model = RuleBaseline()
    events = pd.DataFrame({"label": list(rate_labels)})
    model.fit(events, pd.Timestamp("2024-12-31"))
    return model


def _champion(version="v1", **changes):
    fields = dict(model_name="rule_baseline", version=version,
                  model_path=f"rule_baseline/{version}/model", calibration_path=None,
                  threshold=None, quadrant_medians=None, trained_through="2024-12-31",
                  event_table_hash=HASH)
    fields.update(changes)
    return Champion(**fields)


def test_registry_save_load_roundtrip(root):
    model = _fitted()
    assert save_model(model, root=root) == "v1"
    assert save_model(_fitted((1, 1, 1, 0)), root=root) == "v2"
    assert versions("rule_baseline", root=root) == ["v1", "v2"]
    loaded = load_model("rule_baseline", "v1", root=root)
    assert isinstance(loaded, RuleBaseline)
    assert loaded.hit_rate == model.hit_rate == 0.5
    assert load_model("rule_baseline", "v2", root=root).hit_rate == 0.75


def test_versions_sort_numerically(root):
    for _ in range(11):
        save_model(_fitted(), root=root)
    assert versions("rule_baseline", root=root)[-2:] == ["v10", "v11"]
    assert versions("rule_baseline", root=root)[:2] == ["v1", "v2"]


def test_explicit_version_and_no_overwrite(root):
    assert save_model(_fitted(), version="v7", root=root) == "v7"
    with pytest.raises(RegistryError, match="exists"):
        save_model(_fitted(), version="v7", root=root)
    assert save_model(_fitted(), root=root) == "v8"


@pytest.mark.parametrize("bad", ["", "../x", "v1/x", "latest", "v0", "v01", "V1"])
def test_bad_version_rejected(root, bad):
    with pytest.raises(RegistryError, match="version"):
        save_model(_fitted(), version=bad, root=root)


def test_unregistered_model_refused(root):
    class Stranger(RuleBaseline):
        name = "stranger"
    with pytest.raises(RegistryError, match="stranger"):
        save_model(Stranger(), root=root)
    with pytest.raises(RegistryError, match="stranger"):
        contender_class("stranger")


def test_failed_save_leaves_no_version(root):
    class Broken(RuleBaseline):
        def save(self, path):
            raise OSError("disk full")
    with pytest.raises(OSError):
        save_model(Broken(), root=root)
    assert versions("rule_baseline", root=root) == []
    assert save_model(_fitted(), root=root) == "v1"


def test_load_missing_version_raises_clear_error(root):
    with pytest.raises(RegistryError, match="rule_baseline v3"):
        load_model("rule_baseline", "v3", root=root)


def test_contender_registry_names_match_classes():
    assert "rule_baseline" in CONTENDERS
    for name in CONTENDERS:
        cls = contender_class(name)
        assert cls.name == name
        assert isinstance(cls(), SetupModel)


def test_champion_json_schema(root):
    """The file holds exactly the TRD section 14 fields, as sorted JSON."""
    assert set(CHAMPION_FIELDS) == {
        "model_name", "version", "model_path", "calibration_path", "threshold",
        "quadrant_medians", "trained_through", "event_table_hash"}
    save_model(_fitted(), root=root)
    path = write_champion(_champion(threshold=0.35,
                                    quadrant_medians={"days_to_target": 12.0, "roi_pct": 9.5}),
                          root=root)
    assert path == root / "champion.json"
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    data = json.loads(raw)
    assert set(data) == set(CHAMPION_FIELDS)
    assert list(data) == sorted(data)
    assert read_champion(root=root) == _champion(
        threshold=0.35, quadrant_medians={"days_to_target": 12.0, "roi_pct": 9.5})


@pytest.mark.parametrize("change, match", [
    (lambda d: d.pop("threshold"), "fields"),
    (lambda d: d.update(extra=1), "fields"),
    (lambda d: d.update(model_name="nobody"), "nobody"),
    (lambda d: d.update(threshold=1.5), "threshold"),
    (lambda d: d.update(threshold="0.3"), "threshold"),
    (lambda d: d.update(trained_through="2024-13-01"), "trained_through"),
    (lambda d: d.update(event_table_hash="xyz"), "event_table_hash"),
    (lambda d: d.update(version="latest"), "version"),
    (lambda d: d.update(model_path="/abs/model"), "model_path"),
    (lambda d: d.update(model_path="../outside/model"), "model_path"),
    (lambda d: d.update(trained_through="20241231"), "trained_through"),
    (lambda d: d.update(calibration_path=3), "calibration_path"),
    (lambda d: d.update(calibration_path="../calibration.json"), "calibration_path"),
    (lambda d: d.update(calibration_path="C:/calibration.json"), "calibration_path"),
    (lambda d: d.update(quadrant_medians=[1, 2]), "quadrant_medians"),
])
def test_champion_json_rejected_when_malformed(root, change, match):
    save_model(_fitted(), root=root)
    path = write_champion(_champion(), root=root)
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RegistryError, match=match):
        read_champion(root=root)


def test_write_champion_validates_before_writing(root):
    with pytest.raises(RegistryError, match="threshold"):
        write_champion(_champion(threshold=-0.1), root=root)
    assert not (root / "champion.json").exists()


def test_load_champion_returns_setup_model(root):
    save_model(_fitted(), root=root)
    save_model(_fitted((1, 1, 1, 0)), root=root)
    write_champion(_champion(version="v2", model_path="rule_baseline/v2/model"), root=root)
    model = load_champion(root=root)
    assert isinstance(model, SetupModel)
    assert isinstance(model, RuleBaseline) and model.hit_rate == 0.75


def test_missing_champion_raises_clear_error(root):
    with pytest.raises(RegistryError, match="no champion"):
        read_champion(root=root)
    with pytest.raises(RegistryError, match="no champion"):
        load_champion(root=root)


def test_champion_pointing_at_missing_model_raises(root):
    write_champion(_champion(), root=root)
    with pytest.raises(RegistryError, match="rule_baseline v1"):
        load_champion(root=root)


def test_default_root_is_config_registry_dir(monkeypatch, tmp_path):
    import config
    monkeypatch.setattr(config, "REGISTRY_DIR", tmp_path)
    assert save_model(_fitted()) == "v1"
    assert (tmp_path / "rule_baseline" / "v1" / "model").is_file()


def test_registry_package_is_committed_but_saved_models_are_not():
    from pathlib import Path
    ignore = (Path(__file__).resolve().parents[1] / ".gitignore").read_text().splitlines()
    assert "models/registry/*" in ignore
    assert "!models/registry/__init__.py" in ignore
    assert "!models/registry/champion.json" in ignore


# --- frozen tuning parameters (Task 2.12, D42) ------------------------------------------

def _frozen():
    return {"rule_baseline": {"fold1": {}, "holdout": {}},
            "xgb": {"fold1": {"max_depth": 3, "learning_rate": 0.1}, "holdout": {"max_depth": 5}}}


def test_frozen_params_round_trip(root):
    from models.registry import FROZEN_FILE, read_frozen_params, write_frozen_params
    path = write_frozen_params(_frozen(), event_table_hash=HASH, config_hash="cd" * 32,
                               harness_hash="ef" * 32, root=root)
    assert path == root / FROZEN_FILE == root / "frozen_params.json"
    data = read_frozen_params(root=root)
    assert data["params"] == _frozen()
    assert (data["event_table_hash"], data["config_hash"], data["harness_hash"]) == (
        HASH, "cd" * 32, "ef" * 32)
    raw = path.read_bytes()
    assert b"\r\n" not in raw and list(json.loads(raw)) == sorted(json.loads(raw))


def test_frozen_params_are_written_once(root):
    from models.registry import write_frozen_params
    write_frozen_params(_frozen(), event_table_hash=HASH, config_hash=HASH, harness_hash=HASH,
                        root=root)
    with pytest.raises(RegistryError, match="frozen"):
        write_frozen_params(_frozen(), event_table_hash=HASH, config_hash=HASH,
                            harness_hash=HASH, root=root)


@pytest.mark.parametrize("params, hashes, match", [
    ({"nobody": {"fold1": {}}}, {}, "nobody"),
    ({"xgb": {"fold1": [1]}}, {}, "xgb"),
    ({"xgb": {}}, {}, "xgb"),
    (_frozen(), {"event_table_hash": "short"}, "event_table_hash"),
])
def test_frozen_params_validated(root, params, hashes, match):
    from models.registry import write_frozen_params
    kw = {"event_table_hash": HASH, "config_hash": HASH, "harness_hash": HASH, **hashes}
    with pytest.raises(RegistryError, match=match):
        write_frozen_params(params, root=root, **kw)


def test_missing_frozen_params_raise_clear_error(root):
    from models.registry import read_frozen_params
    with pytest.raises(RegistryError, match="not frozen"):
        read_frozen_params(root=root)


def test_frozen_params_file_is_committed():
    from pathlib import Path
    ignore = (Path(__file__).resolve().parents[1] / ".gitignore").read_text().splitlines()
    assert "!models/registry/frozen_params.json" in ignore
