"""Task 2.1 and constitution rule 4: model libraries are imported only inside `models/`."""
import ast

import pytest

from conftest import repo_python_files

pytestmark = pytest.mark.phase2

MODEL_LIBRARIES = {"xgboost", "torch", "statsforecast", "arch", "transformers"}   # transformers: D68


def model_imports(source: str) -> list[str]:
    """Top-level model-library names imported by `source`, by statement or by a literal
    `importlib.import_module` / `__import__` call."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if node.level == 0 else []
        elif (isinstance(node, ast.Call) and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
              and ((isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
                   or (isinstance(node.func, ast.Name)
                       and node.func.id in ("__import__", "import_module")))):
            names = [node.args[0].value]
        else:
            continue
        found += [n.split(".")[0] for n in names if n.split(".")[0] in MODEL_LIBRARIES]
    return found


@pytest.mark.parametrize("source, expected", [
    ("import xgboost", ["xgboost"]),
    ("import torch.nn as nn", ["torch"]),
    ("from statsforecast.models import AutoARIMA", ["statsforecast"]),
    ("from arch import arch_model", ["arch"]),
    ("def f():\n    import torch\n", ["torch"]),
    ("import importlib\nimportlib.import_module('xgboost')", ["xgboost"]),
    ("__import__('arch.univariate')", ["arch"]),
    ("import archive, torchvision_like, xgboosted", []),
    ("from . import arch", []),
    ("x = 'import torch'", []),
])
def test_scanner_finds_model_imports(source, expected):
    assert model_imports(source) == expected


@pytest.mark.gate
def test_no_model_imports_outside_models():
    """Source scan of every project file: xgboost, torch, statsforecast and arch appear in
    import statements only under `models/`."""
    hits = []
    for rel, path in repo_python_files():
        if rel.startswith("models/"):
            continue
        for name in model_imports(path.read_text(encoding="utf-8")):
            hits.append(f"{rel}: {name}")
    assert hits == []
