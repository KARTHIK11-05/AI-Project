"""Task 0.1 gate test: the pinned environment builds from scratch."""
import subprocess
import sys
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Import name of every direct dependency pinned in requirements.txt.
DIRECT_IMPORTS = [
    "pandas", "numpy", "pyarrow", "yfinance", "xgboost", "optuna",
    "statsforecast", "arch", "torch", "sklearn", "transformers", "feedparser",
    "requests", "matplotlib", "streamlit", "filelock", "pytest",
]


def _pins() -> list[str]:
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def test_requirements_are_exact_pins():
    pins = _pins()
    assert pins
    for pin in pins:
        assert "==" in pin and not any(op in pin for op in (">", "<", "~", "*")), pin


def test_running_on_python_311():
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.slow
@pytest.mark.phase0
@pytest.mark.gate
def test_env_clean_install(tmp_path):
    """Builds a fresh venv from requirements.txt and imports every direct dependency.

    Needs PyPI (or a warm pip cache); it does not touch Yahoo, news feeds or Ollama.
    """
    env_dir = tmp_path / "venv"
    venv.EnvBuilder(with_pip=True).create(env_dir)
    py = env_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run([str(py), "-m", "pip", "install", "--quiet", "-r",
                    str(ROOT / "requirements.txt")], check=True, timeout=3600)
    subprocess.run([str(py), "-m", "pip", "check"], check=True, timeout=300)
    code = "; ".join(f"import {name}" for name in DIRECT_IMPORTS)
    subprocess.run([str(py), "-c", code], check=True, timeout=600)
