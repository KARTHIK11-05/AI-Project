"""Task 0.3: CLAUDE.md lists every module and the fixed rules; documents match decisions P1-P4."""
import re
from pathlib import Path

from conftest import repo_python_files

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CLAUDE_MD = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
FILE_GUIDE = (DOCS / "FILE_GUIDE.md").read_text(encoding="utf-8")
PRD = next(DOCS.glob("PRD v2*.md")).read_text(encoding="utf-8")
TRD = next(DOCS.glob("TRD v2*.md")).read_text(encoding="utf-8")

# TRD section 5.5: rules that must not be reversed.
FIXED_RULES = [
    "Price action originates every signal",
    "SMC/ICT only confirms or downgrades",
    "No autonomous execution",
    "No model library imports outside `models/`",
    "No data read past the as-of date",
]

# Public signatures from TRD sections 5, 6, 8 and 10.
PUBLIC_SIGNATURES = [
    "def simulate_trade(ohlcv: pd.DataFrame, signal_date: pd.Timestamp) -> TradeResult",
    "class SetupModel(Protocol)",
    "def get_ohlcv(ticker: str, start: date | None, end: date, asof: date) -> pd.DataFrame",
    "def sync_universe_data(tickers: list[str] | None = None, full: bool = False) -> SyncReport",
    "def run_quality_gate() -> QualityReport",
    "def run_backtest(model: SetupModel, events: pd.DataFrame, folds: list[Fold]) -> PerformanceReport",
    "def scan(asof: date) -> ScanResult",
]


def _planned_modules() -> set[str]:
    return {m for m in re.findall(r"`([\w/]+\.py)`", FILE_GUIDE) if not m.startswith("tests/")}


def _existing_modules() -> set[str]:
    return {rel for rel, path in repo_python_files(exclude=("tests/",))
            if path.name != "__init__.py"}


def test_claude_md_lists_modules():
    missing = sorted(m for m in _planned_modules() | _existing_modules() if f"`{m}`" not in CLAUDE_MD)
    assert missing == []


def test_claude_md_states_fixed_rules():
    for rule in FIXED_RULES:
        assert rule in CLAUDE_MD, rule


def test_claude_md_lists_public_signatures():
    for sig in PUBLIC_SIGNATURES:
        assert sig in CLAUDE_MD, sig


def test_file_guide_covers_existing_files():
    """Every tracked source file appears in the file guide (PRD section 12, rule 6)."""
    missing = sorted(m for m in _existing_modules() if f"`{m}`" not in FILE_GUIDE)
    assert missing == []


def test_trd_has_no_open_confirm_markers():
    assert "(confirm)" not in TRD


def test_no_v1_archive_in_documents():
    assert "archive/v1" not in TRD
    assert "archive/v1" not in PRD


def test_prd_records_d19_and_d20():
    assert re.search(r"^\| D19 \|.*TRD defaults", PRD, re.MULTILINE)
    assert re.search(r"^\| D20 \|.*rebuil", PRD, re.MULTILINE | re.IGNORECASE)


def test_prd_open_decisions_only_mentor_items():
    """Only the two mentor decisions were left open after Phase 0; each is either still
    open or closed by a decision-log row (D33, Checkpoint 2A)."""
    block = PRD.split("**Open decisions**", 1)[1].split("##", 1)[0]
    items = [ln for ln in block.splitlines() if ln.strip().startswith(("- [ ]", "- [x]"))]
    assert len(items) == 2
    assert all("mentor" in ln for ln in items)
    for ln in items:
        if ln.strip().startswith("- [x]"):
            ref = re.search(r"Closed by (D\d+)\.", ln)
            assert ref and f"| {ref.group(1)} |" in PRD, ln


def test_prd_salvage_and_phase4_gate_have_no_v1_assets():
    assert "Salvaged from v1**" not in PRD
    gate4 = PRD.split("### Phase 4", 1)[1].split("### Phase 5", 1)[0]
    assert "v1" not in gate4


def test_trd_flow_diagram_names_every_module():
    """PRD section 12, rule 4: the flow diagram is redrawn whenever a module is added."""
    section1 = TRD.split("## 1.", 1)[1].split("## 2.", 1)[0]
    diagram = section1.split("```text", 1)[1].split("```", 1)[0]
    def shown(module: str) -> bool:
        folder, _, name = module.rpartition("/")
        if name in ("__init__.py", "__main__.py"):     # a package is drawn as its folder
            return f"{folder}/" in diagram
        return re.search(r"\b" + re.escape(name) + r"\b", diagram) is not None

    missing = sorted(m for m in _planned_modules() if not shown(m))
    assert missing == []
