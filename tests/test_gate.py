"""Task 3.4: the decision gate (TRD 10 step 4, D51)."""
import math

import pytest

import config
from decision.gate import GATE_CHECKS, GateResult, check_gate, trade_measures

pytestmark = pytest.mark.phase3

THRESHOLD = 0.40
GOOD = dict(p_adj=0.45, rr=3.0, risk_pct=4.5, target_pct=13.5)


def _check(**over):
    return check_gate(**{**GOOD, **over}, threshold=THRESHOLD)


@pytest.mark.gate
@pytest.mark.parametrize("field, edge, below, above, at_least", [
    ("p_adj", THRESHOLD, THRESHOLD - 1e-6, THRESHOLD + 1e-6, True),
    ("rr", config.RR_MULTIPLE, config.RR_MULTIPLE - 0.01, config.RR_MULTIPLE + 0.01, True),
    ("risk_pct", config.RISK_MAX_PCT, config.RISK_MAX_PCT - 0.01, config.RISK_MAX_PCT + 0.01, False),
    ("target_pct", config.MIN_TARGET_PCT, config.MIN_TARGET_PCT - 0.01, config.MIN_TARGET_PCT + 0.01, True),
])
def test_gate_boundaries(field, edge, below, above, at_least):
    """Just below and just above each gate value; equality passes ("at least" / "at most")."""
    check = {"p_adj": "probability", "rr": "rr", "risk_pct": "risk", "target_pct": "target"}[field]
    assert _check(**{field: edge}).passed
    low, high = _check(**{field: below}), _check(**{field: above})
    if at_least:
        assert not low.passed and low.failed == (check,)
        assert high.passed
    else:
        assert low.passed
        assert not high.passed and high.failed == (check,)


def test_all_failures_reported_in_order():
    result = _check(p_adj=0.1, rr=2.0, risk_pct=6.0, target_pct=5.0)
    assert result == GateResult(passed=False, failed=GATE_CHECKS)
    assert _check() == GateResult(passed=True, failed=())


def test_nan_fails_its_check():
    assert _check(p_adj=float("nan")).failed == ("probability",)
    assert _check(rr=float("nan")).failed == ("rr",)
    assert _check(risk_pct=float("nan")).failed == ("risk",)
    assert _check(target_pct=float("nan")).failed == ("target",)


def test_threshold_must_be_set():
    with pytest.raises(ValueError, match="threshold"):
        check_gate(**GOOD, threshold=None)


@pytest.mark.parametrize("risk", [config.RISK_MIN_PCT, 4.37, config.RISK_MAX_PCT])
def test_trade_rule_levels_pass_at_equality(risk):
    """Levels built by the trade rule sit exactly on RR 3 and, at minimum risk, on the 12%
    target; float rounding must not reject them."""
    entry = 1234.56
    stop = entry * (1 - risk / 100)
    target = entry * (1 + config.RR_MULTIPLE * risk / 100)
    m = trade_measures(entry, stop, target)
    assert m["risk_pct"] == pytest.approx(risk)
    assert m["rr"] == pytest.approx(config.RR_MULTIPLE)
    assert m["target_pct"] == pytest.approx(config.RR_MULTIPLE * risk)
    assert check_gate(p_adj=THRESHOLD, **m, threshold=THRESHOLD).passed


def test_trade_measures_rejects_bad_levels():
    with pytest.raises(ValueError):
        trade_measures(100.0, 100.0, 112.0)          # no risk
    with pytest.raises(ValueError):
        trade_measures(100.0, 96.0, 99.0)            # target below entry
    assert math.isnan(trade_measures(float("nan"), 96.0, 112.0)["rr"])
