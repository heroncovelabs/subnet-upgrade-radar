import pytest

from subnet_upgrade_radar.canary_gate import evaluate_canary_upgrade


def _m(error_rate=0.01, p95=100.0, missed=0, peers=50):
    return {
        "error_rate": error_rate,
        "p95_latency_ms": p95,
        "missed_blocks": missed,
        "peer_count": peers,
    }


def test_identical_metrics_proceed():
    result = evaluate_canary_upgrade(_m(), _m())
    assert result["decision"] == "proceed"
    assert result["reasons"] == []


def test_improvement_proceeds():
    result = evaluate_canary_upgrade(_m(error_rate=0.05, p95=200, missed=3, peers=40),
                                     _m(error_rate=0.01, p95=100, missed=0, peers=50))
    assert result["decision"] == "proceed"


def test_error_delta_over_limit_rolls_back():
    result = evaluate_canary_upgrade(_m(error_rate=0.01), _m(error_rate=0.05))
    assert result["decision"] == "rollback"
    assert result["checks"]["error_rate"]["breached"] is True
    assert any("error_rate" in r for r in result["reasons"])


def test_error_delta_at_limit_is_not_breach():
    result = evaluate_canary_upgrade(_m(error_rate=0.01), _m(error_rate=0.02))
    assert result["decision"] == "proceed"


def test_custom_max_error_delta():
    result = evaluate_canary_upgrade(_m(error_rate=0.01), _m(error_rate=0.02),
                                     max_error_delta=0.005)
    assert result["decision"] == "rollback"


def test_latency_ratio_over_limit_holds():
    result = evaluate_canary_upgrade(_m(p95=100), _m(p95=130))
    assert result["decision"] == "hold"
    assert result["checks"]["p95_latency_ms"]["ratio"] == pytest.approx(1.3)


def test_latency_ratio_at_limit_proceeds():
    result = evaluate_canary_upgrade(_m(p95=100), _m(p95=125))
    assert result["decision"] == "proceed"


def test_custom_max_latency_ratio():
    result = evaluate_canary_upgrade(_m(p95=100), _m(p95=110), max_latency_ratio=1.05)
    assert result["decision"] == "hold"


def test_zero_baseline_latency_with_canary_latency_holds():
    result = evaluate_canary_upgrade(_m(p95=0), _m(p95=10))
    assert result["decision"] == "hold"
    assert result["checks"]["p95_latency_ms"]["ratio"] is None


def test_zero_baseline_and_zero_canary_latency_proceeds():
    result = evaluate_canary_upgrade(_m(p95=0), _m(p95=0))
    assert result["decision"] == "proceed"
    assert result["checks"]["p95_latency_ms"]["ratio"] == 1.0


def test_missed_blocks_increase_holds():
    result = evaluate_canary_upgrade(_m(missed=0), _m(missed=2))
    assert result["decision"] == "hold"
    assert "missed_blocks increased by 2" in result["reasons"]


def test_peer_count_drop_holds():
    result = evaluate_canary_upgrade(_m(peers=50), _m(peers=45))
    assert result["decision"] == "hold"
    assert "peer_count decreased by 5" in result["reasons"]


def test_rollback_takes_precedence_over_hold():
    result = evaluate_canary_upgrade(_m(error_rate=0.0, p95=100, missed=0, peers=50),
                                     _m(error_rate=0.5, p95=300, missed=4, peers=10))
    assert result["decision"] == "rollback"
    assert len(result["reasons"]) == 4
    assert result["reasons"] == sorted(result["reasons"])


def test_deterministic_output():
    a = evaluate_canary_upgrade(_m(p95=100), _m(p95=140, missed=1))
    b = evaluate_canary_upgrade(_m(p95=100), _m(p95=140, missed=1))
    assert a == b


def test_missing_key_raises():
    bad = _m()
    del bad["peer_count"]
    with pytest.raises(ValueError, match="peer_count"):
        evaluate_canary_upgrade(_m(), bad)


def test_non_mapping_raises():
    with pytest.raises(TypeError):
        evaluate_canary_upgrade([1, 2], _m())


def test_negative_value_raises():
    with pytest.raises(ValueError):
        evaluate_canary_upgrade(_m(), _m(missed=-1))


def test_non_numeric_raises():
    with pytest.raises(TypeError):
        evaluate_canary_upgrade(_m(), _m(p95="fast"))


def test_bool_rejected():
    with pytest.raises(TypeError):
        evaluate_canary_upgrade(_m(), _m(peers=True))


def test_nan_rejected():
    with pytest.raises(ValueError):
        evaluate_canary_upgrade(_m(), _m(p95=float("nan")))


def test_error_rate_out_of_range_rejected():
    with pytest.raises(ValueError):
        evaluate_canary_upgrade(_m(), _m(error_rate=1.5))


def test_negative_limits_rejected():
    with pytest.raises(ValueError):
        evaluate_canary_upgrade(_m(), _m(), max_error_delta=-0.1)
    with pytest.raises(ValueError):
        evaluate_canary_upgrade(_m(), _m(), max_latency_ratio=0)


def test_inputs_not_mutated():
    base, canary = _m(), _m(missed=1)
    evaluate_canary_upgrade(base, canary)
    assert base == _m()
    assert canary == _m(missed=1)
