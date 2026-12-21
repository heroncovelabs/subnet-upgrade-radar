import pytest

from subnet_upgrade_radar.pool_liquidity_tax_calculator import (
    calculate_emission_split,
    compute_liquidity_tax,
    reconcile,
    render_report,
    split_net_emission,
)


def test_tax_basic_and_rounding():
    assert compute_liquidity_tax(1000, 250) == 25
    assert compute_liquidity_tax(999, 250) == 24
    assert compute_liquidity_tax(1000, 0) == 0
    assert compute_liquidity_tax(1000, 10000) == 1000


@pytest.mark.parametrize("gross,bps", [(-1, 1), (1, -1), (1, 10001)])
def test_tax_invalid_values(gross, bps):
    with pytest.raises(ValueError):
        compute_liquidity_tax(gross, bps)


@pytest.mark.parametrize("gross,bps", [(True, 1), (1.5, 1), (1, "1"), (None, 1)])
def test_tax_invalid_types(gross, bps):
    with pytest.raises(TypeError):
        compute_liquidity_tax(gross, bps)


def test_split_largest_remainder_deterministic():
    out = split_net_emission(10, {"a": 1, "b": 1, "c": 1})
    assert out == {"a": 4, "b": 3, "c": 3}
    assert sum(out.values()) == 10


def test_split_proportional():
    assert split_net_emission(100, {"a": 3, "b": 1}) == {"a": 75, "b": 25}


def test_split_zero_weights():
    assert split_net_emission(0, {"a": 0}) == {"a": 0}
    assert split_net_emission(0, {}) == {}
    with pytest.raises(ValueError):
        split_net_emission(5, {"a": 0})
    with pytest.raises(ValueError):
        split_net_emission(5, {})


def test_split_invalid_inputs():
    with pytest.raises(TypeError):
        split_net_emission(5, [1, 2])
    with pytest.raises(ValueError):
        split_net_emission(5, {"": 1})
    with pytest.raises(ValueError):
        split_net_emission(5, {"a": -1})
    with pytest.raises(TypeError):
        split_net_emission(5, {"a": 1.0})


def test_full_split_reconciles():
    result = calculate_emission_split(1_000_003, 333, {"a": 5, "b": 3, "c": 2})
    assert result.tax_rao == 33_300
    assert result.net_rao == 966_703
    assert result.is_reconciled
    assert result.distributed_rao == result.net_rao
    assert reconcile(result.gross_rao, result.tax_rao, dict(result.distributions)) == 0


def test_reconcile_detects_mismatch():
    assert reconcile(100, 10, {"a": 80}) == 10
    assert reconcile(100, 10, {"a": 95}) == -5
    with pytest.raises(TypeError):
        reconcile(100, 10, [1])


def test_report_is_deterministic():
    split = calculate_emission_split(100, 1000, {"a": 1, "b": 1})
    text = render_report(split)
    assert text == render_report(split)
    assert text.splitlines()[0] == "Graded pool liquidity tax report"
    assert "reconciled: yes" in text
    assert text.endswith("The Ormas team")
