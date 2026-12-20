from decimal import Decimal, localcontext

import pytest

from subnet_upgrade_radar.subnet_churn_velocity_tracker import (
    TREND_DOWN,
    TREND_FLAT,
    TREND_UP,
    VELOCITY_QUANTUM,
    ChurnVelocity,
    trackSubnetChurnVelocity,
    track_subnet_churn_velocity,
)


def snap(netuid, epoch, registrations, deregistrations):
    return {
        "netuid": netuid,
        "epoch": epoch,
        "registrations": registrations,
        "deregistrations": deregistrations,
    }


FALLING = [snap(1, 10, 2, 1), snap(1, 12, 3, 1), snap(1, 15, 1, 2)]
RISING = [snap(2, 0, 1, 0), snap(2, 1, 2, 1), snap(2, 2, 4, 1)]


def test_falling_velocity_divides_churn_by_epoch_span():
    (result,) = trackSubnetChurnVelocity(FALLING)
    assert result == ChurnVelocity(
        netuid=1,
        epochs=(10, 12, 15),
        velocities=(Decimal("3.000000"), Decimal("2.000000"), Decimal("1.000000")),
        registrations=6,
        deregistrations=4,
        mean_velocity=Decimal("2.000000"),
        slope=Decimal("-0.394737"),
        trend=TREND_DOWN,
    )


def test_rising_velocity_trends_up():
    (result,) = trackSubnetChurnVelocity(RISING)
    assert result.velocities == (Decimal("1.000000"), Decimal("3.000000"), Decimal("5.000000"))
    assert result.slope == Decimal("2.000000")
    assert result.mean_velocity == Decimal("3.000000")
    assert result.trend == TREND_UP


def test_constant_velocity_is_flat():
    (result,) = trackSubnetChurnVelocity([snap(4, 5, 2, 2), snap(4, 7, 4, 4)])
    assert result.velocities == (Decimal("4.000000"), Decimal("4.000000"))
    assert result.slope == Decimal("0.000000")
    assert result.trend == TREND_FLAT


def test_subnets_are_grouped_and_sorted_by_netuid_regardless_of_input_order():
    snapshots = list(reversed(RISING + FALLING))
    results = trackSubnetChurnVelocity(snapshots)
    assert [result.netuid for result in results] == [1, 2]
    assert results[0].epochs == (10, 12, 15)
    assert results == trackSubnetChurnVelocity(FALLING + RISING)


def test_velocities_are_quantized_half_to_even():
    (result,) = trackSubnetChurnVelocity([snap(0, 0, 0, 0), snap(0, 3, 1, 0), snap(0, 6, 2, 0)])
    assert result.velocities == (Decimal("0.000000"), Decimal("0.333333"), Decimal("0.666667"))
    assert all(v.as_tuple().exponent == VELOCITY_QUANTUM.as_tuple().exponent for v in result.velocities)


def test_caller_decimal_context_does_not_change_results():
    expected = trackSubnetChurnVelocity(FALLING)
    with localcontext() as ctx:
        ctx.prec = 2
        assert trackSubnetChurnVelocity(FALLING) == expected


def test_single_snapshot_covers_one_epoch_and_is_flat():
    (result,) = trackSubnetChurnVelocity([snap(9, 100, 3, 4)])
    assert result.epochs == (100,)
    assert result.velocities == (Decimal("7.000000"),)
    assert result.mean_velocity == Decimal("7.000000")
    assert result.slope == Decimal("0.000000")
    assert result.trend == TREND_FLAT


def test_zero_churn_is_flat_zero():
    (result,) = trackSubnetChurnVelocity([snap(1, 0, 0, 0), snap(1, 4, 0, 0)])
    assert result.velocities == (Decimal("0.000000"), Decimal("0.000000"))
    assert result.trend == TREND_FLAT


def test_empty_input_yields_empty_tuple():
    assert trackSubnetChurnVelocity([]) == ()
    assert trackSubnetChurnVelocity(iter(())) == ()


def test_velocity_by_epoch_and_to_dict():
    (result,) = trackSubnetChurnVelocity(FALLING)
    assert result.velocity_by_epoch == {
        10: Decimal("3.000000"),
        12: Decimal("2.000000"),
        15: Decimal("1.000000"),
    }
    assert result.to_dict() == {
        "netuid": 1,
        "epochs": [10, 12, 15],
        "velocities": ["3.000000", "2.000000", "1.000000"],
        "registrations": 6,
        "deregistrations": 4,
        "mean_velocity": "2.000000",
        "slope": "-0.394737",
        "trend": "down",
    }


def test_input_is_not_mutated_and_results_are_deterministic():
    snapshots = [dict(s) for s in FALLING]
    first = trackSubnetChurnVelocity(snapshots)
    assert snapshots == FALLING
    assert trackSubnetChurnVelocity(snapshots) == first


def test_snake_case_alias():
    assert track_subnet_churn_velocity is trackSubnetChurnVelocity


def test_duplicate_netuid_epoch_is_rejected():
    with pytest.raises(ValueError, match="more than once"):
        trackSubnetChurnVelocity([snap(1, 5, 1, 0), snap(1, 5, 0, 1)])


def test_same_epoch_on_different_subnets_is_allowed():
    results = trackSubnetChurnVelocity([snap(1, 5, 1, 0), snap(2, 5, 0, 1)])
    assert [r.netuid for r in results] == [1, 2]


@pytest.mark.parametrize("field", ["netuid", "epoch", "registrations", "deregistrations"])
def test_missing_field_is_rejected(field):
    snapshot = snap(1, 1, 1, 1)
    del snapshot[field]
    with pytest.raises(ValueError, match=field):
        trackSubnetChurnVelocity([snapshot])


@pytest.mark.parametrize("field", ["netuid", "epoch", "registrations", "deregistrations"])
def test_negative_field_is_rejected(field):
    snapshot = snap(1, 1, 1, 1)
    snapshot[field] = -1
    with pytest.raises(ValueError, match="non-negative"):
        trackSubnetChurnVelocity([snapshot])


@pytest.mark.parametrize("value", [True, 1.0, "1", None])
def test_non_integer_field_is_rejected(value):
    snapshot = snap(1, 1, 1, 1)
    snapshot["registrations"] = value
    with pytest.raises(TypeError, match="registrations"):
        trackSubnetChurnVelocity([snapshot])


@pytest.mark.parametrize("snapshots", [None, 5, "abc", {"netuid": 1}])
def test_non_iterable_snapshots_are_rejected(snapshots):
    with pytest.raises(TypeError):
        trackSubnetChurnVelocity(snapshots)


def test_non_mapping_snapshot_is_rejected():
    with pytest.raises(TypeError, match="snapshot 1"):
        trackSubnetChurnVelocity([snap(1, 1, 1, 1), (1, 2, 3, 4)])
