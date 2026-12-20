import math

import pytest

from subnet_upgrade_radar.cross_subnet_uptime_comparator import (
    UptimeComparison,
    compare_cross_subnet_uptime,
    compareCrossSubnetUptime,
)


def records(netuid, uptimes):
    return [{"netuid": netuid, "hotkey": f"hk{i}", "uptime": u} for i, u in enumerate(uptimes)]


def test_single_subnet_summary():
    [result] = compareCrossSubnetUptime(records(1, [0.9, 1.0, 0.8]))
    assert result == UptimeComparison(
        rank=1,
        netuid=1,
        validator_count=3,
        mean_uptime=0.9,
        median_uptime=0.9,
        min_uptime=0.8,
        max_uptime=1.0,
        delta_from_network=0.0,
    )


def test_ranks_subnets_by_mean_and_reports_network_delta():
    data = records(1, [0.5, 0.7]) + records(2, [1.0, 0.9]) + records(3, [0.8])
    results = compareCrossSubnetUptime(data)
    assert [(r.rank, r.netuid) for r in results] == [(1, 2), (2, 3), (3, 1)]
    # Network mean over all five records is 0.78.
    assert [r.delta_from_network for r in results] == [0.17, 0.02, -0.18]
    assert results[0].mean_uptime == 0.95
    assert results[2].median_uptime == 0.6


def test_even_count_median_is_midpoint():
    [result] = compareCrossSubnetUptime(records(4, [0.2, 0.4, 0.6, 1.0]))
    assert result.median_uptime == 0.5
    assert result.mean_uptime == 0.55


def test_ties_break_on_median_then_min_then_netuid():
    data = (
        records(10, [0.6, 0.6, 0.9])  # mean 0.7, median 0.6
        + records(11, [0.5, 0.7, 0.9])  # mean 0.7, median 0.7, min 0.5
        + records(12, [0.6, 0.7, 0.8])  # mean 0.7, median 0.7, min 0.6
        + records(8, [0.6, 0.7, 0.8])  # identical to 12, lower netuid
    )
    results = compareCrossSubnetUptime(data)
    assert [r.netuid for r in results] == [8, 12, 11, 10]
    assert [r.rank for r in results] == [1, 2, 3, 4]


def test_result_is_independent_of_record_order():
    data = records(1, [0.91, 0.33, 0.7]) + records(2, [0.1, 0.99]) + records(5, [0.42])
    expected = compareCrossSubnetUptime(data)
    assert compareCrossSubnetUptime(list(reversed(data))) == expected
    assert compareCrossSubnetUptime(data[1::2] + data[::2]) == expected


def test_metrics_are_rounded_to_six_decimals():
    [result] = compareCrossSubnetUptime(records(1, [1, 0, 0]))
    assert result.mean_uptime == 0.333333
    assert isinstance(result.max_uptime, float)


def test_zero_uptime_subnet_and_no_negative_zero():
    data = records(1, [0, 0]) + records(2, [0])
    results = compareCrossSubnetUptime(data)
    assert [r.netuid for r in results] == [1, 2]
    for r in results:
        assert r.mean_uptime == 0.0
        assert math.copysign(1.0, r.delta_from_network) == 1.0


def test_empty_input_returns_empty_list():
    assert compareCrossSubnetUptime([]) == []
    assert compareCrossSubnetUptime(iter(())) == []


def test_accepts_generator_and_strips_hotkeys():
    gen = ({"netuid": 3, "hotkey": f" hk{i} ", "uptime": 1} for i in range(2))
    [result] = compareCrossSubnetUptime(gen)
    assert result.validator_count == 2
    assert result.mean_uptime == 1.0


def test_snake_case_alias():
    assert compare_cross_subnet_uptime is compareCrossSubnetUptime


def test_duplicate_validator_on_same_subnet_rejected():
    data = records(1, [0.9]) + [{"netuid": 1, "hotkey": " hk0", "uptime": 0.8}]
    with pytest.raises(ValueError, match="duplicate validator hk0 on subnet 1"):
        compareCrossSubnetUptime(data)


def test_same_hotkey_on_different_subnets_allowed():
    results = compareCrossSubnetUptime(records(1, [0.9]) + records(2, [0.8]))
    assert [r.netuid for r in results] == [1, 2]


@pytest.mark.parametrize(
    "record, error",
    [
        ("not a mapping", TypeError),
        ({"hotkey": "hk", "uptime": 0.5}, ValueError),
        ({"netuid": 1, "uptime": 0.5}, ValueError),
        ({"netuid": 1, "hotkey": "hk"}, ValueError),
        ({"netuid": -1, "hotkey": "hk", "uptime": 0.5}, ValueError),
        ({"netuid": True, "hotkey": "hk", "uptime": 0.5}, ValueError),
        ({"netuid": 1.0, "hotkey": "hk", "uptime": 0.5}, ValueError),
        ({"netuid": 1, "hotkey": "", "uptime": 0.5}, ValueError),
        ({"netuid": 1, "hotkey": "   ", "uptime": 0.5}, ValueError),
        ({"netuid": 1, "hotkey": 7, "uptime": 0.5}, ValueError),
        ({"netuid": 1, "hotkey": "hk", "uptime": "0.5"}, TypeError),
        ({"netuid": 1, "hotkey": "hk", "uptime": True}, TypeError),
        ({"netuid": 1, "hotkey": "hk", "uptime": None}, TypeError),
        ({"netuid": 1, "hotkey": "hk", "uptime": -0.01}, ValueError),
        ({"netuid": 1, "hotkey": "hk", "uptime": 1.01}, ValueError),
        ({"netuid": 1, "hotkey": "hk", "uptime": math.nan}, ValueError),
        ({"netuid": 1, "hotkey": "hk", "uptime": math.inf}, ValueError),
    ],
)
def test_malformed_records_rejected(record, error):
    with pytest.raises(error):
        compareCrossSubnetUptime([record])


def test_boundary_uptimes_accepted():
    [result] = compareCrossSubnetUptime(records(0, [0, 1]))
    assert (result.min_uptime, result.max_uptime) == (0.0, 1.0)
