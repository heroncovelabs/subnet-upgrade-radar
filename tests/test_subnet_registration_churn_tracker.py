import json
from decimal import Decimal, localcontext

import pytest

from subnet_upgrade_radar.subnet_registration_churn_tracker import (
    RATE_QUANTUM,
    RegistrationChurnReport,
    SubnetChurn,
    trackSubnetRegistrationChurn,
    track_subnet_registration_churn,
)


SNAPSHOTS = [
    {1: ["hk-a", "hk-b", "hk-c"], 3: ["hk-x"]},
    {1: ["hk-a", "hk-b", "hk-d"], 3: ["hk-x", "hk-y"]},
    {1: ["hk-a", "hk-d"], 3: ["hk-x", "hk-y"], 7: ["hk-n"]},
]


def test_snake_case_alias_is_the_same_function():
    assert track_subnet_registration_churn is trackSubnetRegistrationChurn


def test_happy_path_reports_per_subnet_churn_and_net_change():
    report = trackSubnetRegistrationChurn(SNAPSHOTS)

    assert isinstance(report, RegistrationChurnReport)
    assert report.snapshot_count == 3
    assert report.transition_count == 2
    assert [entry.netuid for entry in report.subnets] == [1, 3, 7]

    # Subnet 1: +d -c, then -b.  Exposure: |{a,b,c,d}| + |{a,b,d}| = 7.
    assert report.subnet(1) == SubnetChurn(
        netuid=1,
        initial_count=3,
        final_count=2,
        registrations=1,
        deregistrations=2,
        net_change=-1,
        churn_rate=Decimal("0.428571"),
    )
    # Subnet 3: +y, then unchanged.  Exposure: 2 + 2 = 4.
    assert report.subnet(3) == SubnetChurn(
        netuid=3,
        initial_count=1,
        final_count=2,
        registrations=1,
        deregistrations=0,
        net_change=1,
        churn_rate=Decimal("0.250000"),
    )
    # Subnet 7 appears in the last snapshot only.  Exposure: 0 + 1 = 1.
    assert report.subnet(7) == SubnetChurn(
        netuid=7,
        initial_count=0,
        final_count=1,
        registrations=1,
        deregistrations=0,
        net_change=1,
        churn_rate=Decimal("1.000000"),
    )

    assert report.total_registrations == 3
    assert report.total_deregistrations == 2
    assert report.net_change == 1
    # Combined: 5 events over 7 + 4 + 1 = 12 exposure.
    assert report.churn_rate == Decimal("0.416667")
    assert report.net_changes == {1: -1, 3: 1, 7: 1}
    assert report.churn_rates == {
        1: Decimal("0.428571"),
        3: Decimal("0.250000"),
        7: Decimal("1.000000"),
    }


def test_net_change_equals_registrations_minus_deregistrations():
    report = trackSubnetRegistrationChurn(SNAPSHOTS)
    for entry in report.subnets:
        assert entry.net_change == entry.registrations - entry.deregistrations
        assert entry.net_change == entry.final_count - entry.initial_count


def test_unchanged_membership_has_zero_churn():
    snapshot = {2: ["hk-a", "hk-b"]}
    report = trackSubnetRegistrationChurn([snapshot, snapshot, snapshot])

    entry = report.subnet(2)
    assert entry.registrations == 0
    assert entry.deregistrations == 0
    assert entry.net_change == 0
    assert entry.churn_rate == Decimal("0")
    assert report.churn_rate == Decimal("0")


def test_full_replacement_has_churn_rate_one():
    report = trackSubnetRegistrationChurn([{4: ["hk-a"]}, {4: ["hk-b"]}, {4: ["hk-c"]}])

    entry = report.subnet(4)
    assert entry.registrations == 2
    assert entry.deregistrations == 2
    assert entry.net_change == 0
    assert entry.churn_rate == Decimal("1")


def test_reregistration_after_gap_counts_both_events():
    report = trackSubnetRegistrationChurn([{1: ["hk-a"]}, {1: []}, {1: ["hk-a"]}])

    entry = report.subnet(1)
    assert entry.deregistrations == 1
    assert entry.registrations == 1
    assert entry.net_change == 0


def test_subnet_missing_from_snapshot_counts_as_deregistered():
    report = trackSubnetRegistrationChurn([{5: ["hk-a", "hk-b"]}, {}])

    entry = report.subnet(5)
    assert entry.initial_count == 2
    assert entry.final_count == 0
    assert entry.deregistrations == 2
    assert entry.net_change == -2
    assert entry.churn_rate == Decimal("1")


def test_empty_input_produces_empty_report():
    report = trackSubnetRegistrationChurn([])

    assert report.snapshot_count == 0
    assert report.transition_count == 0
    assert report.subnets == ()
    assert report.total_registrations == 0
    assert report.total_deregistrations == 0
    assert report.net_change == 0
    assert report.churn_rate == Decimal("0")
    assert report.subnet(1) is None


def test_single_snapshot_has_no_transitions():
    report = trackSubnetRegistrationChurn([{1: ["hk-a", "hk-b"]}])

    entry = report.subnet(1)
    assert report.transition_count == 0
    assert entry.initial_count == entry.final_count == 2
    assert entry.registrations == entry.deregistrations == entry.net_change == 0
    assert entry.churn_rate == Decimal("0")


def test_empty_subnet_throughout_has_zero_rate():
    report = trackSubnetRegistrationChurn([{9: []}, {9: []}])
    assert report.subnet(9).churn_rate == Decimal("0")


def test_envelope_digit_string_netuids_and_whitespace_are_normalized():
    report = trackSubnetRegistrationChurn(
        [
            {"block": 100, "subnets": {"1": [" hk-a ", "hk-b"]}},
            {"block": 200, "subnets": {1: ("hk-a", "hk-c")}},
        ]
    )

    assert [entry.netuid for entry in report.subnets] == [1]
    entry = report.subnet(1)
    assert entry.registrations == 1
    assert entry.deregistrations == 1


def test_accepts_generators_and_sets():
    report = trackSubnetRegistrationChurn(
        snapshot for snapshot in [{1: {"hk-a"}}, {1: frozenset({"hk-a", "hk-b"})}]
    )
    assert report.subnet(1).registrations == 1


def test_report_is_deterministic_regardless_of_key_and_hotkey_order():
    first = trackSubnetRegistrationChurn(SNAPSHOTS)
    reordered = [
        {netuid: list(reversed(hotkeys)) for netuid, hotkeys in reversed(list(snapshot.items()))}
        for snapshot in SNAPSHOTS
    ]
    second = trackSubnetRegistrationChurn(reordered)

    assert first == second
    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(second.to_dict(), sort_keys=True)


def test_snapshot_order_is_the_timeline():
    forward = trackSubnetRegistrationChurn([{1: ["hk-a"]}, {1: ["hk-a", "hk-b"]}])
    backward = trackSubnetRegistrationChurn([{1: ["hk-a", "hk-b"]}, {1: ["hk-a"]}])

    assert forward.subnet(1).net_change == 1
    assert backward.subnet(1).net_change == -1


def test_caller_decimal_context_does_not_change_rates():
    expected = trackSubnetRegistrationChurn(SNAPSHOTS)
    with localcontext() as context:
        context.prec = 2
        assert trackSubnetRegistrationChurn(SNAPSHOTS) == expected


def test_rates_are_quantized_to_rate_quantum():
    report = trackSubnetRegistrationChurn(SNAPSHOTS)
    assert RATE_QUANTUM == Decimal("0.000001")
    for rate in [report.churn_rate, *report.churn_rates.values()]:
        assert rate.as_tuple().exponent == RATE_QUANTUM.as_tuple().exponent


def test_to_dict_is_json_serializable():
    payload = trackSubnetRegistrationChurn(SNAPSHOTS).to_dict()

    assert json.loads(json.dumps(payload)) == payload
    assert payload["churn_rate"] == "0.416667"
    assert payload["subnets"][0] == {
        "netuid": 1,
        "initial_count": 3,
        "final_count": 2,
        "registrations": 1,
        "deregistrations": 2,
        "net_change": -1,
        "churn_rate": "0.428571",
    }


@pytest.mark.parametrize("snapshots", ["abc", b"abc", {1: ["hk-a"]}, 42, None])
def test_rejects_non_sequence_snapshots(snapshots):
    with pytest.raises(TypeError):
        trackSubnetRegistrationChurn(snapshots)


@pytest.mark.parametrize(
    "snapshot",
    [
        ["hk-a"],
        {"subnets": ["hk-a"]},
        {True: ["hk-a"]},
        {1.5: ["hk-a"]},
        {"abc": ["hk-a"]},
        {1: "hk-a"},
        {1: {"hk-a": 1}},
        {1: 7},
        {1: [7]},
    ],
)
def test_rejects_malformed_snapshots_with_type_error(snapshot):
    with pytest.raises(TypeError):
        trackSubnetRegistrationChurn([snapshot])


@pytest.mark.parametrize(
    "snapshot",
    [
        {-1: ["hk-a"]},
        {1: ["hk-a", " hk-a"]},
        {1: ["  "]},
        {1: ["hk-a"], "1": ["hk-b"]},
    ],
)
def test_rejects_invalid_values_with_value_error(snapshot):
    with pytest.raises(ValueError):
        trackSubnetRegistrationChurn([snapshot])
