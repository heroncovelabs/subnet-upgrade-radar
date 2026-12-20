"""Tests for the per-hotkey stake delegation flow reporter."""

import json
import math
from dataclasses import FrozenInstanceError, fields
from decimal import Decimal
from types import MappingProxyType

import pytest

from subnet_upgrade_radar.stake_delegation_flow_reporter import (
    DIRECTION_INFLOW,
    DIRECTION_OUTFLOW,
    FLOW_DIRECTIONS,
    DelegationFlow,
    reportStakeDelegationFlows,
    report_stake_delegation_flows,
)


def transfer(hotkey, direction, amount, **extra):
    return {"hotkey": hotkey, "direction": direction, "amount": amount, **extra}


def test_public_constants_and_alias():
    assert DIRECTION_INFLOW == "inflow"
    assert DIRECTION_OUTFLOW == "outflow"
    assert FLOW_DIRECTIONS == ("inflow", "outflow")
    assert reportStakeDelegationFlows is report_stake_delegation_flows


def test_single_inflow():
    flows = reportStakeDelegationFlows([transfer("hk1", "inflow", 100)])
    assert flows == [
        DelegationFlow(
            hotkey="hk1",
            inflow=Decimal(100),
            outflow=Decimal(0),
            net_flow=Decimal(100),
            inflow_count=1,
            outflow_count=0,
            net_flow_count=1,
        )
    ]


def test_single_outflow_has_negative_net_flow():
    [flow] = reportStakeDelegationFlows([transfer("hk1", "outflow", 40)])
    assert flow.inflow == Decimal(0)
    assert flow.outflow == Decimal(40)
    assert flow.net_flow == Decimal(-40)
    assert (flow.inflow_count, flow.outflow_count, flow.net_flow_count) == (0, 1, -1)


def test_balances_inflows_and_outflows_per_hotkey():
    transfers = [
        transfer("hk1", "inflow", 30),
        transfer("hk1", "outflow", 10),
        transfer("hk1", "inflow", 5),
        transfer("hk1", "outflow", 2.5),
        transfer("hk2", "inflow", 1),
    ]
    flows = reportStakeDelegationFlows(transfers)
    assert [f.hotkey for f in flows] == ["hk1", "hk2"]
    assert flows[0] == DelegationFlow(
        hotkey="hk1",
        inflow=Decimal("35"),
        outflow=Decimal("12.5"),
        net_flow=Decimal("22.5"),
        inflow_count=2,
        outflow_count=2,
        net_flow_count=0,
    )
    assert flows[1].net_flow == Decimal(1)
    assert flows[1].net_flow_count == 1


def test_balanced_hotkey_has_zero_net_flow():
    [flow] = reportStakeDelegationFlows(
        [transfer("hk", "inflow", 8), transfer("hk", "outflow", 8)]
    )
    assert flow.net_flow == Decimal(0)
    assert flow.net_flow_count == 0
    assert flow.inflow_count == flow.outflow_count == 1


def test_decimal_string_terms_are_summed_exactly():
    transfers = [
        transfer("hk", "inflow", Decimal("0.1")),
        transfer("hk", "inflow", Decimal("0.2")),
        transfer("hk", "outflow", "0.3"),
    ]
    [flow] = reportStakeDelegationFlows(transfers)
    assert flow.inflow == Decimal("0.3")
    assert flow.outflow == Decimal("0.3")
    assert flow.net_flow == Decimal(0)
    assert str(flow.inflow) == "0.3"


def test_decimal_string_input_is_parsed():
    [flow] = reportStakeDelegationFlows(
        [transfer("hk", "inflow", " 12.50 "), transfer("hk", "outflow", "1.25")]
    )
    assert flow.inflow == Decimal("12.5")
    assert flow.outflow == Decimal("1.25")
    assert flow.net_flow == Decimal("11.25")


def test_integer_input_keeps_integer_values():
    [flow] = reportStakeDelegationFlows(
        [transfer("hk", "inflow", 3), transfer("hk", "inflow", 4)]
    )
    assert flow.inflow == 7
    assert isinstance(flow.inflow, Decimal)


def test_float_input_is_accepted():
    [flow] = reportStakeDelegationFlows(
        [transfer("hk", "inflow", 2.5), transfer("hk", "outflow", 0.5)]
    )
    assert flow.inflow == Decimal("2.5")
    assert flow.outflow == Decimal("0.5")
    assert flow.net_flow == Decimal("2.0")


def test_zero_amount_records_are_counted_but_add_nothing():
    transfers = [
        transfer("hk", "inflow", 0),
        transfer("hk", "outflow", "0.0"),
        transfer("hk", "inflow", 6),
    ]
    [flow] = reportStakeDelegationFlows(transfers)
    assert flow.inflow == Decimal(6)
    assert flow.outflow == Decimal(0)
    assert flow.net_flow == Decimal(6)
    assert (flow.inflow_count, flow.outflow_count, flow.net_flow_count) == (2, 1, 1)


def test_hotkey_with_only_zero_records_is_reported_as_zero_flow():
    [flow] = reportStakeDelegationFlows([transfer("quiet", "outflow", 0)])
    assert flow == DelegationFlow(
        hotkey="quiet",
        inflow=Decimal(0),
        outflow=Decimal(0),
        net_flow=Decimal(0),
        inflow_count=0,
        outflow_count=1,
        net_flow_count=-1,
    )


@pytest.mark.parametrize("direction", ["in", "IN", "inflow", " stake_in ", "Stake_Inflow"])
def test_inflow_aliases(direction):
    [flow] = reportStakeDelegationFlows([transfer("hk", direction, 1)])
    assert flow.inflow == Decimal(1)
    assert flow.inflow_count == 1


@pytest.mark.parametrize(
    "direction", ["out", "OUT", "outflow", "unstake", "stake_out", "Stake_Outflow", " Out "]
)
def test_outflow_aliases(direction):
    [flow] = reportStakeDelegationFlows([transfer("hk", direction, 1)])
    assert flow.outflow == Decimal(1)
    assert flow.outflow_count == 1


@pytest.mark.parametrize("key", ["direction", "kind", "type", "action"])
def test_direction_key_aliases(key):
    [flow] = reportStakeDelegationFlows([{"hotkey": "hk", key: "inflow", "amount": 4}])
    assert flow.inflow == Decimal(4)


@pytest.mark.parametrize("key", ["hotkey", "validator"])
def test_hotkey_key_aliases(key):
    [flow] = reportStakeDelegationFlows([{key: "hk", "direction": "inflow", "amount": 4}])
    assert flow.hotkey == "hk"


@pytest.mark.parametrize("key", ["amount", "stake"])
def test_amount_key_aliases(key):
    [flow] = reportStakeDelegationFlows([{"hotkey": "hk", "direction": "inflow", key: 4}])
    assert flow.inflow == Decimal(4)


def test_hotkeys_are_stripped_and_merged():
    transfers = [
        transfer(" hk1 ", "inflow", 1),
        transfer("hk1", "inflow", 2),
        transfer("\thk1\n", "outflow", 1),
    ]
    flows = reportStakeDelegationFlows(transfers)
    assert len(flows) == 1
    assert flows[0].hotkey == "hk1"
    assert flows[0].inflow == Decimal(3)
    assert flows[0].outflow == Decimal(1)


def test_optional_context_fields_are_validated_and_ignored():
    transfers = [
        transfer("hk1", "inflow", 5, netuid=1, block=100, coldkey="5C", tx="0xabc"),
        transfer("hk1", "outflow", 2, netuid=None, block=None, coldkey=None),
    ]
    [flow] = reportStakeDelegationFlows(transfers)
    assert flow.inflow == Decimal(5)
    assert flow.outflow == Decimal(2)


def test_subnets_roll_up_into_one_flow_per_hotkey():
    transfers = [
        transfer("hk", "inflow", 5, netuid=1),
        transfer("hk", "inflow", 7, netuid=3),
        transfer("hk", "outflow", 2, netuid=1),
    ]
    [flow] = reportStakeDelegationFlows(transfers)
    assert flow.inflow == Decimal(12)
    assert flow.outflow == Decimal(2)
    assert flow.net_flow == Decimal(10)


def test_empty_transfers_yield_empty_report():
    assert reportStakeDelegationFlows([]) == []
    assert reportStakeDelegationFlows(iter(())) == []


def test_accepts_any_iterable_including_generators():
    def gen():
        yield transfer("hk", "inflow", 1)
        yield transfer("hk", "outflow", 3)

    [flow] = reportStakeDelegationFlows(gen())
    assert flow.net_flow == Decimal(-2)


def test_output_is_sorted_by_hotkey_regardless_of_input_order():
    records = [
        transfer("zeta", "inflow", 1),
        transfer("alpha", "inflow", 2),
        transfer("mid", "outflow", 3),
        transfer("beta", "inflow", 4),
    ]
    forward = reportStakeDelegationFlows(records)
    backward = reportStakeDelegationFlows(list(reversed(records)))
    assert [f.hotkey for f in forward] == ["alpha", "beta", "mid", "zeta"]
    assert forward == backward


def test_input_records_are_not_mutated():
    records = [
        transfer(" hk ", " inflow ", " 1.0 ", netuid=2),
        {"validator": "hk2", "kind": "stake_out", "stake": 3},
    ]
    snapshot = [dict(r) for r in records]
    reportStakeDelegationFlows(records)
    assert records == snapshot


def test_report_is_deterministic_across_repeated_calls():
    records = [transfer("hk", "inflow", "0.1"), transfer("hk", "outflow", "0.05")]
    first = reportStakeDelegationFlows(records)
    second = reportStakeDelegationFlows(records)
    assert first == second
    assert [tuple(f.__dict__.values()) for f in first] == [
        tuple(f.__dict__.values()) for f in second
    ]


def test_dataclass_is_frozen_and_has_expected_fields():
    flow = DelegationFlow("hk", Decimal(1), Decimal(0), Decimal(1), 1, 0, 1)
    with pytest.raises(FrozenInstanceError):
        flow.inflow = Decimal(5)  # type: ignore[misc]
    assert [f.name for f in fields(DelegationFlow)] == [
        "hotkey",
        "inflow",
        "outflow",
        "net_flow",
        "inflow_count",
        "outflow_count",
        "net_flow_count",
    ]


def test_delegation_flow_instances_can_be_folded_back_in():
    flows = reportStakeDelegationFlows(
        [
            transfer("hk1", "inflow", "0.1"),
            transfer("hk1", "inflow", "0.2"),
            transfer("hk1", "outflow", "0.15"),
            transfer("hk2", "outflow", 4),
        ]
    )
    assert reportStakeDelegationFlows(flows) == flows


def test_delegation_flow_instance_with_implicit_counts():
    flow = DelegationFlow("hk", Decimal("2.5"), Decimal("1.0"), Decimal("1.5"), 0, 0, 0)
    assert reportStakeDelegationFlows([flow, transfer("hk", "inflow", "0.5")]) == [
        DelegationFlow("hk", Decimal("3.0"), Decimal("1.0"), Decimal("2.0"), 2, 1, 1)
    ]


def test_delegation_flow_instance_from_json_round_trip():
    original = reportStakeDelegationFlows(
        [transfer("hk", "inflow", "1.25"), transfer("hk", "outflow", "0.25")]
    )
    payload = [
        {
            "hotkey": f.hotkey,
            "inflow": str(f.inflow),
            "outflow": str(f.outflow),
            "net_flow": str(f.net_flow),
            "inflow_count": f.inflow_count,
            "outflow_count": f.outflow_count,
            "net_flow_count": f.net_flow_count,
        }
        for f in original
    ]
    assert reportStakeDelegationFlows(json.loads(json.dumps(payload))) == original


def test_delegation_flow_with_inconsistent_totals_is_rejected():
    bad_net = DelegationFlow("hk", Decimal(2), Decimal(1), Decimal(5), 1, 1, 0)
    with pytest.raises(ValueError):
        reportStakeDelegationFlows([bad_net])
    bad_count = DelegationFlow("hk", Decimal(2), Decimal(1), Decimal(1), 2, 1, 0)
    with pytest.raises(ValueError):
        reportStakeDelegationFlows([bad_count])


@pytest.mark.parametrize("bad", ["not a transfer", b"bytes", {"hotkey": "hk"}, 42, None])
def test_non_iterable_transfer_collections_rejected(bad):
    with pytest.raises(TypeError):
        reportStakeDelegationFlows(bad)


@pytest.mark.parametrize("bad_record", [None, 3, "transfer", ["hotkey", "inflow", 1]])
def test_non_mapping_records_rejected(bad_record):
    with pytest.raises(TypeError):
        reportStakeDelegationFlows([bad_record])


@pytest.mark.parametrize(
    "record",
    [
        {"direction": "inflow", "amount": 1},
        {"hotkey": "hk", "amount": 1},
        {"hotkey": "hk", "direction": "inflow"},
        {},
    ],
)
def test_missing_required_fields_rejected(record):
    with pytest.raises(ValueError):
        reportStakeDelegationFlows([record])


@pytest.mark.parametrize("hotkey", ["", "   ", "\t\n"])
def test_blank_hotkey_rejected(hotkey):
    with pytest.raises(ValueError):
        reportStakeDelegationFlows([transfer(hotkey, "inflow", 1)])


@pytest.mark.parametrize("hotkey", [None, 5, 1.5, b"hk"])
def test_non_string_hotkey_rejected(hotkey):
    with pytest.raises(TypeError):
        reportStakeDelegationFlows([transfer(hotkey, "inflow", 1)])


@pytest.mark.parametrize("direction", ["sideways", "", "stake_", "in_outflow"])
def test_unknown_direction_rejected(direction):
    with pytest.raises(ValueError):
        reportStakeDelegationFlows([transfer("hk", direction, 1)])


@pytest.mark.parametrize("direction", [None, 1, b"inflow"])
def test_non_string_direction_rejected(direction):
    with pytest.raises(TypeError):
        reportStakeDelegationFlows([transfer("hk", direction, 1)])


@pytest.mark.parametrize(
    "amount", [-1, "-0.01", Decimal("-5"), "-", "abc", "", "NaN", "Infinity", math.nan, math.inf, -math.inf]
)
def test_invalid_amount_rejected(amount):
    with pytest.raises(ValueError):
        reportStakeDelegationFlows([transfer("hk", "inflow", amount)])


@pytest.mark.parametrize("amount", [None, True, False, [1], {"value": 1}, object()])
def test_non_numeric_amount_rejected(amount):
    with pytest.raises(TypeError):
        reportStakeDelegationFlows([transfer("hk", "inflow", amount)])


@pytest.mark.parametrize(
    "extra",
    [
        {"netuid": -1},
        {"netuid": "1"},
        {"netuid": True},
        {"block": -5},
        {"block": 1.5},
        {"block": "100"},
        {"coldkey": ""},
        {"coldkey": "  "},
    ],
)
def test_invalid_optional_fields_rejected(extra):
    with pytest.raises(ValueError):
        reportStakeDelegationFlows([transfer("hk", "inflow", 1, **extra)])


@pytest.mark.parametrize("coldkey", [1, [1], b"5C"])
def test_non_string_coldkey_rejected(coldkey):
    with pytest.raises(TypeError):
        reportStakeDelegationFlows([transfer("hk", "inflow", 1, coldkey=coldkey)])


def test_flow_mapping_requires_both_totals():
    with pytest.raises(ValueError):
        reportStakeDelegationFlows([{"hotkey": "hk", "inflow": "1"}])


def test_flow_mapping_counts_default_to_zero():
    flows = reportStakeDelegationFlows([{"hotkey": "hk", "inflow": "4", "outflow": "1"}])
    assert flows == [
        DelegationFlow("hk", Decimal(4), Decimal(1), Decimal(3), 1, 1, 0)
    ]


def test_flow_mapping_rejects_inconsistent_summary_fields():
    with pytest.raises(ValueError):
        reportStakeDelegationFlows(
            [{"hotkey": "hk", "inflow": "4", "outflow": "1", "net_flow": "2"}]
        )
    with pytest.raises(ValueError):
        reportStakeDelegationFlows(
            [{"hotkey": "hk", "inflow": "4", "outflow": "1", "inflow_count": 2, "outflow_count": 1, "net_flow_count": 0}]
        )


def test_error_message_names_the_offending_record():
    with pytest.raises(ValueError, match="transfer 1"):
        reportStakeDelegationFlows(
            [transfer("hk", "inflow", 1), transfer("hk", "bogus", 1)]
        )


def test_validation_happens_before_any_partial_output():
    with pytest.raises(ValueError):
        reportStakeDelegationFlows(
            [transfer("hk", "inflow", 1), {"hotkey": "hk2", "direction": "inflow"}]
        )


def test_large_amounts_and_counts():
    transfers = [transfer("hk", "inflow", "1" + "0" * 30)] * 3
    transfers.append(transfer("hk", "outflow", "5" + "0" * 29))
    [flow] = reportStakeDelegationFlows(transfers)
    assert flow.inflow == Decimal("3" + "0" * 30)
    assert flow.outflow == Decimal("5" + "0" * 29)
    assert flow.net_flow == Decimal("25" + "0" * 29)
    assert flow.inflow_count == 3
    assert flow.outflow_count == 1


def test_tuple_records_rejected_because_records_must_be_mappings():
    with pytest.raises(TypeError):
        reportStakeDelegationFlows([("hk", "inflow", 1)])


def test_none_amount_in_otherwise_complete_record_rejected():
    with pytest.raises(TypeError):
        reportStakeDelegationFlows([{"hotkey": "hk", "direction": "inflow", "amount": None}])


def test_cross_check_totals_with_a_long_sequence():
    transfers = []
    for i in range(1, 21):
        transfers.append(transfer("hk", "inflow", i))
        transfers.append(transfer("hk", "outflow", i / 2))
    [flow] = reportStakeDelegationFlows(transfers)
    assert flow.inflow_count == 20
    assert flow.outflow_count == 20
    assert flow.net_flow_count == 0
    assert flow.inflow - flow.outflow == flow.net_flow
    assert flow.net_flow > 0


def test_mapping_records_need_not_be_dicts():
    records = MappingProxyType(
        {"hotkey": "hk", "direction": "inflow", "amount": Decimal("1.5")}
    )
    [flow] = reportStakeDelegationFlows([records])
    assert flow.inflow == Decimal("1.5")


def test_empty_flow_mapping_folds_to_nothing():
    assert reportStakeDelegationFlows(
        [{"hotkey": "hk", "inflow": 0, "outflow": 0, "inflow_count": 0, "outflow_count": 0}]
    ) == [
        DelegationFlow("hk", Decimal(0), Decimal(0), Decimal(0), 0, 0, 0)
    ]


def test_out_of_order_records_match_sorted_records():
    records = [
        transfer("b", "outflow", 2, netuid=4, block=20),
        transfer("a", "inflow", 5, netuid=2, block=10),
        transfer("b", "inflow", 7, netuid=2, block=30),
    ]
    assert reportStakeDelegationFlows(records) == reportStakeDelegationFlows(
        list(reversed(records))
    )


def test_numeric_hotkeys_are_rejected():
    with pytest.raises(TypeError):
        reportStakeDelegationFlows([transfer(123, "inflow", 1)])
