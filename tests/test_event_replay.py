import copy
import dataclasses

import pytest

from subnet_upgrade_radar.event_replay import EventIssue, replay_events_against_snapshot

SNAPSHOT = {
    "spec_version": 506,
    "pallets": {
        "Balances": {
            "calls": ["transfer_allow_death"],
            "storage": {},
            "events": {"Transfer": {"from": "AccountId", "to": "AccountId", "amount": "u128"}},
        },
        "SubtensorModule": {
            "calls": ["burned_register"],
            "storage": {"MinerEmissionFloor": "u64"},
            "events": {
                "WeightsSet": {"netuid": "u16", "uid": "u16"},
                "NeuronRegistered": {"netuid": "u16", "uid": "u16", "hotkey": "AccountId"},
                "EmissionWeightsSet": {"netuid": "Compact<u16>", "weights": "Vec<u64>", "memo": "Option<Bytes>"},
                "Paused": None,
            },
        },
        "Sudo": {"calls": [], "storage": {}},
    },
}


def _event(pallet, event_name, **fields):
    return {"pallet": pallet, "event_name": event_name, "fields": fields}


def _kinds(issues):
    return [(issue.index, issue.kind, issue.field) for issue in issues]


def test_matching_events_produce_no_issues():
    events = [
        _event("SubtensorModule", "WeightsSet", netuid=1, uid=7),
        _event("Balances", "Transfer", **{"from": "5Alice", "to": "5Bob", "amount": 2**100}),
        _event("SubtensorModule", "EmissionWeightsSet", netuid=3, weights=[1, 2**63], memo=None),
        _event("SubtensorModule", "EmissionWeightsSet", netuid=3, weights=(), memo="0xdead"),
        {"pallet": "SubtensorModule", "event_name": "Paused"},
        {"pallet": "SubtensorModule", "event_name": "Paused", "fields": None},
    ]
    assert replay_events_against_snapshot(events, SNAPSHOT) == []


def test_empty_events_and_empty_snapshot():
    assert replay_events_against_snapshot([], SNAPSHOT) == []
    assert replay_events_against_snapshot([], {}) == []
    issues = replay_events_against_snapshot([_event("Balances", "Transfer")], {})
    assert _kinds(issues) == [(0, "pallet_missing", None)]


def test_missing_pallet_and_removed_event():
    events = [
        _event("Commitments", "CommitmentSet", netuid=1),
        _event("SubtensorModule", "LegacyWeightsSet", netuid=1),
        _event("Sudo", "Sudid"),
    ]
    issues = replay_events_against_snapshot(events, SNAPSHOT)
    assert _kinds(issues) == [
        (0, "pallet_missing", None),
        (1, "event_removed", None),
        (2, "event_removed", None),
    ]
    assert issues[0] == EventIssue(
        index=0, kind="pallet_missing", pallet="Commitments", event_name="CommitmentSet",
        field=None, severity="breaking", detail="Pallet Commitments is not in the target runtime.",
    )
    assert issues[1].detail == "Event SubtensorModule.LegacyWeightsSet is not in the target runtime."


def test_single_swapped_field_is_reported_as_rename():
    issues = replay_events_against_snapshot(
        [_event("SubtensorModule", "WeightsSet", netuid=1, neuron_uid=7)], SNAPSHOT,
    )
    assert len(issues) == 1
    assert issues[0].kind == "field_renamed"
    assert issues[0].field == "uid"
    assert issues[0].severity == "breaking"
    assert issues[0].detail == "Field SubtensorModule.WeightsSet.neuron_uid appears renamed to uid."


def test_missing_and_unexpected_fields_are_sorted():
    issues = replay_events_against_snapshot(
        [_event("SubtensorModule", "NeuronRegistered", zeta=1, alpha=2)], SNAPSHOT,
    )
    assert _kinds(issues) == [
        (0, "field_missing", "hotkey"),
        (0, "field_missing", "netuid"),
        (0, "field_missing", "uid"),
        (0, "field_unexpected", "alpha"),
        (0, "field_unexpected", "zeta"),
    ]
    assert {issue.severity for issue in issues if issue.kind == "field_unexpected"} == {"info"}


def test_extra_field_alone_is_informational():
    issues = replay_events_against_snapshot(
        [_event("SubtensorModule", "WeightsSet", netuid=1, uid=2, block=9)], SNAPSHOT,
    )
    assert _kinds(issues) == [(0, "field_unexpected", "block")]
    assert issues[0].severity == "info"


@pytest.mark.parametrize(
    ("fields", "bad_fields"),
    [
        ({"netuid": "1", "uid": 2}, ["netuid"]),
        ({"netuid": True, "uid": 2}, ["netuid"]),
        ({"netuid": 1.0, "uid": 2}, ["netuid"]),
        ({"netuid": -1, "uid": 2**16}, ["netuid", "uid"]),
        ({"netuid": 0, "uid": 2**16 - 1}, []),
    ],
)
def test_integer_type_and_range_checks(fields, bad_fields):
    issues = replay_events_against_snapshot([_event("SubtensorModule", "WeightsSet", **fields)], SNAPSHOT)
    assert [issue.field for issue in issues] == bad_fields
    assert {issue.kind for issue in issues} <= {"type_mismatch"}


def test_generic_and_string_type_mismatches():
    events = [
        _event("SubtensorModule", "EmissionWeightsSet", netuid=2**16, weights=[1, -1], memo=5),
        _event("Balances", "Transfer", **{"from": 1, "to": "5Bob", "amount": -5}),
        _event("SubtensorModule", "EmissionWeightsSet", netuid=1, weights="1,2", memo=b"\x00"),
    ]
    issues = replay_events_against_snapshot(events, SNAPSHOT)
    assert _kinds(issues) == [
        (0, "type_mismatch", "memo"),
        (0, "type_mismatch", "netuid"),
        (0, "type_mismatch", "weights"),
        (1, "type_mismatch", "amount"),
        (1, "type_mismatch", "from"),
        (2, "type_mismatch", "weights"),
    ]
    assert issues[0].detail == "Field SubtensorModule.EmissionWeightsSet.memo expected Option<Bytes>, got int."


def test_unknown_types_are_not_flagged():
    snapshot = {"pallets": {"Custom": {"events": {"Did": {"payload": "SomeStruct<T>"}}}}}
    issues = replay_events_against_snapshot([_event("Custom", "Did", payload={"a": 1})], snapshot)
    assert issues == []


@pytest.mark.parametrize(
    ("event", "detail"),
    [
        ("not-a-mapping", "must be a mapping, got str."),
        (None, "must be a mapping, got NoneType."),
        ({"event_name": "WeightsSet"}, "must have a non-empty string pallet."),
        ({"pallet": "", "event_name": "WeightsSet"}, "must have a non-empty string pallet."),
        ({"pallet": "SubtensorModule", "event_name": 3}, "must have a non-empty string event_name."),
        ({"pallet": "SubtensorModule", "event_name": "WeightsSet", "fields": [1, 2]},
         "fields must be a mapping keyed by field name."),
        ({"pallet": "SubtensorModule", "event_name": "WeightsSet", "fields": {1: 2}},
         "fields must be a mapping keyed by field name."),
    ],
)
def test_malformed_events_become_issues(event, detail):
    issues = replay_events_against_snapshot([event], SNAPSHOT)
    assert issues == [EventIssue(
        index=0, kind="malformed_event", pallet=None, event_name=None, field=None,
        severity="breaking", detail=f"Event #0 {detail}",
    )]


def test_malformed_event_does_not_stop_replay():
    events = [42, _event("Ghost", "Boo"), _event("SubtensorModule", "WeightsSet", netuid=1, uid=1)]
    assert _kinds(replay_events_against_snapshot(events, SNAPSHOT)) == [
        (0, "malformed_event", None),
        (1, "pallet_missing", None),
    ]


@pytest.mark.parametrize(
    "snapshot",
    [
        None,
        ["pallets"],
        {"pallets": ["SubtensorModule"]},
        {"pallets": {"SubtensorModule": "broken"}},
        {"pallets": {"SubtensorModule": {"events": ["WeightsSet"]}}},
        {"pallets": {"SubtensorModule": {"events": {"WeightsSet": ["netuid"]}}}},
        {"pallets": {"SubtensorModule": {"events": {"WeightsSet": {"netuid": 16}}}}},
    ],
)
def test_malformed_snapshot_raises_value_error(snapshot):
    with pytest.raises(ValueError):
        replay_events_against_snapshot([], snapshot)


@pytest.mark.parametrize("events", [None, 5, "events", {"pallet": "Balances"}])
def test_non_iterable_events_raise_value_error(events):
    with pytest.raises(ValueError, match="events must be an iterable"):
        replay_events_against_snapshot(events, SNAPSHOT)


def test_accepts_generators_and_is_deterministic():
    events = [
        _event("SubtensorModule", "NeuronRegistered", uid="x", hotkey=None, coldkey="5C"),
        _event("Balances", "Transfer", **{"to": 1}),
    ]
    first = replay_events_against_snapshot(events, SNAPSHOT)
    second = replay_events_against_snapshot((event for event in events), SNAPSHOT)
    assert first == second
    assert first and all(isinstance(issue, EventIssue) for issue in first)


def test_issue_details_do_not_leak_field_values():
    secret = "seed-phrase-should-never-appear"
    events = [_event("Balances", "Transfer", **{"from": [secret], "to": 7, "amount": secret})]
    issues = replay_events_against_snapshot(events, SNAPSHOT)
    assert [issue.kind for issue in issues] == ["type_mismatch"] * 3
    assert all(secret not in repr(issue) for issue in issues)


def test_event_issue_is_frozen():
    issue = EventIssue(
        index=0, kind="pallet_missing", pallet="X", event_name="Y", field=None,
        severity="breaking", detail="d",
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        issue.kind = "other"  # type: ignore[misc]


def test_inputs_are_not_mutated():
    snapshot = copy.deepcopy(SNAPSHOT)
    events = [_event("SubtensorModule", "WeightsSet", netuid=1, neuron_uid=2)]
    events_before = copy.deepcopy(events)
    replay_events_against_snapshot(events, snapshot)
    assert snapshot == SNAPSHOT
    assert events == events_before
