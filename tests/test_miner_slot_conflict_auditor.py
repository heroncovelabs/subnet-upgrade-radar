import json

import pytest

from subnet_upgrade_radar.miner_slot_conflict_auditor import (
    RULE_DUPLICATE_SLOT,
    RULE_MALFORMED,
    RULE_SPLIT_UID,
    RULE_WRONG_SUBNET,
    SN76_NETUID,
    SlotFinding,
    audit_miner_slot_conflicts,
)


def _runner(runner_id, miner_id="miner-1", miner_slot="slot-0", uid=12, **extra):
    record = {
        "runner_id": runner_id,
        "miner_id": miner_id,
        "miner_slot": miner_slot,
        "uid": uid,
    }
    record.update(extra)
    return record


def _rules(findings):
    return [(f.index, f.rule_id) for f in findings]


def test_clean_siblings_produce_no_findings():
    runners = [
        _runner("w0", miner_slot="slot-0"),
        _runner("w1", miner_slot="slot-1", netuid=SN76_NETUID),
        _runner("w2", miner_id="miner-2", miner_slot="slot-0", uid=40),
    ]
    assert audit_miner_slot_conflicts(runners) == []


def test_none_and_empty_inventory():
    assert audit_miner_slot_conflicts(None) == []
    assert audit_miner_slot_conflicts([]) == []
    assert audit_miner_slot_conflicts(iter(())) == []


@pytest.mark.parametrize("bad", ["runners", b"runners", {"runner_id": "w0"}, 42])
def test_rejects_non_iterable_inventory(bad):
    with pytest.raises(TypeError):
        audit_miner_slot_conflicts(bad)


def test_duplicate_slot_is_normalized_and_names_first_runner():
    runners = [
        _runner("w0", miner_slot="Slot-A"),
        _runner("w1", miner_slot="slot-b"),
        _runner("w2", miner_slot="  slot-a "),
    ]
    findings = audit_miner_slot_conflicts(runners)
    assert findings == [
        SlotFinding(
            rule_id=RULE_DUPLICATE_SLOT,
            index=2,
            miner_id="miner-1",
            message="Miner miner-1 slot slot-a is already bound by runner #0.",
            related_index=0,
        )
    ]


def test_same_slot_name_under_different_miners_is_allowed():
    runners = [
        _runner("w0", miner_id="miner-1", miner_slot="slot-0", uid=1),
        _runner("w1", miner_id="miner-2", miner_slot="slot-0", uid=2),
    ]
    assert audit_miner_slot_conflicts(runners) == []


def test_split_uid_is_flagged_against_first_sibling():
    runners = [
        _runner("w0", miner_slot="slot-0", uid=12),
        _runner("w1", miner_slot="slot-1", uid=13),
        _runner("w2", miner_slot="slot-2", uid=12),
    ]
    findings = audit_miner_slot_conflicts(runners)
    assert _rules(findings) == [(1, RULE_SPLIT_UID)]
    assert findings[0].related_index == 0
    assert findings[0].message == (
        "Miner miner-1 credits UID 13, but runner #0 credits UID 12."
    )


def test_duplicate_slot_and_split_uid_on_same_record():
    runners = [_runner("w0", uid=12), _runner("w1", uid=99)]
    findings = audit_miner_slot_conflicts(runners)
    assert _rules(findings) == [(1, RULE_DUPLICATE_SLOT), (1, RULE_SPLIT_UID)]
    assert all(f.related_index == 0 for f in findings)


def test_wrong_subnet_is_flagged_and_excluded_from_sibling_checks():
    runners = [
        _runner("w0", uid=5, netuid=1),
        _runner("w1", uid=12),
    ]
    findings = audit_miner_slot_conflicts(runners)
    assert _rules(findings) == [(0, RULE_WRONG_SUBNET)]
    assert findings[0].message == "Runner targets netuid 1, expected SN76."


def test_malformed_records_report_each_defect():
    runners = [
        "not-a-record",
        {"runner_id": " ", "miner_slot": None, "uid": -1, "netuid": "76"},
        _runner("w2", uid=True),
    ]
    findings = audit_miner_slot_conflicts(runners)
    messages = [(f.index, f.message) for f in findings]
    assert messages == [
        (0, "Malformed runner record: expected a mapping."),
        (1, "Malformed runner record: missing or blank runner_id."),
        (1, "Malformed runner record: missing or blank miner_id."),
        (1, "Malformed runner record: missing or blank miner_slot."),
        (1, "Malformed runner record: uid must be a non-negative integer."),
        (1, "Malformed runner record: netuid must be a non-negative integer."),
        (2, "Malformed runner record: uid must be a non-negative integer."),
    ]
    assert all(f.rule_id == RULE_MALFORMED for f in findings)
    assert findings[-1].miner_id == "miner-1"


def test_malformed_record_never_becomes_authoritative_binding():
    runners = [
        _runner("w0", uid="12"),
        _runner("w1", uid=12),
        _runner("w2", miner_slot="slot-1", uid=12),
    ]
    findings = audit_miner_slot_conflicts(runners)
    assert _rules(findings) == [(0, RULE_MALFORMED)]


def test_miner_id_is_trimmed_before_grouping():
    runners = [
        _runner("w0", miner_id="miner-1", uid=3),
        _runner("w1", miner_id=" miner-1 ", miner_slot="slot-1", uid=4),
    ]
    findings = audit_miner_slot_conflicts(runners)
    assert _rules(findings) == [(1, RULE_SPLIT_UID)]
    assert findings[0].miner_id == "miner-1"


def test_output_is_deterministic_and_input_not_mutated():
    runners = [
        _runner("w0", uid=1),
        _runner("w1", uid=2),
        _runner("w2", miner_slot="slot-1", uid=1, netuid=9),
    ]
    snapshot = json.dumps(runners, sort_keys=True)
    first = audit_miner_slot_conflicts(runners)
    second = audit_miner_slot_conflicts(list(runners))
    assert first == second
    assert json.dumps(runners, sort_keys=True) == snapshot


def test_finding_serialization_is_canonical():
    finding = audit_miner_slot_conflicts([_runner("w0"), _runner("w1")])[0]
    assert finding.to_dict() == {
        "rule_id": RULE_DUPLICATE_SLOT,
        "index": 1,
        "miner_id": "miner-1",
        "message": "Miner miner-1 slot slot-0 is already bound by runner #0.",
        "related_index": 0,
    }
    assert json.loads(finding.to_json()) == finding.to_dict()
    assert finding.to_json() == json.dumps(finding.to_dict(), sort_keys=True)
