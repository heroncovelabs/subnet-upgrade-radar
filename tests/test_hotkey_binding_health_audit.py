import pytest

from subnet_upgrade_radar.hotkey_binding_health_audit import (
    RULE_INVALID_RECORD,
    RULE_MULTI_UID_HOTKEY,
    RULE_UID_COLLISION,
    RULE_UNVERIFIED,
    audit_hotkey_bindings,
    render_markdown,
)


def rec(hotkey="hk-a", uid=1, netuid=7, verified=True, **kw):
    return {"hotkey": hotkey, "uid": uid, "netuid": netuid, "verified": verified, **kw}


def rules(audit):
    return [f.rule for f in audit.findings]


def test_clean_inventory_passes():
    a = audit_hotkey_bindings([rec(), rec("hk-b", 2)])
    assert a.ok and a.graded == "pass" and a.record_count == 2


def test_empty_passes():
    assert audit_hotkey_bindings([]).graded == "pass"


def test_uid_collision():
    a = audit_hotkey_bindings([rec("hk-a", 1), rec("hk-b", 1)])
    assert rules(a) == [RULE_UID_COLLISION]
    assert a.graded == "fail"


def test_same_uid_different_netuid_ok():
    assert audit_hotkey_bindings([rec("hk-a", 1, 7), rec("hk-b", 1, 8)]).ok


def test_unverified():
    a = audit_hotkey_bindings([rec(verified=False)])
    assert rules(a) == [RULE_UNVERIFIED]


def test_multi_worker_single_uid_compliant():
    a = audit_hotkey_bindings([rec(worker="w1"), rec(worker="w2")])
    assert a.ok


def test_multi_worker_multiple_uids():
    a = audit_hotkey_bindings([rec(uid=1, worker="w1"), rec(uid=2, worker="w2")])
    assert rules(a) == [RULE_MULTI_UID_HOTKEY]


@pytest.mark.parametrize("bad", [
    rec(hotkey=" "), rec(hotkey=5), rec(uid=-1), rec(uid=True), rec(uid="1"),
    rec(netuid=-1), rec(verified="yes"), rec(worker=""), "text", None,
])
def test_invalid_records(bad):
    a = audit_hotkey_bindings([bad])
    assert rules(a) == [RULE_INVALID_RECORD]


def test_missing_fields_reported_each():
    a = audit_hotkey_bindings([{}])
    assert rules(a).count(RULE_INVALID_RECORD) == 3


def test_invalid_record_skipped_by_other_rules():
    a = audit_hotkey_bindings([rec(verified="x"), rec("hk-b", 1)])
    assert rules(a) == [RULE_INVALID_RECORD]


@pytest.mark.parametrize("bad", ["abc", b"abc", {"a": 1}, 5])
def test_bad_top_level(bad):
    with pytest.raises(TypeError):
        audit_hotkey_bindings(bad)


def test_deterministic_and_generator_input():
    data = [rec("hk-b", 1), rec("hk-a", 1, verified=False)]
    assert audit_hotkey_bindings(data) == audit_hotkey_bindings(iter(data))


def test_markdown():
    out = render_markdown(audit_hotkey_bindings([rec(verified=False)]))
    assert "Graded: fail" in out and "[HBH002]" in out
    assert out.endswith("The Ormas team\n")
    assert "Graded: pass" in render_markdown(audit_hotkey_bindings([]))
