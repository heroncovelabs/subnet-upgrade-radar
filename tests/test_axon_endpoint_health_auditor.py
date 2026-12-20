import dataclasses

import pytest

from subnet_upgrade_radar.axon_endpoint_health_auditor import (
    MAX_PORT,
    MIN_PORT,
    RULES,
    RULE_MISCONFIGURED,
    RULE_MISSING_HEALTH_PROBE,
    RULE_PORT_COLLISION,
    SEVERITY_ERROR,
    SEVERITY_WARNING,
    EndpointFinding,
    auditAxonEndpointHealth,
    audit_axon_endpoint_health,
)


def _record(
    hotkey="5Hot1",
    ip="8.8.8.8",
    port=8091,
    probe=True,
    **extra,
):
    """Build a well-formed record with a usable health probe by default."""
    record = {"hotkey": hotkey, "ip": ip, "port": port}
    if probe is not None:
        record["healthProbe"] = probe
    record.update(extra)
    return record


def _rules(findings):
    return [(f.index, f.rule_id) for f in findings]


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


def test_clean_inventory_has_no_findings():
    audits = [
        _record(hotkey="5Hot1", ip="8.8.8.8", port=8091, probe=True),
        _record(hotkey="5Hot2", ip="2001:4860:4860::8888", port=443, probe="/health"),
        _record(hotkey="5Hot3", ip=134744072, port=9000, probe={"path": "/healthz"}),
        _record(hotkey="5Hot4", ip="198.51.100.10", port=12345, probe="http://198.51.100.10/health"),
    ]
    assert auditAxonEndpointHealth(audits) == []


def test_empty_and_none_inputs():
    assert auditAxonEndpointHealth([]) == []
    assert auditAxonEndpointHealth(()) == []
    assert auditAxonEndpointHealth(None) == []
    assert auditAxonEndpointHealth(iter([])) == []


def test_generator_input_is_accepted():
    audits = (_record(hotkey=f"5Hot{i}", ip="8.8.4.8", port=9000 + i) for i in range(3))
    assert auditAxonEndpointHealth(audits) == []


def test_same_ip_different_port_is_not_a_collision():
    audits = [
        _record(hotkey="a", ip="8.8.8.8", port=8091),
        _record(hotkey="b", ip="8.8.8.8", port=8092),
    ]
    assert auditAxonEndpointHealth(audits) == []


def test_same_port_different_ip_is_not_a_collision():
    audits = [
        _record(hotkey="a", ip="8.8.8.8", port=8091),
        _record(hotkey="b", ip="8.8.4.4", port=8091),
    ]
    assert auditAxonEndpointHealth(audits) == []


@pytest.mark.parametrize("port", [MIN_PORT, MAX_PORT])
def test_port_boundaries_are_valid(port):
    assert auditAxonEndpointHealth([_record(port=port)]) == []


@pytest.mark.parametrize(
    "probe",
    [
        True,
        "/health",
        "  /healthz  ",
        {"path": "/health", "timeout_s": 2},
    ],
)
def test_usable_health_probe_forms(probe):
    assert auditAxonEndpointHealth([_record(probe=probe)]) == []


def test_snake_case_probe_key_and_flag_are_accepted():
    assert auditAxonEndpointHealth([_record(probe=None, health_probe="/health")]) == []
    assert auditAxonEndpointHealth([_record(probe=None, health_probe=True)]) == []
    assert auditAxonEndpointHealth([_record(probe=None, healthProbeEnabled=True)]) == []
    assert auditAxonEndpointHealth([_record(probe=None, health_probe_enabled=True)]) == []


# ---------------------------------------------------------------------------
# Malformed records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "record",
    [
        "8.8.8.8:8091",
        b"8.8.8.8:8091",
        None,
        42,
        [],
        ("5Hot", "8.8.8.8", 8091),
    ],
)
def test_non_mapping_record_is_misconfigured(record):
    findings = auditAxonEndpointHealth([record])
    assert _rules(findings) == [(0, RULE_MISCONFIGURED)]
    finding = findings[0]
    assert finding.severity == SEVERITY_ERROR
    assert finding.hotkey is None
    assert finding.endpoint is None
    assert "expected a mapping" in finding.message
    assert finding.related_index is None


@pytest.mark.parametrize(
    "ip",
    [
        None,
        "",
        "   ",
        "999.1.1.1",
        "not-an-ip",
        "8.8.8.8:8091",
        "8.8.8.8/24",
        True,
        False,
        -1,
        2**200,
        8.8,
        ["8.8.8.8"],
        {"address": "8.8.8.8"},
    ],
)
def test_invalid_ip_is_misconfigured(ip):
    findings = auditAxonEndpointHealth([_record(ip=ip)])
    assert _rules(findings) == [(0, RULE_MISCONFIGURED)]
    assert findings[0].endpoint is None
    assert "ip" in findings[0].message
    assert findings[0].hotkey == "5Hot1"


def test_missing_ip_key_is_misconfigured():
    findings = auditAxonEndpointHealth([{"hotkey": "5Hot1", "port": 8091, "healthProbe": True}])
    assert _rules(findings) == [(0, RULE_MISCONFIGURED)]
    assert findings[0].endpoint is None


@pytest.mark.parametrize("port", [0, -1, 65536, 70000, "8091", 80.0, True, False, None, [8091]])
def test_invalid_port_is_misconfigured(port):
    findings = auditAxonEndpointHealth([_record(port=port)])
    assert _rules(findings) == [(0, RULE_MISCONFIGURED)]
    assert findings[0].endpoint is None
    assert "port" in findings[0].message


def test_missing_port_key_is_misconfigured():
    findings = auditAxonEndpointHealth([{"hotkey": "5Hot1", "ip": "8.8.8.8", "healthProbe": True}])
    assert _rules(findings) == [(0, RULE_MISCONFIGURED)]
    assert findings[0].endpoint is None


@pytest.mark.parametrize("hotkey", [None, "", "   ", 7, ["5Hot"]])
def test_invalid_hotkey_is_misconfigured(hotkey):
    findings = auditAxonEndpointHealth([_record(hotkey=hotkey)])
    assert _rules(findings) == [(0, RULE_MISCONFIGURED)]
    assert findings[0].hotkey is None
    assert "hotkey" in findings[0].message


def test_missing_hotkey_key_is_misconfigured():
    findings = auditAxonEndpointHealth([{"ip": "8.8.8.8", "port": 8091, "healthProbe": True}])
    assert _rules(findings) == [(0, RULE_MISCONFIGURED)]
    assert findings[0].hotkey is None
    assert findings[0].endpoint is None


def test_hotkey_is_trimmed_in_findings():
    findings = auditAxonEndpointHealth([_record(hotkey="  5Hot1  ", probe=None)])
    assert [f.hotkey for f in findings] == ["5Hot1"]


def test_all_defects_on_one_record_are_reported():
    findings = auditAxonEndpointHealth([{"hotkey": "", "ip": "bad", "port": 0}])
    assert _rules(findings) == [
        (0, RULE_MISCONFIGURED),
        (0, RULE_MISCONFIGURED),
        (0, RULE_MISCONFIGURED),
        (0, RULE_MISSING_HEALTH_PROBE),
    ]
    reasons = sorted(f.message for f in findings if f.rule_id == RULE_MISCONFIGURED)
    assert reasons == sorted(
        [
            "Malformed axon endpoint record: missing or invalid hotkey.",
            "Malformed axon endpoint record: missing or invalid ip address.",
            "Malformed axon endpoint record: port must be between 1 and 65535.",
        ]
    )
    assert all(f.endpoint is None for f in findings)
    assert all(f.hotkey is None for f in findings)


def test_ipv6_and_int_addresses_are_parsed():
    valid = [
        "2001:4860:4860::8888",
        "[2001:4860:4860::8888]",
        "2001:4860:4860:0:0:0:0:8888",
        "::ffff:8.8.8.8",
        134744072,
    ]
    for index, ip in enumerate(valid):
        assert auditAxonEndpointHealth([_record(hotkey=f"h{index}", ip=ip, port=8091 + index)]) == []


# ---------------------------------------------------------------------------
# Port collisions
# ---------------------------------------------------------------------------


def test_duplicate_endpoint_references_first_occurrence():
    audits = [
        _record(hotkey="a", ip="8.8.8.8", port=8091),
        _record(hotkey="b", ip="8.8.4.4", port=8080),
        _record(hotkey="c", ip=" 8.8.8.8 ", port=8091),
        _record(hotkey="d", ip=134744072, port=8091),
    ]
    findings = auditAxonEndpointHealth(audits)
    assert _rules(findings) == [(2, RULE_PORT_COLLISION), (3, RULE_PORT_COLLISION)]
    assert [f.hotkey for f in findings] == ["c", "d"]
    assert all(f.severity == SEVERITY_ERROR for f in findings)
    assert all(f.endpoint == "8.8.8.8:8091" for f in findings)
    assert all("#0" in f.message for f in findings)
    assert all(f.related_index == 0 for f in findings)


def test_three_way_collision_always_points_at_the_first_announcement():
    audits = [
        _record(hotkey="a", ip="8.8.8.8", port=8091),
        _record(hotkey="b", ip="8.8.8.8", port=8091),
        _record(hotkey="c", ip="8.8.8.8", port=8091),
    ]
    findings = auditAxonEndpointHealth(audits)
    assert [(f.index, f.related_index) for f in findings] == [(1, 0), (2, 0)]


def test_ipv6_collisions_are_normalized():
    audits = [
        _record(hotkey="a", ip="2001:db8:0:0::1", port=1),
        _record(hotkey="b", ip="[2001:DB8::1]", port=1),
    ]
    findings = auditAxonEndpointHealth(audits)
    assert _rules(findings) == [(1, RULE_PORT_COLLISION)]
    assert findings[0].endpoint == "[2001:db8::1]:1"
    assert findings[0].related_index == 0


def test_int_and_dotted_ipv4_collide():
    audits = [
        _record(hotkey="a", ip="8.8.8.8", port=8091),
        _record(hotkey="b", ip=134744072, port=8091),
    ]
    findings = auditAxonEndpointHealth(audits)
    assert _rules(findings) == [(1, RULE_PORT_COLLISION)]
    assert findings[0].endpoint == "8.8.8.8:8091"


def test_malformed_records_do_not_participate_in_collision_detection():
    audits = [
        {"hotkey": "a", "ip": "8.8.8.8", "port": 0},  # invalid port: not an endpoint
        _record(hotkey="b", ip="8.8.8.8", port=8091),
        _record(hotkey="c", ip="8.8.8.8", port=8091),
    ]
    findings = auditAxonEndpointHealth(audits)
    assert [f.index for f in findings if f.rule_id == RULE_PORT_COLLISION] == [2]
    first = next(f for f in findings if f.index == 2 and f.rule_id == RULE_PORT_COLLISION)
    assert first.related_index == 1
    assert "#1" in first.message


# ---------------------------------------------------------------------------
# Missing health probes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "probe_kwargs",
    [
        {"include_probe": False},  # key absent entirely
        {"probe": None},
        {"probe": False},
        {"probe": ""},
        {"probe": "   "},
        {"probe": {}},
        {"probe": []},
        {"probe": ("",)},
        {"probe": 1},
        {"probe": 0},
        {"probe": None, "health_probe": None},
        {"probe": None, "healthProbeEnabled": False},
        {"probe": None, "health_probe_enabled": False},
        {"probe": None, "healthProbeEnabled": "yes"},
    ],
)
def test_unusable_or_absent_health_probe_is_flagged(probe_kwargs):
    options = dict(probe_kwargs)
    include_probe = options.pop("include_probe", True)
    record = {"hotkey": "5Hot1", "ip": "8.8.8.8", "port": 8091}
    if include_probe:
        record["healthProbe"] = options.pop("probe", None)
    record.update(options)
    findings = auditAxonEndpointHealth([record])
    assert _rules(findings) == [(0, RULE_MISSING_HEALTH_PROBE)]
    finding = findings[0]
    assert finding.severity == SEVERITY_WARNING
    assert finding.hotkey == "5Hot1"
    assert finding.endpoint == "8.8.8.8:8091"
    assert finding.related_index is None


def test_missing_probe_on_malformed_record_has_no_endpoint():
    findings = auditAxonEndpointHealth([{"hotkey": "5Hot1", "ip": "bad", "port": 8091}])
    assert _rules(findings) == [(0, RULE_MISCONFIGURED), (0, RULE_MISSING_HEALTH_PROBE)]
    probe_finding = findings[1]
    assert probe_finding.endpoint is None
    assert probe_finding.hotkey == "5Hot1"


def test_collision_and_missing_probe_are_both_reported():
    audits = [
        _record(hotkey="a", ip="8.8.8.8", port=8091),
        _record(hotkey="b", ip="8.8.8.8", port=8091, probe=False),
    ]
    findings = auditAxonEndpointHealth(audits)
    assert _rules(findings) == [(1, RULE_PORT_COLLISION), (1, RULE_MISSING_HEALTH_PROBE)]
    assert [f.severity for f in findings] == [SEVERITY_ERROR, SEVERITY_WARNING]


# ---------------------------------------------------------------------------
# Ordering, determinism and immutability
# ---------------------------------------------------------------------------


def test_multiple_findings_are_sorted_by_index_then_rule_id():
    audits = [
        _record(hotkey="a", ip="8.8.8.8", port=8091),
        _record(hotkey="b", ip="8.8.8.8", port=8091, probe=None),
        {"hotkey": "c", "ip": "10.0.0.1", "port": 70000},
    ]
    findings = auditAxonEndpointHealth(audits)
    assert _rules(findings) == [
        (1, RULE_PORT_COLLISION),
        (1, RULE_MISSING_HEALTH_PROBE),
        (2, RULE_MISCONFIGURED),
        (2, RULE_MISSING_HEALTH_PROBE),
    ]
    assert all(isinstance(f, EndpointFinding) for f in findings)
    assert [f.index for f in findings] == sorted(f.index for f in findings)
    assert [(f.index, f.rule_id) for f in findings] == sorted(
        (f.index, f.rule_id) for f in findings
    )


def test_findings_are_deterministic_across_equivalent_inputs():
    audits = [
        _record(hotkey="a", ip="127.0.0.1", port=8091),
        _record(hotkey="b", ip="127.0.0.1", port=8091, probe=None),
        _record(hotkey="c", ip="x", port="y"),
    ]
    first = auditAxonEndpointHealth(audits)
    assert first == auditAxonEndpointHealth(list(audits))
    assert first == auditAxonEndpointHealth(tuple(audits))
    assert first == auditAxonEndpointHealth(iter(audits))
    assert [f.to_dict() for f in first] == [f.to_dict() for f in auditAxonEndpointHealth(audits)]


def test_finding_is_frozen():
    [finding] = auditAxonEndpointHealth([_record(probe=None)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        finding.rule_id = "changed"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        finding.index = 5  # type: ignore[misc]


def test_rule_alias_and_to_dict_shape():
    [finding] = auditAxonEndpointHealth([_record(probe=None)])
    assert finding.rule == finding.rule_id == RULE_MISSING_HEALTH_PROBE
    assert finding.to_dict() == {
        "rule_id": RULE_MISSING_HEALTH_PROBE,
        "severity": SEVERITY_WARNING,
        "index": 0,
        "hotkey": "5Hot1",
        "endpoint": "8.8.8.8:8091",
        "message": finding.message,
        "related_index": None,
    }


def test_finding_to_json_matches_to_dict():
    import json

    [finding] = auditAxonEndpointHealth([_record(probe=None)])
    assert json.loads(finding.to_json()) == finding.to_dict()
    assert finding.to_json() == json.dumps(finding.to_dict(), sort_keys=True)


def test_input_records_are_not_mutated():
    audits = [
        _record(hotkey="a", ip="8.8.8.8", port=8091),
        _record(hotkey="b", ip="2001:db8::1", port=8091),
        {"hotkey": "c", "ip": "bad", "port": 70000},
    ]
    snapshot = [dict(record) for record in audits]
    auditAxonEndpointHealth(audits)
    assert audits == snapshot


def test_rules_table_is_consistent():
    assert set(RULES) == {RULE_MISCONFIGURED, RULE_PORT_COLLISION, RULE_MISSING_HEALTH_PROBE}
    assert RULES[RULE_MISCONFIGURED][0] == SEVERITY_ERROR
    assert RULES[RULE_PORT_COLLISION][0] == SEVERITY_ERROR
    assert RULES[RULE_MISSING_HEALTH_PROBE][0] == SEVERITY_WARNING
    for rule_id, (severity, template) in RULES.items():
        assert rule_id.startswith("AEH")
        assert severity in {SEVERITY_ERROR, SEVERITY_WARNING}
        assert isinstance(template, str) and template


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["8.8.8.8", b"x", bytearray(b"x"), {"ip": "8.8.8.8"}, 5, 5.0])
def test_non_iterable_or_mapping_top_level_raises_type_error(bad):
    with pytest.raises(TypeError):
        auditAxonEndpointHealth(bad)


def test_lowercase_alias_is_exported_and_equivalent():
    assert audit_axon_endpoint_health is auditAxonEndpointHealth
    audits = [_record(probe=None)]
    assert audit_axon_endpoint_health(audits) == auditAxonEndpointHealth(audits)
