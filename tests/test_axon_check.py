import pytest

from subnet_upgrade_radar.axon_check import AxonFinding, validate_axon_configs


def _rules(findings):
    return [(f.index, f.rule_id) for f in findings]


def test_clean_public_axons_have_no_findings():
    axons = [
        {"hotkey": "5Hot1", "ip": "8.8.8.8", "port": 8091},
        {"hotkey": "5Hot2", "ip": "2001:4860:4860::8888", "port": 443, "scheme": "https"},
        {"hotkey": "5Hot3", "ip": 134744072, "port": 9000},  # 8.8.4.8 as int
    ]
    assert validate_axon_configs(axons) == []


def test_empty_and_none_inputs():
    assert validate_axon_configs([]) == []
    assert validate_axon_configs(()) == []
    assert validate_axon_configs(None) == []


@pytest.mark.parametrize(
    ("ip", "kind"),
    [
        ("10.0.0.5", "private"),
        ("172.16.3.4", "private"),
        ("192.168.1.10", "private"),
        ("127.0.0.1", "loopback"),
        ("::1", "loopback"),
        ("0.0.0.0", "unspecified"),
        ("169.254.1.1", "link-local"),
        ("::ffff:192.168.0.1", "private"),
    ],
)
def test_non_routable_address_on_public_announcement(ip, kind):
    findings = validate_axon_configs([{"hotkey": "5Hot", "ip": ip, "port": 8091}])
    assert len(findings) == 1
    finding = findings[0]
    assert finding.rule_id == "AXN001"
    assert finding.severity == "error"
    assert finding.hotkey == "5Hot"
    assert kind in finding.message


def test_rfc1918_boundaries():
    axons = [
        {"ip": "172.15.255.255", "port": 1},
        {"ip": "172.16.0.0", "port": 1},
        {"ip": "172.31.255.255", "port": 1},
        {"ip": "172.32.0.0", "port": 1},
    ]
    assert _rules(validate_axon_configs(axons)) == [(1, "AXN001"), (2, "AXN001")]


def test_private_address_allowed_when_not_public():
    axons = [{"ip": "192.168.1.10", "port": 8091, "public": False}]
    assert validate_axon_configs(axons) == []


@pytest.mark.parametrize(
    "extra",
    [
        {"scheme": "http"},
        {"scheme": " HTTP "},
        {"url": "http://8.8.8.8:8091/forward"},
    ],
)
def test_plaintext_http_is_flagged(extra):
    findings = validate_axon_configs([{"ip": "8.8.8.8", "port": 8091, **extra}])
    assert _rules(findings) == [(0, "AXN002")]
    assert findings[0].severity == "warning"
    assert findings[0].endpoint == "8.8.8.8:8091"


@pytest.mark.parametrize(
    "extra",
    [{"scheme": "https"}, {"url": "https://8.8.8.8"}, {"url": "not a url"}, {"scheme": 3}],
)
def test_non_http_schemes_are_not_flagged(extra):
    assert validate_axon_configs([{"ip": "8.8.8.8", "port": 8091, **extra}]) == []


def test_url_credentials_are_never_echoed():
    axons = [{"ip": "8.8.8.8", "port": 8091, "url": "http://admin:s3cr3t@8.8.8.8:8091"}]
    findings = validate_axon_configs(axons)
    assert _rules(findings) == [(0, "AXN002")]
    for finding in findings:
        assert "s3cr3t" not in repr(finding)


@pytest.mark.parametrize("port", [1, 65535])
def test_port_boundaries_are_valid(port):
    assert validate_axon_configs([{"ip": "8.8.8.8", "port": port}]) == []


@pytest.mark.parametrize("port", [0, -1, 65536, "8091", 80.0, True, None])
def test_invalid_ports(port):
    findings = validate_axon_configs([{"ip": "8.8.8.8", "port": port}])
    assert _rules(findings) == [(0, "AXN003")]
    assert findings[0].endpoint is None


def test_missing_port_key():
    assert _rules(validate_axon_configs([{"ip": "8.8.8.8"}])) == [(0, "AXN003")]


def test_duplicate_endpoints_reference_first_occurrence():
    axons = [
        {"hotkey": "a", "ip": "8.8.8.8", "port": 8091},
        {"hotkey": "b", "ip": "8.8.4.4", "port": 8091},
        {"hotkey": "c", "ip": " 8.8.8.8 ", "port": 8091},
        {"hotkey": "d", "ip": 134744072, "port": 8091},  # 8.8.8.8 as int
    ]
    findings = validate_axon_configs(axons)
    assert _rules(findings) == [(2, "AXN004"), (3, "AXN004")]
    assert all("#0" in f.message for f in findings)
    assert [f.hotkey for f in findings] == ["c", "d"]


def test_ipv6_duplicates_are_normalized():
    axons = [
        {"ip": "2001:db8:0:0::1", "port": 1},
        {"ip": "[2001:DB8::1]", "port": 1},
    ]
    findings = [f for f in validate_axon_configs(axons) if f.rule_id == "AXN004"]
    assert len(findings) == 1
    assert findings[0].endpoint == "[2001:db8::1]:1"


def test_same_ip_different_port_is_not_duplicate():
    axons = [{"ip": "8.8.8.8", "port": 1}, {"ip": "8.8.8.8", "port": 2}]
    assert validate_axon_configs(axons) == []


@pytest.mark.parametrize(
    "axon",
    [
        "8.8.8.8:8091",
        None,
        42,
        {"port": 8091},
        {"ip": "999.1.1.1", "port": 8091},
        {"ip": "not-an-ip", "port": 8091},
        {"ip": True, "port": 8091},
        {"ip": -1, "port": 8091},
        {"ip": ["8.8.8.8"], "port": 8091},
    ],
)
def test_malformed_entries_do_not_crash(axon):
    findings = validate_axon_configs([axon])
    assert _rules(findings) == [(0, "AXN000")]
    assert findings[0].endpoint is None


def test_malformed_entry_with_invalid_port_reports_both():
    findings = validate_axon_configs([{"ip": "bad", "port": 0, "hotkey": 7}])
    assert _rules(findings) == [(0, "AXN000"), (0, "AXN003")]
    assert all(f.hotkey is None for f in findings)


def test_multiple_findings_are_sorted_and_typed():
    axons = [
        {"ip": "8.8.8.8", "port": 8091},
        {"ip": "8.8.8.8", "port": 8091, "scheme": "http"},
        {"ip": "10.0.0.1", "port": 70000},
    ]
    findings = validate_axon_configs(axons)
    assert _rules(findings) == [
        (1, "AXN002"),
        (1, "AXN004"),
        (2, "AXN001"),
        (2, "AXN003"),
    ]
    assert all(isinstance(f, AxonFinding) for f in findings)


def test_findings_are_deterministic_and_frozen():
    axons = [
        {"ip": "127.0.0.1", "port": 8091, "scheme": "http"},
        {"ip": "127.0.0.1", "port": 8091},
        {"ip": "x", "port": "y"},
    ]
    first = validate_axon_configs(axons)
    assert first == validate_axon_configs(list(axons))
    assert first == validate_axon_configs(iter(axons))
    with pytest.raises(AttributeError):
        first[0].rule_id = "changed"


def test_input_is_not_mutated():
    axons = [{"ip": "8.8.8.8", "port": 8091}]
    snapshot = [dict(a) for a in axons]
    validate_axon_configs(axons)
    assert axons == snapshot


@pytest.mark.parametrize("bad", ["8.8.8.8", b"x", {"ip": "8.8.8.8"}, 5])
def test_non_iterable_top_level_raises_type_error(bad):
    with pytest.raises(TypeError):
        validate_axon_configs(bad)
