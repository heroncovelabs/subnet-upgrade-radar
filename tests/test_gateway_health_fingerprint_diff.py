import pytest

from subnet_upgrade_radar.gateway_health_fingerprint_diff import (
    RULE_INVALID_PAYLOAD,
    RULE_INVALID_SHA,
    RULE_NOT_READY,
    RULE_SHA_MISMATCH,
    compare_gateway_health,
)

A = "a" * 40
B = "b" * 40


def ok(sha=A, **extra):
    return {"release_sha": sha, "ready": True, "healthy": True, **extra}


def rules(report):
    return [(f.machine, f.rule) for f in report.findings]


def test_homogeneous_ok():
    r = compare_gateway_health({"m1": ok(), "m2": ok(A.upper())})
    assert r.ok and r.expected_sha == A and r.machine_count == 2 and r.findings == ()


def test_short_prefix_matches():
    assert compare_gateway_health({"m1": ok(), "m2": ok(A[:7])}).ok


def test_mismatch_minority_flagged():
    r = compare_gateway_health({"m1": ok(), "m2": ok(), "m3": ok(B)})
    assert not r.ok
    assert rules(r) == [("m3", RULE_SHA_MISMATCH)]


def test_tie_is_deterministic():
    r = compare_gateway_health({"m2": ok(B), "m1": ok(A)})
    assert r.expected_sha == A
    assert rules(r) == [("m2", RULE_SHA_MISMATCH)]


def test_expected_sha_overrides():
    r = compare_gateway_health({"m1": ok(), "m2": ok()}, expected_sha=B)
    assert rules(r) == [("m1", RULE_SHA_MISMATCH), ("m2", RULE_SHA_MISMATCH)]


def test_not_ready_and_unhealthy():
    r = compare_gateway_health(
        {"m1": {"release_sha": A, "ready": False, "healthy": False}, "m2": {"sha": A}}
    )
    assert rules(r) == [("m1", RULE_NOT_READY), ("m1", RULE_NOT_READY), ("m2", RULE_NOT_READY)]


def test_truthy_non_bool_is_not_ready():
    assert not compare_gateway_health({"m1": {"release_sha": A, "ready": "yes"}}).ok


def test_invalid_sha_and_payload():
    r = compare_gateway_health({"m1": ok(), "m2": ok("zzz"), "m3": "oops", "m4": ok(5)})
    assert rules(r) == [
        ("m2", RULE_INVALID_SHA),
        ("m3", RULE_INVALID_PAYLOAD),
        ("m4", RULE_INVALID_SHA),
    ]


def test_all_invalid_has_no_baseline():
    r = compare_gateway_health({"m1": {}})
    assert r.expected_sha is None and not r.ok


def test_input_errors():
    with pytest.raises(TypeError):
        compare_gateway_health([ok()])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compare_gateway_health({})
    with pytest.raises(ValueError):
        compare_gateway_health({"m1": ok()}, expected_sha="nothex")


def test_messages_do_not_leak_raw_values():
    r = compare_gateway_health({"m1": ok("secret-token")})
    assert all("secret" not in f.message for f in r.findings)


def test_deterministic_order():
    a = compare_gateway_health({"m2": ok(B), "m1": {"ready": False}})
    b = compare_gateway_health({"m1": {"ready": False}, "m2": ok(B)})
    assert a == b
