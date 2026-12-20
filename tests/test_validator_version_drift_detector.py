import json

import pytest

from subnet_upgrade_radar.validator_version_drift_detector import (
    DRIFT_SEVERITY,
    VersionDriftFinding,
    detectValidatorVersionDrift,
)


def _v(hotkey, version):
    return {"hotkey": hotkey, "version": version}


def test_all_validators_in_sync_yields_no_findings():
    validators = [_v("hk-a", "2.1.0"), _v("hk-b", "v2.1.0"), _v("hk-c", "2.1.0+build.7")]
    assert detectValidatorVersionDrift(validators, "2.1.0") == []


def test_empty_snapshot_yields_no_findings():
    assert detectValidatorVersionDrift([], "1.0.0") == []


def test_lagging_validator_reports_minor_drift():
    findings = detectValidatorVersionDrift([_v("hk-a", "2.0.3"), _v("hk-b", "2.1.0")], "2.1.0")
    assert findings == [
        VersionDriftFinding(
            hotkey="hk-a",
            version="2.0.3",
            expected_version="2.1.0",
            kind="lagging",
            drift="minor",
            severity="warning",
            detail="Validator hk-a runs 2.0.3, behind expected 2.1.0 (minor).",
        )
    ]


def test_validator_ahead_of_expected_is_diverging():
    [finding] = detectValidatorVersionDrift([_v("hk-a", "3.0.0")], "2.1.0")
    assert finding.kind == "diverging"
    assert finding.drift == "major"
    assert finding.severity == "critical"
    assert finding.detail == "Validator hk-a runs 3.0.0, ahead of expected 2.1.0 (major)."


@pytest.mark.parametrize(
    ("version", "kind", "drift", "severity"),
    [
        ("1.9.9", "lagging", "major", "critical"),
        ("2.0.0", "lagging", "minor", "warning"),
        ("2.1.0", "lagging", "patch", "info"),
        ("2.1.1-rc.1", "lagging", "prerelease", "info"),
        ("2.1.2", "diverging", "patch", "info"),
        ("2.2.0", "diverging", "minor", "warning"),
        ("2.1.1-rc.1+meta", "lagging", "prerelease", "info"),
    ],
)
def test_drift_classification(version, kind, drift, severity):
    [finding] = detectValidatorVersionDrift([_v("hk", version)], "2.1.1")
    assert (finding.kind, finding.drift, finding.severity) == (kind, drift, severity)


def test_prerelease_expected_version_and_final_release_is_diverging():
    [finding] = detectValidatorVersionDrift([_v("hk", "1.0.0")], "1.0.0-beta.2")
    assert (finding.kind, finding.drift) == ("diverging", "prerelease")


@pytest.mark.parametrize("version", ["", "latest", "1.2", "1.02.0", "  "])
def test_unparseable_version_is_critical_divergence(version):
    [finding] = detectValidatorVersionDrift([_v("hk", version)], "1.0.0")
    assert finding.kind == "diverging"
    assert finding.drift == "unparseable"
    assert finding.severity == "critical"
    assert finding.version == version
    assert finding.detail == (
        f"Validator hk reports unparseable version {version!r}; expected 1.0.0."
    )


def test_findings_ordered_by_severity_then_hotkey_independent_of_input_order():
    validators = [
        _v("zeta", "1.5.0-rc.1"),
        _v("alpha", "1.5.1"),
        _v("mu", "0.9.0"),
        _v("beta", "1.3.0"),
        _v("delta", "nightly"),
        _v("ok", "1.5.0"),
    ]
    expected_order = ["delta", "mu", "beta", "alpha", "zeta"]
    forward = detectValidatorVersionDrift(validators, "1.5.0")
    backward = detectValidatorVersionDrift(list(reversed(validators)), "1.5.0")
    assert [f.hotkey for f in forward] == expected_order
    assert forward == backward


def test_accepts_generator_input():
    gen = (_v(f"hk-{i}", f"1.{i}.0") for i in range(3))
    assert [f.hotkey for f in detectValidatorVersionDrift(gen, "1.2.0")] == ["hk-0", "hk-1"]


def test_finding_serialization_is_stable():
    [finding] = detectValidatorVersionDrift([_v("hk", "1.0.0")], "1.0.1")
    assert finding.to_dict() == {
        "hotkey": "hk",
        "version": "1.0.0",
        "expected_version": "1.0.1",
        "kind": "lagging",
        "drift": "patch",
        "severity": "info",
        "detail": "Validator hk runs 1.0.0, behind expected 1.0.1 (patch).",
    }
    assert json.loads(finding.to_json()) == finding.to_dict()
    assert finding.to_json() == json.dumps(finding.to_dict(), sort_keys=True)


def test_finding_is_immutable():
    [finding] = detectValidatorVersionDrift([_v("hk", "1.0.0")], "1.0.1")
    with pytest.raises(AttributeError):
        finding.kind = "diverging"


def test_severity_table_covers_every_drift():
    assert set(DRIFT_SEVERITY) == {"major", "minor", "patch", "prerelease", "unparseable"}


@pytest.mark.parametrize("expected", ["", "1.0", "latest"])
def test_invalid_expected_version_raises_value_error(expected):
    with pytest.raises(ValueError):
        detectValidatorVersionDrift([_v("hk", "1.0.0")], expected)


def test_non_string_expected_version_raises_type_error():
    with pytest.raises(TypeError):
        detectValidatorVersionDrift([_v("hk", "1.0.0")], 100)


@pytest.mark.parametrize("validators", ["hk", {"hotkey": "hk", "version": "1.0.0"}, 42, None])
def test_non_iterable_or_mapping_snapshot_raises_type_error(validators):
    with pytest.raises(TypeError):
        detectValidatorVersionDrift(validators, "1.0.0")


def test_non_mapping_record_raises_type_error():
    with pytest.raises(TypeError):
        detectValidatorVersionDrift([("hk", "1.0.0")], "1.0.0")


@pytest.mark.parametrize("record", [{"hotkey": "hk"}, {"version": "1.0.0"}])
def test_missing_fields_raise_value_error(record):
    with pytest.raises(ValueError, match="'hotkey' and 'version'"):
        detectValidatorVersionDrift([record], "1.0.0")


@pytest.mark.parametrize("hotkey", ["", "   ", None, 7])
def test_invalid_hotkey_raises_value_error(hotkey):
    with pytest.raises(ValueError, match="hotkey"):
        detectValidatorVersionDrift([_v(hotkey, "1.0.0")], "1.0.0")


def test_duplicate_hotkey_raises_value_error():
    with pytest.raises(ValueError, match="duplicate"):
        detectValidatorVersionDrift([_v("hk", "1.0.0"), _v("hk", "1.0.1")], "1.0.0")


@pytest.mark.parametrize("version", [None, 1.0, 100])
def test_non_string_version_raises_type_error(version):
    with pytest.raises(TypeError, match="version of 'hk'"):
        detectValidatorVersionDrift([_v("hk", version)], "1.0.0")


def test_input_records_are_not_mutated():
    validators = [_v("hk-a", "1.0.0"), _v("hk-b", "bad")]
    snapshot = [dict(record) for record in validators]
    detectValidatorVersionDrift(validators, "1.1.0")
    assert validators == snapshot
