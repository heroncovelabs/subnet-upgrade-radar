import pytest

from subnet_upgrade_radar.sdk_version_matrix import (
    STATUS_INVALID_VERSION,
    STATUS_OK,
    STATUS_UNKNOWN_SDK,
    STATUS_UNSUPPORTED_RUNTIME,
    EnvironmentFinding,
    MatrixRule,
    SdkVersionMatrix,
    check_environments,
    parse_version,
)

ROWS = [
    {"sdk": ">=8.0.0,<9.0.0", "min_spec_version": 200, "max_spec_version": 505},
    {"sdk": ">=9.0.0,<9.5", "min_spec_version": 500, "max_spec_version": 507},
    {"sdk": ">=9.5.0", "min_spec_version": 506},
]


@pytest.fixture
def matrix():
    return SdkVersionMatrix.from_rows(ROWS)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("9.1.2", (9, 1, 2)),
        ("v9.1.2", (9, 1, 2)),
        (" 9.1 ", (9, 1, 0)),
        ("10.0.07", (10, 0, 7)),
    ],
)
def test_parse_version_valid(text, expected):
    assert parse_version(text) == expected


@pytest.mark.parametrize("text", ["", "9", "9.1.2.3", "9.x.0", "9.1.2rc1", "latest", None, 9])
def test_parse_version_invalid(text):
    with pytest.raises(ValueError):
        parse_version(text)


def test_versions_compare_numerically_not_lexically():
    assert parse_version("9.10.0") > parse_version("9.9.0")


@pytest.mark.parametrize(
    "spec, version, expected",
    [
        (">=9.0.0,<9.5", "9.4.99", True),
        (">=9.0.0,<9.5", "9.5.0", False),
        (">=9.0.0,<9.5", "8.9.9", False),
        (">9.0.0", "9.0.0", False),
        (">9.0.0", "9.0.1", True),
        ("<=9.0", "9.0.0", True),
        ("==9.1.0", "9.1.0", True),
        ("9.1.0", "9.1.1", False),
        ("!=9.1.0", "9.1.1", True),
        ("!=9.1.0", "9.1.0", False),
        ("*", "0.0.1", True),
        ("", "99.0.0", True),
        (" >= 9.0.0 , < 10.0 ", "9.9.9", True),
    ],
)
def test_rule_specifier_matching(spec, version, expected):
    rule = MatrixRule(spec, 0)
    assert rule.matches_sdk(parse_version(version)) is expected


@pytest.mark.parametrize("spec", [">=9.0.0,", "~=9.0", ">= nine", ">=9.0.0 <10.0", "<10", None])
def test_rule_rejects_invalid_specifier(spec):
    with pytest.raises(ValueError):
        MatrixRule(spec, 0)


@pytest.mark.parametrize(
    "low, high",
    [(-1, None), (True, None), ("505", None), (506, 505), (500, -2), (500, 1.5)],
)
def test_rule_rejects_invalid_spec_window(low, high):
    with pytest.raises(ValueError):
        MatrixRule(">=9.0.0", low, high)


def test_rule_spec_window_bounds_are_inclusive():
    bounded = MatrixRule("*", 500, 507)
    assert [bounded.covers_spec(v) for v in (499, 500, 507, 508)] == [False, True, True, False]
    open_ended = MatrixRule("*", 506)
    assert open_ended.covers_spec(10_000) and not open_ended.covers_spec(505)


def test_rule_is_frozen():
    rule = MatrixRule("*", 1)
    with pytest.raises(AttributeError):
        rule.min_spec_version = 2  # type: ignore[misc]


def test_matrix_rejects_non_rule_entries():
    with pytest.raises(TypeError):
        SdkVersionMatrix([{"sdk": "*", "min_spec_version": 1}])


@pytest.mark.parametrize("row", [{"min_spec_version": 1}, ["*", 1], {"sdk": "*"}])
def test_from_rows_rejects_malformed_rows(row):
    with pytest.raises(ValueError):
        SdkVersionMatrix.from_rows([row])


def test_rules_for_returns_matching_rules_in_order(matrix):
    assert [r.sdk_spec for r in matrix.rules_for("9.5.0")] == [">=9.5.0"]
    assert matrix.rules_for("7.4.0") == []
    overlapping = SdkVersionMatrix([MatrixRule(">=9.0", 500, 505), MatrixRule("<10.0", 506, 506)])
    assert [r.max_spec_version for r in overlapping.rules_for("9.2.0")] == [505, 506]


@pytest.mark.parametrize(
    "sdk, spec, expected",
    [
        ("8.5.1", 505, True),
        ("8.5.1", 506, False),
        ("9.4.0", 507, True),
        ("9.4.0", 508, False),
        ("9.6.0", 508, True),
        ("9.6.0", 505, False),
        ("7.0.0", 505, False),
    ],
)
def test_is_compatible(matrix, sdk, spec, expected):
    assert matrix.is_compatible(sdk, spec) is expected


def test_is_compatible_uses_any_matching_rule():
    overlapping = SdkVersionMatrix([MatrixRule(">=9.0", 500, 505), MatrixRule("<10.0", 506, 506)])
    assert overlapping.is_compatible("9.2.0", 506)
    assert not overlapping.is_compatible("10.0.0", 506)


def test_is_compatible_rejects_bad_inputs(matrix):
    with pytest.raises(ValueError):
        matrix.is_compatible("nine", 505)
    with pytest.raises(ValueError):
        matrix.is_compatible("9.0.0", -1)


def test_check_environments_flags_mismatches(matrix):
    envs = [
        {"name": "val-b", "role": "validator", "sdk_version": "8.5.1"},
        {"name": "val-a", "role": "validator", "sdk_version": "9.6.0"},
        {"name": "miner-1", "role": "miner", "sdk_version": "9.4.2"},
        {"name": "miner-2", "role": "miner", "sdk_version": "6.12.0"},
        {"name": " miner-3 ", "role": "miner", "sdk_version": "9.x"},
    ]
    findings = check_environments(matrix, 507, envs)
    assert [(f.role, f.name, f.status, f.severity) for f in findings] == [
        ("miner", "miner-1", STATUS_OK, "info"),
        ("miner", "miner-2", STATUS_UNKNOWN_SDK, "warning"),
        ("miner", "miner-3", STATUS_INVALID_VERSION, "breaking"),
        ("validator", "val-a", STATUS_OK, "info"),
        ("validator", "val-b", STATUS_UNSUPPORTED_RUNTIME, "breaking"),
    ]
    assert [f.name for f in findings if f.is_mismatch] == ["miner-2", "miner-3", "val-b"]
    assert all(f.spec_version == 507 for f in findings)


def test_check_environments_finding_contents(matrix):
    [finding] = check_environments(
        matrix, 508, [{"name": "val-a", "role": "validator", "sdk_version": "9.4.0"}]
    )
    assert finding == EnvironmentFinding(
        name="val-a",
        role="validator",
        sdk_version="9.4.0",
        spec_version=508,
        status=STATUS_UNSUPPORTED_RUNTIME,
        severity="breaking",
        message="validator val-a: bittensor 9.4.0 does not support spec_version 508.",
    )


def test_check_environments_missing_sdk_version_is_invalid(matrix):
    [finding] = check_environments(matrix, 507, [{"name": "m", "role": "miner"}])
    assert finding.status == STATUS_INVALID_VERSION
    assert finding.is_mismatch


def test_check_environments_is_deterministic(matrix):
    envs = [
        {"name": n, "role": r, "sdk_version": v}
        for n, r, v in [("b", "miner", "9.0.0"), ("a", "validator", "8.0.0"), ("a", "miner", "9.9.9")]
    ]
    assert check_environments(matrix, 506, envs) == check_environments(matrix, 506, envs[::-1])


def test_check_environments_empty_inputs(matrix):
    assert check_environments(matrix, 507, []) == []
    [finding] = check_environments(
        SdkVersionMatrix([]), 507, [{"name": "v", "role": "validator", "sdk_version": "9.0.0"}]
    )
    assert finding.status == STATUS_UNKNOWN_SDK


@pytest.mark.parametrize(
    "env",
    [
        "val-a",
        {"role": "validator", "sdk_version": "9.0.0"},
        {"name": "  ", "role": "validator", "sdk_version": "9.0.0"},
        {"name": "v", "role": "subtensor", "sdk_version": "9.0.0"},
        {"name": "v", "sdk_version": "9.0.0"},
    ],
)
def test_check_environments_rejects_malformed_environment(matrix, env):
    with pytest.raises(ValueError):
        check_environments(matrix, 507, [env])


@pytest.mark.parametrize("spec", [-1, True, "507", None])
def test_check_environments_rejects_invalid_spec_version(matrix, spec):
    with pytest.raises(ValueError):
        check_environments(matrix, spec, [{"name": "v", "role": "validator", "sdk_version": "9.0.0"}])
