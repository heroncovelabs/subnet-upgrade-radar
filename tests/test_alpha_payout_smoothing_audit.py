import math

import pytest

from subnet_upgrade_radar.alpha_payout_smoothing_audit import (
    DEFAULT_TOLERANCE,
    FINDING_CODES,
    SMOOTHED_WINDOW_INDEX,
    WeightFinding,
    audit_payout_smoothing,
    render_audit_markdown,
)

CLEAN_WINDOWS = [
    {"hk-a": 0.5, "hk-b": 0.5},
    {"hk-a": 0.25, "hk-b": 0.25, "hk-c": 0.5},
    {"hk-a": 0.1, "hk-b": 0.2, "hk-c": 0.3, "hk-d": 0.4},
]


def test_clean_schedule_passes_and_smooths_over_horizon():
    report = audit_payout_smoothing(CLEAN_WINDOWS, horizon=2)
    assert report.passed
    assert report.findings == ()
    assert [audit.window_index for audit in report.windows] == [1, 2]
    assert [audit.miner_count for audit in report.windows] == [3, 4]
    assert report.smoothed is not None and report.smoothed.passed
    assert report.smoothed.window_index == SMOOTHED_WINDOW_INDEX
    assert report.smoothed_weights == (
        ("hk-a", 0.175),
        ("hk-b", 0.225),
        ("hk-c", 0.4),
        ("hk-d", 0.2),
    )
    assert math.isclose(report.smoothed.weight_sum, 1.0)


def test_only_trailing_horizon_is_audited():
    windows = [{"hk-a": -1.0}] + CLEAN_WINDOWS
    assert audit_payout_smoothing(windows, horizon=3).passed
    assert not audit_payout_smoothing(windows, horizon=4).passed


def test_float_rounding_within_tolerance_passes():
    report = audit_payout_smoothing([{"hk-a": 0.1, "hk-b": 0.2, "hk-c": 0.7}], horizon=1)
    assert report.passed
    assert report.tolerance == DEFAULT_TOLERANCE


def test_integer_weight_accepted():
    report = audit_payout_smoothing([{"hk-a": 1}], horizon=1)
    assert report.passed
    assert report.smoothed_weights == (("hk-a", 1.0),)


def test_sum_mismatch_reported():
    report = audit_payout_smoothing([{"hk-a": 0.6, "hk-b": 0.6}], horizon=1)
    assert not report.passed
    assert report.findings == (
        WeightFinding(0, "", "sum_mismatch", "weights sum to 1.2, expected 1.0"),
    )
    assert report.windows[0].weight_sum == pytest.approx(1.2)
    assert report.smoothed is None
    assert report.smoothed_weights == ()


def test_custom_tolerance_allows_small_drift():
    windows = [{"hk-a": 0.5, "hk-b": 0.5001}]
    assert not audit_payout_smoothing(windows, horizon=1).passed
    assert audit_payout_smoothing(windows, horizon=1, tolerance=1e-3).passed


def test_nan_weight_reported_without_sum():
    report = audit_payout_smoothing([{"hk-b": 1.0, "hk-a": float("nan")}], horizon=1)
    assert [finding.code for finding in report.findings] == ["nan_weight"]
    assert report.findings[0].miner == "hk-a"
    assert report.windows[0].weight_sum is None


def test_infinite_weights_reported():
    report = audit_payout_smoothing(
        [{"hk-a": float("inf"), "hk-b": float("-inf")}], horizon=1
    )
    assert [(f.miner, f.code) for f in report.findings] == [
        ("hk-a", "infinite_weight"),
        ("hk-b", "infinite_weight"),
    ]


def test_negative_weight_reported_even_when_sum_is_one():
    report = audit_payout_smoothing([{"hk-a": 1.5, "hk-b": -0.5}], horizon=1)
    assert [(f.miner, f.code) for f in report.findings] == [("hk-b", "negative_weight")]


def test_negative_zero_is_not_negative():
    assert audit_payout_smoothing([{"hk-a": 1.0, "hk-b": -0.0}], horizon=1).passed


def test_empty_window_reported():
    report = audit_payout_smoothing([CLEAN_WINDOWS[0], {}], horizon=2)
    assert [(f.window_index, f.code) for f in report.findings] == [(1, "empty_window")]
    assert report.windows[1].miner_count == 0
    assert report.smoothed is None


def test_findings_ordered_by_window_then_miner():
    windows = [
        {"hk-z": -0.1, "hk-a": float("nan")},
        {"hk-b": 0.3},
    ]
    report = audit_payout_smoothing(windows, horizon=2)
    assert [(f.window_index, f.miner, f.code) for f in report.findings] == [
        (0, "hk-a", "nan_weight"),
        (0, "hk-z", "negative_weight"),
        (1, "", "sum_mismatch"),
    ]
    assert {f.code for f in report.findings} <= set(FINDING_CODES)


def test_audit_is_deterministic_regardless_of_key_order():
    forward = audit_payout_smoothing([{"hk-a": 0.4, "hk-b": 0.6}], horizon=1)
    backward = audit_payout_smoothing([{"hk-b": 0.6, "hk-a": 0.4}], horizon=1)
    assert forward == backward


def test_input_is_not_mutated():
    windows = [dict(window) for window in CLEAN_WINDOWS]
    audit_payout_smoothing(windows, horizon=3)
    assert windows == CLEAN_WINDOWS


@pytest.mark.parametrize(
    "windows",
    ["hk-a", b"hk-a", {"hk-a": 1.0}, 42, None],
)
def test_non_sequence_schedule_rejected(windows):
    with pytest.raises(TypeError):
        audit_payout_smoothing(windows, horizon=1)


def test_non_mapping_window_rejected():
    with pytest.raises(TypeError, match="window 0 must be a mapping"):
        audit_payout_smoothing([[("hk-a", 1.0)]], horizon=1)


@pytest.mark.parametrize("miner", [7, "", "   ", None])
def test_invalid_miner_key_rejected(miner):
    with pytest.raises(TypeError, match="invalid miner key"):
        audit_payout_smoothing([{miner: 1.0}], horizon=1)


@pytest.mark.parametrize("weight", [True, "0.5", None, [1.0]])
def test_non_numeric_weight_rejected(weight):
    with pytest.raises(TypeError, match="must be a number"):
        audit_payout_smoothing([{"hk-a": weight}], horizon=1)


@pytest.mark.parametrize("horizon", [1.0, "1", True, None])
def test_non_integer_horizon_rejected(horizon):
    with pytest.raises(TypeError, match="horizon must be an int"):
        audit_payout_smoothing(CLEAN_WINDOWS, horizon=horizon)


@pytest.mark.parametrize("horizon", [0, -1, 4])
def test_out_of_range_horizon_rejected(horizon):
    with pytest.raises(ValueError, match="horizon"):
        audit_payout_smoothing(CLEAN_WINDOWS, horizon=horizon)


def test_empty_schedule_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        audit_payout_smoothing([], horizon=1)


@pytest.mark.parametrize("tolerance", [-1e-9, float("nan"), float("inf")])
def test_invalid_tolerance_value_rejected(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        audit_payout_smoothing(CLEAN_WINDOWS, horizon=1, tolerance=tolerance)


@pytest.mark.parametrize("tolerance", ["0.1", True, None])
def test_invalid_tolerance_type_rejected(tolerance):
    with pytest.raises(TypeError, match="tolerance"):
        audit_payout_smoothing(CLEAN_WINDOWS, horizon=1, tolerance=tolerance)


def test_markdown_for_passing_report():
    report = audit_payout_smoothing(CLEAN_WINDOWS, horizon=3)
    assert render_audit_markdown(report) == (
        "## Payout smoothing audit: PASS\n"
        "\n"
        "- Horizon: 3 window(s)\n"
        "- Tolerance: 1e-09\n"
        "- Findings: 0\n"
        "\n"
        "-- The Ormas team\n"
    )


def test_markdown_lists_findings():
    report = audit_payout_smoothing([{"hk-a": -0.5, "hk-b": 1.0}], horizon=1)
    assert render_audit_markdown(report) == (
        "## Payout smoothing audit: FAIL\n"
        "\n"
        "- Horizon: 1 window(s)\n"
        "- Tolerance: 1e-09\n"
        "- Findings: 2\n"
        "\n"
        "| Window | Miner | Code | Detail |\n"
        "| --- | --- | --- | --- |\n"
        "| 0 | hk-a | negative_weight | hk-a weight -0.5 is negative |\n"
        "| 0 | - | sum_mismatch | weights sum to 0.5, expected 1.0 |\n"
        "\n"
        "-- The Ormas team\n"
    )
