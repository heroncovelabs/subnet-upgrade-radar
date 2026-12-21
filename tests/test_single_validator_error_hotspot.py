import json

import pytest

from subnet_upgrade_radar.single_validator_error_hotspot import (
    DEFAULT_MIN_STREAK,
    ErrorHotspotFinding,
    detectSingleValidatorErrorHotspots,
    formatErrorHotspotReport,
)


def _d(seat, slot, outcome, repo="public repo"):
    return {"seat": seat, "slot": slot, "repo": repo, "outcome": outcome}


def test_no_decisions_yields_no_findings():
    assert detectSingleValidatorErrorHotspots([]) == []


def test_healthy_decisions_yield_no_findings():
    decisions = [_d("seat-a", f"s{i}", "graded") for i in range(5)]
    decisions.append(_d("seat-b", "s9", "rejected"))
    assert detectSingleValidatorErrorHotspots(decisions) == []


def test_streak_below_threshold_is_ignored():
    decisions = [
        _d("seat-a", "s1", "error"),
        _d("seat-a", "s2", "error"),
        _d("seat-a", "s3", "graded"),
    ]
    assert DEFAULT_MIN_STREAK == 3
    assert detectSingleValidatorErrorHotspots(decisions) == []


def test_isolated_streak_strands_slots():
    decisions = [
        _d("seat-a", "s1", "error"),
        _d("seat-b", "s9", "graded"),
        _d("seat-a", "s2", "error", repo="private repo"),
        _d("seat-a", "s3", "error"),
    ]
    assert detectSingleValidatorErrorHotspots(decisions) == [
        ErrorHotspotFinding(
            seat="seat-a",
            streak=3,
            first_position=0,
            last_position=3,
            error_slots=("s1", "s2", "s3"),
            stranded_slots=("s1", "s2", "s3"),
            stranded_public_repo=2,
            stranded_private_repo=1,
            isolated=True,
            severity="critical",
            detail=(
                "Validator seat seat-a returned 3 consecutive error decisions "
                "(positions 0-3, isolated to this seat); 3 grading slots stranded "
                "(2 public repo, 1 private repo)."
            ),
        )
    ]


def test_slots_recovered_by_other_seat_are_not_stranded():
    decisions = [
        _d("seat-a", "s1", "error"),
        _d("seat-a", "s2", "error"),
        _d("seat-a", "s3", "error"),
        _d("seat-b", "s1", "graded"),
        _d("seat-b", "s2", "rejected"),
    ]
    [finding] = detectSingleValidatorErrorHotspots(decisions)
    assert finding.stranded_slots == ("s3",)
    assert finding.severity == "critical"


def test_fully_recovered_streak_is_warning():
    decisions = [_d("seat-a", f"s{i}", "error") for i in range(3)]
    decisions += [_d("seat-b", f"s{i}", "graded") for i in range(3)]
    [finding] = detectSingleValidatorErrorHotspots(decisions)
    assert finding.stranded_slots == ()
    assert finding.severity == "warning"
    assert "0 grading slots stranded" in finding.detail


def test_earlier_grade_does_not_rescue_later_error():
    decisions = [
        _d("seat-b", "s1", "graded"),
        _d("seat-a", "s1", "error"),
        _d("seat-a", "s2", "error"),
        _d("seat-a", "s3", "error"),
    ]
    [finding] = detectSingleValidatorErrorHotspots(decisions)
    assert finding.stranded_slots == ("s1", "s2", "s3")


def test_success_resets_streak():
    decisions = [
        _d("seat-a", "s1", "error"),
        _d("seat-a", "s2", "error"),
        _d("seat-a", "s3", "graded"),
        _d("seat-a", "s4", "error"),
        _d("seat-a", "s5", "error"),
    ]
    assert detectSingleValidatorErrorHotspots(decisions) == []


def test_other_seat_errors_mark_streak_not_isolated():
    decisions = [
        _d("seat-a", "s1", "error"),
        _d("seat-b", "s7", "error"),
        _d("seat-a", "s2", "error"),
        _d("seat-a", "s3", "error"),
    ]
    [finding] = detectSingleValidatorErrorHotspots(decisions)
    assert finding.isolated is False
    assert "overlapping errors from other seats" in finding.detail


def test_multiple_streaks_are_sorted_deterministically():
    decisions = [
        _d("seat-b", "b1", "error"),
        _d("seat-b", "b2", "error"),
        _d("seat-b", "b3", "error"),
        _d("seat-c", "b1", "graded"),
        _d("seat-c", "b2", "graded"),
        _d("seat-c", "b3", "graded"),
        _d("seat-a", "a1", "error"),
        _d("seat-a", "a2", "error"),
        _d("seat-a", "a3", "error"),
        _d("seat-z", "z1", "error"),
        _d("seat-z", "z2", "error"),
        _d("seat-z", "z3", "error"),
        _d("seat-z", "z4", "error"),
        _d("seat-z", "z5", "graded"),
        _d("seat-z", "z6", "error"),
        _d("seat-z", "z7", "error"),
        _d("seat-z", "z8", "error"),
    ]
    findings = detectSingleValidatorErrorHotspots(decisions)
    assert [(f.seat, f.streak, f.severity) for f in findings] == [
        ("seat-z", 4, "critical"),
        ("seat-a", 3, "critical"),
        ("seat-z", 3, "critical"),
        ("seat-b", 3, "warning"),
    ]
    assert detectSingleValidatorErrorHotspots(list(decisions)) == findings


def test_custom_min_streak():
    decisions = [_d("seat-a", "s1", "error")]
    [finding] = detectSingleValidatorErrorHotspots(decisions, minStreak=1)
    assert finding.streak == 1
    assert detectSingleValidatorErrorHotspots(decisions, minStreak=2) == []


def test_accepts_generator_input():
    decisions = (_d("seat-a", f"s{i}", "error") for i in range(3))
    assert len(detectSingleValidatorErrorHotspots(decisions)) == 1


def test_to_dict_and_json_round_trip():
    decisions = [_d("seat-a", f"s{i}", "error") for i in range(3)]
    [finding] = detectSingleValidatorErrorHotspots(decisions)
    data = finding.to_dict()
    assert data["stranded_slots"] == ["s0", "s1", "s2"]
    assert json.loads(finding.to_json()) == data


@pytest.mark.parametrize("bad", ["text", b"bytes", {"seat": "a"}, 42, None])
def test_rejects_non_iterable_input(bad):
    with pytest.raises(TypeError):
        detectSingleValidatorErrorHotspots(bad)


def test_rejects_non_mapping_record():
    with pytest.raises(TypeError, match="decision 0 must be a mapping"):
        detectSingleValidatorErrorHotspots([("seat-a", "s1")])


def test_rejects_missing_field():
    with pytest.raises(ValueError, match="missing outcome"):
        detectSingleValidatorErrorHotspots([{"seat": "a", "slot": "s1", "repo": "public repo"}])


@pytest.mark.parametrize("field", ["seat", "slot", "repo", "outcome"])
def test_rejects_non_string_field(field):
    record = _d("seat-a", "s1", "error")
    record[field] = 7
    with pytest.raises(TypeError, match=field):
        detectSingleValidatorErrorHotspots([record])


@pytest.mark.parametrize("field", ["seat", "slot"])
def test_rejects_empty_field(field):
    record = _d("seat-a", "s1", "error")
    record[field] = "  "
    with pytest.raises(ValueError, match="non-empty"):
        detectSingleValidatorErrorHotspots([record])


def test_rejects_unknown_outcome():
    with pytest.raises(ValueError, match="unknown outcome"):
        detectSingleValidatorErrorHotspots([_d("seat-a", "s1", "timeout")])


def test_rejects_unknown_repo_kind():
    with pytest.raises(ValueError, match="public repo"):
        detectSingleValidatorErrorHotspots([_d("seat-a", "s1", "error", repo="shared repo")])


def test_rejects_slot_under_both_repo_kinds():
    decisions = [
        _d("seat-a", "s1", "error", repo="public repo"),
        _d("seat-b", "s1", "graded", repo="private repo"),
    ]
    with pytest.raises(ValueError, match="both public repo and private repo"):
        detectSingleValidatorErrorHotspots(decisions)


@pytest.mark.parametrize("bad", [True, 2.0, "3"])
def test_rejects_non_int_min_streak(bad):
    with pytest.raises(TypeError):
        detectSingleValidatorErrorHotspots([], minStreak=bad)


@pytest.mark.parametrize("bad", [0, -1])
def test_rejects_min_streak_below_one(bad):
    with pytest.raises(ValueError):
        detectSingleValidatorErrorHotspots([], minStreak=bad)


def test_report_lists_findings_and_is_signed():
    decisions = [_d("seat-a", f"s{i}", "error") for i in range(3)]
    findings = detectSingleValidatorErrorHotspots(decisions)
    report = formatErrorHotspotReport(findings)
    assert report.startswith("# Single-validator error hotspots\n")
    assert f"- **critical**: {findings[0].detail}" in report
    assert report.endswith("-- The Ormas team\n")


def test_empty_report_is_signed():
    report = formatErrorHotspotReport([])
    assert "No validator seat exceeded" in report
    assert report.endswith("-- The Ormas team\n")


def test_report_rejects_foreign_objects():
    with pytest.raises(TypeError):
        formatErrorHotspotReport([{"seat": "seat-a"}])
