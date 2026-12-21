"""Unit tests for the PostgreSQL branch inventory retention auditor.

Covers the public repo and private repo inventory exports through the same
pure-stdlib API. Graded expectations pin exact classification boundaries,
ordering, summary totals and rendered Markdown text.
"""

from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.neon_branch_inventory_auditor import (
    BRANCH_KINDS,
    DEFAULT_RETENTION_DAYS,
    FLAG_PROTECTED_STALE,
    FLAG_STALE,
    MAX_RETENTION_DAYS,
    SIGNATURE,
    STATUS_ACTIVE,
    STATUS_STALE,
    BranchAssessment,
    InventoryError,
    InventoryReport,
    RetentionPolicy,
    _markdown_cell,
    audit_branch_inventory,
    render_audit_markdown,
    summarize_inventory,
)

NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)


def _days_ago(days):
    return NOW - timedelta(days=days)


def _branch(branch_id="br-1", **extra):
    record = {
        "branch_id": branch_id,
        "project_id": "proj-staging",
        "kind": "ephemeral",
        "created_at": _days_ago(1),
    }
    record.update(extra)
    return record


# --- RetentionPolicy -------------------------------------------------------


def test_default_policy_windows():
    policy = RetentionPolicy()
    assert policy.ephemeral_retention_days == DEFAULT_RETENTION_DAYS
    assert policy.window_for("ephemeral") == DEFAULT_RETENTION_DAYS
    assert policy.window_for("staging") == 30
    assert policy.window_for("rehearsal") == 30
    assert policy.window_for("persistent") is None
    assert policy.window_for("anything-else") == DEFAULT_RETENTION_DAYS


def test_window_for_override_beats_policy_default():
    policy = RetentionPolicy(ephemeral_retention_days=7)
    assert policy.window_for("ephemeral", 3) == 3
    assert policy.window_for("persistent", 3) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ephemeral_retention_days": 0},
        {"ephemeral_retention_days": -1},
        {"staging_retention_days": 0},
        {"rehearsal_retention_days": True},
        {"default_retention_days": 1.5},
        {"ephemeral_retention_days": MAX_RETENTION_DAYS + 1},
    ],
)
def test_policy_rejects_invalid_windows(kwargs):
    with pytest.raises(ValueError):
        RetentionPolicy(**kwargs)


def test_policy_to_dict_is_deterministic():
    policy = RetentionPolicy(ephemeral_retention_days=5)
    assert policy.to_dict() == {
        "ephemeral_retention_days": 5,
        "staging_retention_days": 30,
        "rehearsal_retention_days": 30,
        "default_retention_days": DEFAULT_RETENTION_DAYS,
    }


# --- Classification boundaries --------------------------------------------


def test_branch_exactly_at_window_is_active():
    out = audit_branch_inventory([_branch(created_at=_days_ago(14))], now=NOW)
    (b,) = out.branches
    assert b.status == STATUS_ACTIVE
    assert b.age_days == 14
    assert b.days_overdue == 0
    assert b.flags == ()


def test_branch_one_second_past_window_is_stale():
    created = NOW - timedelta(days=14, seconds=1)
    out = audit_branch_inventory([_branch(created_at=created)], now=NOW)
    (b,) = out.branches
    assert b.status == STATUS_STALE
    assert b.age_days == 14
    assert b.days_overdue == 1  # overdue is rounded up to whole days
    assert b.flags == (FLAG_STALE,)


def test_branch_well_past_window_reports_days_overdue():
    out = audit_branch_inventory([_branch(created_at=_days_ago(20))], now=NOW)
    (b,) = out.branches
    assert b.status == STATUS_STALE
    assert b.days_overdue == 6


def test_persistent_branch_never_stale():
    out = audit_branch_inventory(
        [_branch(created_at=_days_ago(5000), kind="persistent")], now=NOW
    )
    (b,) = out.branches
    assert b.status == STATUS_ACTIVE
    assert b.retention_days is None
    assert b.days_overdue == 0


def test_per_branch_retention_override():
    out = audit_branch_inventory(
        [_branch(created_at=_days_ago(5), retention_days=3)], now=NOW
    )
    (b,) = out.branches
    assert b.retention_days == 3
    assert b.status == STATUS_STALE
    assert b.days_overdue == 2


def test_last_activity_extends_retention_clock():
    record = _branch(created_at=_days_ago(40), last_activity_at=_days_ago(2))
    (b,) = audit_branch_inventory([record], now=NOW).branches
    assert b.status == STATUS_ACTIVE
    assert b.age_days == 2
    assert b.created_at == _days_ago(40)


def test_last_activity_on_stale_branch_counts_from_activity():
    record = _branch(created_at=_days_ago(40), last_activity_at=_days_ago(20))
    (b,) = audit_branch_inventory([record], now=NOW).branches
    assert b.status == STATUS_STALE
    assert b.age_days == 20
    assert b.days_overdue == 6


def test_kind_is_case_insensitive_and_stored_lowercase():
    out = audit_branch_inventory([_branch(kind="  Ephemeral ")], now=NOW)
    assert out.branches[0].kind == "ephemeral"
    assert set(BRANCH_KINDS) == {"ephemeral", "staging", "rehearsal", "persistent"}


def test_unknown_kind_uses_default_window():
    out = audit_branch_inventory([_branch(kind="scratch", created_at=_days_ago(20))], now=NOW)
    (b,) = out.branches
    assert b.kind == "scratch"
    assert b.retention_days == DEFAULT_RETENTION_DAYS
    assert b.status == STATUS_STALE


def test_staging_kind_uses_staging_window():
    record = _branch(kind="staging", created_at=_days_ago(20))
    (b,) = audit_branch_inventory([record], now=NOW).branches
    assert b.retention_days == 30
    assert b.status == STATUS_ACTIVE


# --- Protected branches ----------------------------------------------------


def test_protected_stale_branch_flagged_but_not_cleanup_candidate():
    record = _branch(created_at=_days_ago(30), protected=True)
    report = audit_branch_inventory([record], now=NOW)
    (b,) = report.branches
    assert b.status == STATUS_STALE
    assert b.protected is True
    assert b.flags == (FLAG_PROTECTED_STALE,)
    assert report.cleanup_candidates == ()


def test_unprotected_stale_branch_is_cleanup_candidate():
    records = [
        _branch("br-old", created_at=_days_ago(30)),
        _branch("br-fresh", created_at=_days_ago(1)),
        _branch("br-pinned", created_at=_days_ago(30), protected=True),
    ]
    report = audit_branch_inventory(records, now=NOW)
    assert [b.branch_id for b in report.cleanup_candidates] == ["br-old"]
    assert [b.branch_id for b in report.stale_branches] == ["br-old", "br-pinned"]


# --- Timestamp handling ----------------------------------------------------


def test_naive_datetime_treated_as_utc():
    naive_created = datetime(2026, 12, 20, 12, 0, 0)
    out = audit_branch_inventory([_branch(created_at=naive_created)], now=NOW)
    assert out.branches[0].created_at == datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    assert out.branches[0].age_days == 1


def test_iso_string_with_z_offset_and_without_offset():
    records = [
        _branch("br-z", created_at="2026-12-19T12:00:00Z"),
        _branch("br-offset", created_at="2026-12-19T07:00:00-05:00"),
        _branch("br-naive", created_at="2026-12-19T12:00:00"),
    ]
    out = audit_branch_inventory(records, now=NOW)
    for b in out.branches:
        assert b.created_at == datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
        assert b.age_days == 2


def test_now_accepts_iso_string():
    out = audit_branch_inventory([_branch(created_at="2026-12-20T12:00:00Z")], now="2026-12-21T12:00:00Z")
    assert out.audited_at == NOW
    assert out.branches[0].age_days == 1


@pytest.mark.parametrize(
    "bad_created",
    [
        None,
        "",
        "   ",
        "not-a-timestamp",
        "2026-12-20",
        "2026-12-20T12:00:00+99:00",
        12345,
        ["2026-12-20"],
        {"at": "2026-12-20"},
    ],
)
def test_invalid_created_at_rejected(bad_created):
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch(created_at=bad_created)], now=NOW)


def test_errors_are_inventory_errors():
    with pytest.raises(InventoryError):
        audit_branch_inventory([_branch(created_at="nope")], now=NOW)


@pytest.mark.parametrize("bad_now", [None, "", "not-a-time", 123, ["x"]])
def test_invalid_now_rejected(bad_now):
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch()], now=bad_now)


def test_created_at_in_future_rejected():
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch(created_at=NOW + timedelta(seconds=1))], now=NOW)


def test_created_at_equal_to_now_is_active_with_zero_age():
    out = audit_branch_inventory([_branch(created_at=NOW)], now=NOW)
    (b,) = out.branches
    assert b.age_days == 0
    assert b.status == STATUS_ACTIVE


@pytest.mark.parametrize(
    "last_activity",
    [NOW + timedelta(seconds=1), _days_ago(5), "2020-01-01T00:00:00Z"],
)
def test_invalid_last_activity_rejected(last_activity):
    record = _branch(created_at=_days_ago(2), last_activity_at=last_activity)
    with pytest.raises(ValueError):
        audit_branch_inventory([record], now=NOW)


# --- Record validation -----------------------------------------------------


@pytest.mark.parametrize("bad_id", [None, "", "   ", "bad id", "br/1", 42, ["br"], "-leading"])
def test_invalid_branch_id_rejected(bad_id):
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch(branch_id=bad_id)], now=NOW)


@pytest.mark.parametrize("bad_project", [None, "", "proj space", 7, {"id": "p"}])
def test_invalid_project_id_rejected(bad_project):
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch(project_id=bad_project)], now=NOW)


def test_missing_required_fields_rejected():
    with pytest.raises(ValueError):
        audit_branch_inventory([{"project_id": "p", "created_at": _days_ago(1)}], now=NOW)
    with pytest.raises(ValueError):
        audit_branch_inventory([{"branch_id": "br", "created_at": _days_ago(1)}], now=NOW)
    with pytest.raises(ValueError):
        audit_branch_inventory([{"branch_id": "br", "project_id": "p"}], now=NOW)


def test_branch_entry_must_be_mapping():
    with pytest.raises(ValueError):
        audit_branch_inventory(["br-1"], now=NOW)


def test_branches_argument_must_be_iterable_of_mappings():
    with pytest.raises(ValueError):
        audit_branch_inventory("br-1", now=NOW)
    with pytest.raises(ValueError):
        audit_branch_inventory({"branch_id": "br"}, now=NOW)
    with pytest.raises(ValueError):
        audit_branch_inventory(None, now=NOW)


def test_duplicate_branch_ids_rejected():
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch("br-1"), _branch("br-1")], now=NOW)


@pytest.mark.parametrize("bad_kind", [42, True, [], "bad\nkind"])
def test_invalid_kind_rejected(bad_kind):
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch(kind=bad_kind)], now=NOW)


@pytest.mark.parametrize("bad_protected", ["yes", 1, None, []])
def test_invalid_protected_rejected(bad_protected):
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch(protected=bad_protected)], now=NOW)


@pytest.mark.parametrize("bad_retention", [0, -3, True, 1.5, "7", MAX_RETENTION_DAYS + 1])
def test_invalid_retention_days_rejected(bad_retention):
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch(retention_days=bad_retention)], now=NOW)


@pytest.mark.parametrize("bad_parent", ["br-1", "bad id", 9, ["br-2"]])
def test_invalid_parent_branch_rejected(bad_parent):
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch("br-1", parent_branch_id=bad_parent)], now=NOW)


def test_parent_branch_reference_is_kept():
    out = audit_branch_inventory([_branch(parent_branch_id="br-parent")], now=NOW)
    assert out.branches[0].parent_branch_id == "br-parent"


@pytest.mark.parametrize("bad_tags", ["prod", 5, {"a": 1}, ["ok", ""], ["ok", 3], ["ok", "bad\ntag"]])
def test_invalid_tags_rejected(bad_tags):
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch(tags=bad_tags)], now=NOW)


def test_tags_are_sorted_and_deduplicated():
    out = audit_branch_inventory([_branch(tags=["zeta", "alpha", "zeta"])], now=NOW)
    assert out.branches[0].tags == ("alpha", "zeta")


def test_policy_must_be_retention_policy():
    with pytest.raises(ValueError):
        audit_branch_inventory([_branch()], now=NOW, policy={"ephemeral_retention_days": 3})


# --- Ordering, determinism and the report object ---------------------------


def test_input_order_does_not_change_report():
    records = [
        _branch("br-b", project_id="proj-2", created_at=_days_ago(30)),
        _branch("br-z", project_id="proj-1", created_at=_days_ago(1)),
        _branch("br-a", project_id="proj-2", created_at=_days_ago(20)),
    ]
    one = audit_branch_inventory(records, now=NOW)
    two = audit_branch_inventory(list(reversed(records)), now=NOW)
    assert one == two
    assert [(b.project_id, b.branch_id) for b in one.branches] == [
        ("proj-1", "br-z"),
        ("proj-2", "br-a"),
        ("proj-2", "br-b"),
    ]


def test_empty_inventory_report():
    report = audit_branch_inventory([], now=NOW)
    assert report.branches == ()
    assert report.counts() == {STATUS_ACTIVE: 0, STATUS_STALE: 0}
    assert report.stale_branches == ()
    assert report.cleanup_candidates == ()
    assert report.has_stale is False


def test_accepts_any_iterable_of_mappings():
    report = audit_branch_inventory(
        (rec for rec in [_branch("br-gen")]), now=NOW
    )
    assert len(report.branches) == 1


def test_report_is_frozen_and_branches_are_branch_assessments():
    report = audit_branch_inventory([_branch()], now=NOW)
    assert isinstance(report, InventoryReport)
    assert all(isinstance(b, BranchAssessment) for b in report.branches)
    with pytest.raises(Exception):
        report.branches = ()  # type: ignore[misc]


def test_assessment_to_dict_round_trips_fixed_formats():
    record = _branch(
        "br-1",
        created_at="2026-12-01T12:00:00Z",
        last_activity_at="2026-12-10T12:00:00Z",
        retention_days=7,
        parent_branch_id="br-parent",
        tags=["beta", "alpha"],
    )
    (b,) = audit_branch_inventory([record], now=NOW).branches
    assert b.to_dict() == {
        "branch_id": "br-1",
        "project_id": "proj-staging",
        "kind": "ephemeral",
        "status": STATUS_STALE,
        "created_at": "2026-12-01T12:00:00Z",
        "last_activity_at": "2026-12-10T12:00:00Z",
        "age_days": 11,
        "retention_days": 7,
        "days_overdue": 4,
        "parent_branch_id": "br-parent",
        "protected": False,
        "flags": [FLAG_STALE],
        "tags": ["alpha", "beta"],
    }


def test_report_to_dict_has_stable_shape():
    report = audit_branch_inventory(
        [_branch("br-old", created_at=_days_ago(30)), _branch("br-new")], now=NOW
    )
    data = report.to_dict()
    assert data["audited_at"] == "2026-12-21T12:00:00Z"
    assert data["total"] == 2
    assert data["counts"] == {STATUS_ACTIVE: 1, STATUS_STALE: 1}
    assert data["stale_count"] == 1
    assert data["cleanup_candidate_count"] == 1
    assert [b["branch_id"] for b in data["branches"]] == ["br-new", "br-old"]
    assert data["policy"] == RetentionPolicy().to_dict()


# --- summarize_inventory ---------------------------------------------------


def test_summarize_inventory_totals_and_average():
    records = [
        _branch("br-a", created_at=_days_ago(20)),  # 6 days overdue, 20 days old
        _branch("br-b", created_at=_days_ago(18)),  # 4 days overdue, 18 days old
        _branch("br-c", created_at=_days_ago(1)),  # active
        _branch("br-d", created_at=_days_ago(30), protected=True),  # protected stale
    ]
    summary = summarize_inventory(audit_branch_inventory(records, now=NOW))
    assert summary["total"] == 4
    assert summary["counts"] == {STATUS_ACTIVE: 1, STATUS_STALE: 3}
    assert summary["stale_branch_ids"] == ["br-a", "br-b", "br-d"]
    assert summary["cleanup_candidate_ids"] == ["br-a", "br-b"]
    assert summary["overdue_branch_days"] == 6 + 4 + 16
    assert summary["avg_stale_age_days"] == round((20 + 18 + 30) / 3, 2)
    assert summary["audited_at"] == "2026-12-21T12:00:00Z"
    assert summary["policy"] == RetentionPolicy().to_dict()


def test_summarize_empty_report_has_zero_average():
    summary = summarize_inventory(audit_branch_inventory([], now=NOW))
    assert summary["avg_stale_age_days"] == 0.0
    assert summary["overdue_branch_days"] == 0
    assert summary["stale_branch_ids"] == []
    assert summary["cleanup_candidate_ids"] == []


def test_summarize_requires_report():
    with pytest.raises(ValueError):
        summarize_inventory({"total": 0})


# --- render_audit_markdown -------------------------------------------------


def test_render_markdown_exact_text_for_stale_and_active_branches():
    records = [
        _branch("br-old", project_id="proj-1", created_at=_days_ago(20)),
        _branch("br-fresh", project_id="proj-1", created_at=_days_ago(1)),
    ]
    text = render_audit_markdown(audit_branch_inventory(records, now=NOW))
    assert text == "\n".join(
        [
            "# Branch inventory audit",
            "",
            "Audited at 2026-12-21T12:00:00Z against retention policy.",
            "",
            "## Stale branches",
            "",
            "| Branch | Project | Kind | Age (days) | Retention (days) | Days overdue | Protected |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            "| `br-old` | `proj-1` | `ephemeral` | 20 | 14 | 6 | no |",
            "",
            "## Summary",
            "",
            "- Total branches: 2",
            "- Active: 1",
            "- Stale: 1",
            "- Cleanup candidates: 1",
            "",
            "-- The Ormas team",
            "",
        ]
    )
    assert SIGNATURE == "The Ormas team"


def test_render_markdown_with_no_stale_branches():
    text = render_audit_markdown(audit_branch_inventory([_branch()], now=NOW))
    assert "None: every branch is within its retention window." in text
    assert "- Stale: 0" in text
    assert "| Branch |" not in text


def test_render_markdown_protected_column_and_limit():
    records = [
        _branch("br-1", created_at=_days_ago(30), protected=True),
        _branch("br-2", created_at=_days_ago(30)),
        _branch("br-3", created_at=_days_ago(30)),
    ]
    text = render_audit_markdown(audit_branch_inventory(records, now=NOW), limit=2)
    assert "| `br-1` | `proj-staging` | `ephemeral` | 30 | 14 | 16 | yes |" in text
    assert "| `br-2` | `proj-staging` | `ephemeral` | 30 | 14 | 16 | no |" in text
    assert "`br-3`" not in text
    assert "... and 1 more stale branch(es)." in text


def test_render_markdown_limit_zero_hides_table():
    text = render_audit_markdown(
        audit_branch_inventory([_branch(created_at=_days_ago(30))], now=NOW), limit=0
    )
    assert "1 stale branch(es) hidden (limit is 0)." in text
    assert "| Branch |" not in text
    assert "- Stale: 1" in text


@pytest.mark.parametrize("bad_limit", [-1, True, 1.5, "3", None])
def test_render_markdown_rejects_invalid_limit(bad_limit):
    report = audit_branch_inventory([_branch()], now=NOW)
    with pytest.raises(ValueError):
        render_audit_markdown(report, limit=bad_limit)


def test_render_markdown_requires_report():
    with pytest.raises(ValueError):
        render_audit_markdown(None)  # type: ignore[arg-type]


def test_render_markdown_escapes_table_cells():
    # Identifiers cannot contain "|", so exercise the escaping helper directly.
    assert _markdown_cell("br|pipe") == "br\\|pipe"
    assert _markdown_cell("`tick`") == "'tick'"
    assert _markdown_cell("back\\slash") == "back\\\\slash"
