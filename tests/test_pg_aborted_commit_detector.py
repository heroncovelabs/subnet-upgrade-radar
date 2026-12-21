import pytest

from subnet_upgrade_radar.pg_aborted_commit_detector import (
    SILENT_ROLLBACK,
    UNCERTAIN_COMMIT,
    StatementRecord,
    audit_statements,
    is_commit_statement,
    render_report,
)


def test_clean_commit_has_no_findings():
    assert audit_statements([StatementRecord("t1", "COMMIT", "COMMIT")]) == []


def test_silent_rollback_flagged():
    out = audit_statements(
        [
            StatementRecord("t1", "INSERT 1", "INSERT 0 1"),
            StatementRecord("t1", "commit;", "rollback", idempotency_key="k1"),
        ]
    )
    assert len(out) == 1
    assert out[0].kind == SILENT_ROLLBACK
    assert out[0].index == 1
    assert out[0].idempotency_key == "k1"


def test_uncertain_commit_with_key():
    out = audit_statements([StatementRecord("t2", "COMMIT", None, True, "abc")])
    assert out[0].kind == UNCERTAIN_COMMIT
    assert "'abc'" in out[0].message


def test_uncertain_commit_without_key():
    out = audit_statements([StatementRecord("t2", "END", None, True)])
    assert "manual reconciliation" in out[0].message


def test_non_commit_drop_ignored():
    assert audit_statements([StatementRecord("t", "SELECT 1", None, True)]) == []


def test_is_commit_statement():
    assert is_commit_statement(" commit ; ")
    assert not is_commit_statement("ROLLBACK")


def test_invalid_inputs():
    with pytest.raises(TypeError):
        audit_statements(["COMMIT"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        audit_statements([StatementRecord(" ", "COMMIT")])
    with pytest.raises(ValueError):
        is_commit_statement("  ")
    with pytest.raises(TypeError):
        is_commit_statement(5)  # type: ignore[arg-type]


def test_report_is_deterministic():
    f = audit_statements([StatementRecord("t1", "COMMIT", "ROLLBACK")])
    assert render_report(f) == render_report(f)
    assert render_report(f).splitlines() == [
        "Graded transaction audit: 1 finding(s)",
        "- [silent_rollback] txn=t1 index=0: COMMIT was answered with a ROLLBACK status tag; work was not saved.",
        "The Ormas team",
    ]
    assert render_report([]).splitlines()[0] == "Graded transaction audit: 0 finding(s)"
