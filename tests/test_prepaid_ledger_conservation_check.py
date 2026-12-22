from decimal import Decimal

import pytest

from subnet_upgrade_radar.prepaid_ledger_conservation_check import (
    AuditReport,
    FindingKind,
    LedgerEntry,
    audit_prepaid_ledger,
)


def _entry(sequence, account_id, amount):
    return {"sequence": sequence, "account_id": account_id, "amount": amount}


def _kinds(report: AuditReport) -> list[tuple[str, str]]:
    return [(f.kind.value, f.account_id) for f in report.findings]


def test_conserved_ledger_passes():
    accounts = {"public-repo-ci": "7.50", "private-repo-ci": 3}
    ledger = [
        _entry(1, "public-repo-ci", "10.00"),
        _entry(2, "private-repo-ci", 5),
        _entry(3, "public-repo-ci", "-2.50"),
        _entry(4, "private-repo-ci", Decimal("-2")),
    ]
    report = audit_prepaid_ledger(accounts, ledger)
    assert report.ok
    assert report.findings == ()
    assert report.accounts_checked == 2
    assert report.entries_checked == 4
    assert report.ledger_totals == {"public-repo-ci": Decimal("7.50"), "private-repo-ci": Decimal(3)}


def test_exact_decimal_sum_has_no_float_drift():
    accounts = {"graded-runner": "0.3"}
    ledger = [_entry(1, "graded-runner", "0.1"), _entry(2, "graded-runner", "0.2")]
    assert audit_prepaid_ledger(accounts, ledger).ok


def test_accepts_ledger_entry_objects_and_generators():
    entries = (LedgerEntry(i, "public-repo-ci", Decimal(1)) for i in range(3))
    assert audit_prepaid_ledger({"public-repo-ci": 3}, entries).ok


def test_empty_inputs_pass():
    report = audit_prepaid_ledger({}, [])
    assert report.ok
    assert report.to_dict() == {
        "ok": True,
        "accounts_checked": 0,
        "entries_checked": 0,
        "ledger_totals": {},
        "findings": [],
    }


def test_account_without_entries_must_be_zero():
    assert audit_prepaid_ledger({"public-repo-ci": 0}, []).ok
    report = audit_prepaid_ledger({"public-repo-ci": "1"}, [])
    assert _kinds(report) == [("balance_mismatch", "public-repo-ci")]


def test_balance_mismatch_detected():
    report = audit_prepaid_ledger(
        {"private-repo-ci": "10.01"},
        [_entry(1, "private-repo-ci", "10.00")],
    )
    assert not report.ok
    (finding,) = report.findings
    assert finding.kind is FindingKind.BALANCE_MISMATCH
    assert finding.detail == "balance 10.01 does not equal ledger sum 10.00"
    assert finding.sequence is None


def test_negative_balance_detected_even_when_conserved():
    report = audit_prepaid_ledger(
        {"public-repo-ci": "-5"},
        [_entry(1, "public-repo-ci", "-5")],
    )
    assert _kinds(report) == [
        ("negative_running_balance", "public-repo-ci"),
        ("negative_balance", "public-repo-ci"),
    ]


def test_negative_running_balance_detected_once_per_account():
    ledger = [
        _entry(1, "graded-runner", "5"),
        _entry(2, "graded-runner", "-8"),
        _entry(3, "graded-runner", "-1"),
        _entry(4, "graded-runner", "10"),
    ]
    report = audit_prepaid_ledger({"graded-runner": "6"}, ledger)
    (finding,) = report.findings
    assert finding.kind is FindingKind.NEGATIVE_RUNNING_BALANCE
    assert finding.sequence == 2
    assert finding.detail == "running ledger balance fell to -3"


def test_sequence_violations_detected():
    ledger = [
        _entry(1, "public-repo-ci", "1"),
        _entry(3, "public-repo-ci", "1"),
        _entry(3, "public-repo-ci", "1"),
        _entry(2, "public-repo-ci", "1"),
    ]
    report = audit_prepaid_ledger({"public-repo-ci": "4"}, ledger)
    assert [(f.kind, f.sequence) for f in report.findings] == [
        (FindingKind.SEQUENCE_VIOLATION, 2),
        (FindingKind.SEQUENCE_VIOLATION, 3),
    ]
    assert report.findings[0].detail == "sequence 2 does not follow 3"


def test_unknown_account_entry_reported_and_excluded_from_totals():
    report = audit_prepaid_ledger(
        {"public-repo-ci": "1"},
        [_entry(1, "public-repo-ci", "1"), _entry(2, "private-repo-ci", "9")],
    )
    assert _kinds(report) == [("unknown_account", "private-repo-ci")]
    assert report.ledger_totals == {"public-repo-ci": Decimal(1)}


def test_findings_are_sorted_deterministically():
    accounts = {"zeta": "1", "alpha": "-1", "mid": "0"}
    ledger = [
        _entry(5, "zeta", "2"),
        _entry(4, "ghost", "1"),
        _entry(6, "alpha", "-1"),
    ]
    first = audit_prepaid_ledger(accounts, ledger)
    second = audit_prepaid_ledger(dict(reversed(list(accounts.items()))), ledger)
    assert first.to_dict() == second.to_dict()
    assert _kinds(first) == [
        ("sequence_violation", "ghost"),
        ("unknown_account", "ghost"),
        ("negative_running_balance", "alpha"),
        ("balance_mismatch", "zeta"),
        ("negative_balance", "alpha"),
    ]


def test_report_to_dict_is_serialisable():
    report = audit_prepaid_ledger({"public-repo-ci": "2"}, [_entry(7, "public-repo-ci", "1")])
    assert report.to_dict() == {
        "ok": False,
        "accounts_checked": 1,
        "entries_checked": 1,
        "ledger_totals": {"public-repo-ci": "1"},
        "findings": [
            {
                "kind": "balance_mismatch",
                "account_id": "public-repo-ci",
                "detail": "balance 2 does not equal ledger sum 1",
                "sequence": None,
            }
        ],
    }


def test_account_ids_are_stripped():
    report = audit_prepaid_ledger({" public-repo-ci ": 1}, [_entry(1, "public-repo-ci  ", 1)])
    assert report.ok


@pytest.mark.parametrize(
    "amount",
    [1.5, True, None, "abc", "NaN", "Infinity", [1]],
)
def test_invalid_entry_amount_rejected(amount):
    with pytest.raises(ValueError):
        audit_prepaid_ledger({"a": 0}, [_entry(1, "a", amount)])


@pytest.mark.parametrize("balance", [0.0, False, None, "", "-inf", object()])
def test_invalid_balance_rejected(balance):
    with pytest.raises(ValueError):
        audit_prepaid_ledger({"a": balance}, [])


@pytest.mark.parametrize("sequence", [-1, True, "1", 1.0, None])
def test_invalid_sequence_rejected(sequence):
    with pytest.raises(ValueError, match="sequence"):
        LedgerEntry(sequence, "a", 1)


@pytest.mark.parametrize("account_id", ["", "   ", None, 5])
def test_invalid_account_id_rejected(account_id):
    with pytest.raises(ValueError):
        LedgerEntry(1, account_id, 1)
    with pytest.raises(ValueError):
        audit_prepaid_ledger({account_id: 0}, [])


def test_duplicate_account_after_strip_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        audit_prepaid_ledger({"a": 0, " a": 0}, [])


@pytest.mark.parametrize("accounts", [None, [("a", 1)], "a"])
def test_accounts_must_be_mapping(accounts):
    with pytest.raises(ValueError, match="accounts"):
        audit_prepaid_ledger(accounts, [])


@pytest.mark.parametrize("ledger", [None, "entries", {"sequence": 1}, 5])
def test_ledger_must_be_iterable_of_entries(ledger):
    with pytest.raises(ValueError, match="ledger"):
        audit_prepaid_ledger({}, ledger)


def test_malformed_entries_rejected():
    with pytest.raises(ValueError, match="mapping"):
        audit_prepaid_ledger({}, [("1", "a", 1)])
    with pytest.raises(ValueError, match="missing keys: amount"):
        audit_prepaid_ledger({}, [{"sequence": 1, "account_id": "a"}])
