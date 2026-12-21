import json

import pytest

from subnet_upgrade_radar.declared_client_conflict_checker import (
    REASON_DECLARED_CLIENT,
    REASON_SAME_ACCOUNT,
    ClientDeclaration,
    ConflictReport,
    ConflictViolation,
    DeclaredClientRegistry,
    OfferAward,
    build_declared_client_registry,
    check_offer_awards,
    eligible_bidders,
)


def _registry() -> DeclaredClientRegistry:
    return build_declared_client_registry(
        [
            ("miner-b", ["client-2", "client-1"]),
            {"miner": "miner-a", "client_accounts": ["client-1"]},
            ClientDeclaration("miner-c", ()),
        ]
    )


def test_declaration_normalizes_and_sorts_accounts():
    declaration = ClientDeclaration("  miner-a ", ["client-2", " client-1", "client-2"])
    assert declaration.miner == "miner-a"
    assert declaration.client_accounts == ("client-1", "client-2")


def test_registry_is_sorted_by_miner_and_lists_controllers():
    registry = _registry()
    assert [d.miner for d in registry.declarations] == ["miner-a", "miner-b", "miner-c"]
    assert registry.controllers_of("client-1") == ("miner-a", "miner-b")
    assert registry.controllers_of("client-2") == ("miner-b",)
    assert registry.controllers_of("client-9") == ()
    assert registry.to_dict() == {
        "miner-a": ["client-1"],
        "miner-b": ["client-1", "client-2"],
        "miner-c": [],
    }


def test_registry_is_independent_of_input_order():
    items = [("miner-b", ["client-2"]), ("miner-a", ["client-1"])]
    assert build_declared_client_registry(items) == build_declared_client_registry(items[::-1])


def test_conflict_reasons():
    registry = _registry()
    assert registry.conflict_reason("miner-a", "client-1") == REASON_DECLARED_CLIENT
    assert registry.conflict_reason("miner-c", "miner-c") == REASON_SAME_ACCOUNT
    assert registry.conflict_reason("miner-a", "client-2") is None
    assert registry.is_conflicted("miner-b", "client-2")
    assert not registry.is_conflicted("miner-c", "client-1")


def test_accounts_are_case_sensitive():
    registry = _registry()
    assert not registry.is_conflicted("miner-a", "CLIENT-1")


def test_eligible_bidders_excludes_controlling_miners():
    registry = _registry()
    bidders = ["miner-c", "miner-b", "miner-a", "miner-d", "miner-c"]
    assert eligible_bidders(registry, "client-1", bidders) == ("miner-c", "miner-d")
    assert eligible_bidders(registry, "client-2", bidders) == ("miner-a", "miner-c", "miner-d")
    assert eligible_bidders(registry, "miner-d", bidders) == ("miner-a", "miner-b", "miner-c")
    assert eligible_bidders(registry, "client-1", []) == ()


def test_check_offer_awards_reports_self_wins_in_offer_order():
    registry = _registry()
    report = check_offer_awards(
        registry,
        [
            OfferAward("offer-3", "client-2", "miner-b"),
            {"offer_id": "offer-1", "client_account": "client-1", "winner": "miner-c"},
            OfferAward("offer-2", "client-1", "miner-a"),
            OfferAward("offer-4", "miner-c", "miner-c"),
        ],
    )
    assert report.awards_checked == 4
    assert not report.passed
    assert report.violations == (
        ConflictViolation("offer-2", "client-1", "miner-a", REASON_DECLARED_CLIENT),
        ConflictViolation("offer-3", "client-2", "miner-b", REASON_DECLARED_CLIENT),
        ConflictViolation("offer-4", "miner-c", "miner-c", REASON_SAME_ACCOUNT),
    )
    assert report.offending_miners == ("miner-a", "miner-b", "miner-c")


def test_clean_awards_pass_and_serialize_deterministically():
    registry = _registry()
    awards = [
        OfferAward("offer-1", "client-1", "miner-c"),
        OfferAward("offer-2", "client-2", "miner-a"),
    ]
    report = check_offer_awards(registry, awards)
    assert report.passed
    assert report.offending_miners == ()
    assert report.to_json() == check_offer_awards(registry, awards[::-1]).to_json()
    assert json.loads(report.to_json()) == {
        "awards_checked": 2,
        "passed": True,
        "violations": [],
    }


def test_empty_inputs():
    registry = build_declared_client_registry([])
    assert registry.declarations == ()
    assert check_offer_awards(registry, []) == ConflictReport()


def test_violation_to_dict():
    report = check_offer_awards(_registry(), [OfferAward("offer-1", "client-1", "miner-a")])
    assert report.to_dict()["violations"] == [
        {
            "offer_id": "offer-1",
            "client_account": "client-1",
            "winner": "miner-a",
            "reason": REASON_DECLARED_CLIENT,
        }
    ]


@pytest.mark.parametrize(
    ("miner", "accounts", "error"),
    [
        (7, [], TypeError),
        ("   ", [], ValueError),
        ("miner-a", "client-1", TypeError),
        ("miner-a", {"client-1": 1}, TypeError),
        ("miner-a", [None], TypeError),
        ("miner-a", [""], ValueError),
    ],
)
def test_invalid_declaration_fields(miner, accounts, error):
    with pytest.raises(error):
        ClientDeclaration(miner, accounts)


@pytest.mark.parametrize(
    ("declarations", "error", "message"),
    [
        ("miner-a", TypeError, "declarations"),
        (None, TypeError, "declarations"),
        ([["miner-a", []]], TypeError, "declaration\\[0\\]"),
        ([("miner-a",)], TypeError, "declaration\\[0\\]"),
        ([{"miner": "miner-a"}], ValueError, "client_accounts"),
        ([("miner-a", []), ("miner-a ", ["client-1"])], ValueError, "duplicate"),
    ],
)
def test_invalid_registry_input(declarations, error, message):
    with pytest.raises(error, match=message):
        build_declared_client_registry(declarations)


@pytest.mark.parametrize(
    ("awards", "error", "message"),
    [
        (None, TypeError, "awards"),
        ([("offer-1", "client-1", "miner-a")], TypeError, "award\\[0\\]"),
        ([{"offer_id": "offer-1", "winner": "miner-a"}], ValueError, "client_account"),
        ([{"offer_id": "offer-1", "client_account": "client-1", "winner": 3}], TypeError, "winner"),
        ([OfferAward("offer-1", "c", "m"), OfferAward(" offer-1", "c", "x")], ValueError, "duplicate"),
    ],
)
def test_invalid_awards(awards, error, message):
    with pytest.raises(error, match=message):
        check_offer_awards(_registry(), awards)


def test_registry_type_is_enforced():
    with pytest.raises(TypeError, match="registry"):
        check_offer_awards({"miner-a": ["client-1"]}, [])
    with pytest.raises(TypeError, match="registry"):
        eligible_bidders(None, "client-1", [])


def test_invalid_lookup_arguments():
    registry = _registry()
    with pytest.raises(ValueError):
        registry.controllers_of("")
    with pytest.raises(TypeError):
        registry.is_conflicted(None, "client-1")
    with pytest.raises(TypeError, match="bidders"):
        eligible_bidders(registry, "client-1", "miner-a")
    with pytest.raises(ValueError, match="bidder\\[1\\]"):
        eligible_bidders(registry, "client-1", ["miner-a", " "])
