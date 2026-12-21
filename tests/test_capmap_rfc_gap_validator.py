import pytest

from subnet_upgrade_radar.capability_map.rfc_gap_validator import validate_rfc_proposal


def _p(**overrides):
    proposal = {
        "downstream_consumer": "acme/miner-dashboard",
        "acceptance_test": {
            "action": "diff metadata for specs 505 and 508",
            "expected": "the removed call is listed as breaking",
        },
        "existing_alternatives": [{"name": "btcli", "gap": "no runtime metadata diff"}],
    }
    proposal.update(overrides)
    return proposal


def _codes(proposal):
    return [gap.code for gap in validate_rfc_proposal(proposal)]


def test_complete_proposal_has_no_gaps():
    assert validate_rfc_proposal(_p()) == []


def test_empty_proposal_reports_all_three_sections_in_order():
    assert _codes({}) == [
        "consumer_missing", "acceptance_test_missing", "alternatives_missing",
    ]


@pytest.mark.parametrize("value", [None, 7, "", "   ", "TBD", "N/A", "none.", "???"])
def test_missing_or_placeholder_consumer(value):
    assert _codes(_p(downstream_consumer=value)) == ["consumer_missing"]


@pytest.mark.parametrize("value", ["users", "Everyone!", "the community", "all subnet owners", "the"])
def test_generic_consumer(value):
    assert _codes(_p(downstream_consumer=value)) == ["consumer_generic"]


def test_specific_consumer_containing_generic_word_is_accepted():
    assert _codes(_p(downstream_consumer="SN8 validators")) == []


def test_free_text_acceptance_test_is_rejected():
    assert _codes(_p(acceptance_test="it should work")) == ["acceptance_test_missing"]


def test_acceptance_test_needs_action_and_expected():
    assert _codes(_p(acceptance_test={"action": "todo"})) == [
        "acceptance_action_missing", "acceptance_expected_missing",
    ]


@pytest.mark.parametrize("value", ["It works.", "tests pass", "as expected"])
def test_vague_expected_outcome(value):
    test = {"action": "run the scan", "expected": value}
    assert _codes(_p(acceptance_test=test)) == ["acceptance_expected_vague"]


@pytest.mark.parametrize("value", [None, [], "btcli", {"name": "btcli", "gap": "x"}])
def test_alternatives_must_be_a_non_empty_list(value):
    assert _codes(_p(existing_alternatives=value)) == ["alternatives_missing"]


def test_each_alternative_is_checked_with_its_path():
    gaps = validate_rfc_proposal(_p(existing_alternatives=[
        {"name": "btcli", "gap": "no diff"},
        "manual review",
        {"name": "", "gap": "TBD"},
    ]))
    assert [(gap.code, gap.path) for gap in gaps] == [
        ("alternative_invalid", "existing_alternatives[1]"),
        ("alternative_name_missing", "existing_alternatives[2].name"),
        ("alternative_gap_missing", "existing_alternatives[2].gap"),
    ]


@pytest.mark.parametrize("value", [None, [], "proposal"])
def test_non_mapping_proposal(value):
    assert _codes(value) == ["proposal_invalid"]
