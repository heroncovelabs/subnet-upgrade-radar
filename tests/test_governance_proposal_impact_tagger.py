import pytest

from subnet_upgrade_radar.governance_proposal_impact_tagger import (
    CATEGORY_IMPACT,
    CATEGORY_KEYWORDS,
    GENERAL_CATEGORY,
    IMPACT_LEVELS,
    ProposalImpactTag,
    tagGovernanceProposalImpacts,
    tag_governance_proposal_impacts,
)


def test_runtime_upgrade_type_is_high_impact():
    [tag] = tagGovernanceProposalImpacts([{"id": "p1", "title": "Upgrade to 508", "type": "runtime_upgrade"}])
    assert tag == ProposalImpactTag(
        proposal_id="p1",
        title="Upgrade to 508",
        proposal_type="runtime_upgrade",
        categories=("runtime",),
        impact="high",
        matched_keys=(),
        unmatched_keys=(),
    )


def test_parameter_keys_drive_categories_in_canonical_order():
    [tag] = tagGovernanceProposalImpacts(
        [
            {
                "id": 7,
                "type": "parameter_change",
                "parameter_changes": {"MaxAllowedUids": 256, "Tempo": 360, "Kappa": 32767},
            }
        ]
    )
    assert tag.proposal_id == "7"
    assert tag.categories == ("consensus", "emission", "registration")
    assert tag.impact == "high"
    assert tag.matched_keys == ("Kappa", "MaxAllowedUids", "Tempo")
    assert tag.unmatched_keys == ()


def test_key_spelling_variants_are_equivalent():
    variants = ["MaxAllowedUids", "max_allowed_uids", "max-allowed-uids", "MAX_ALLOWED_UIDS"]
    tags = tagGovernanceProposalImpacts(
        [{"id": str(i), "parameter_changes": [key]} for i, key in enumerate(variants)]
    )
    assert {tag.categories for tag in tags} == {("registration",)}


def test_acronym_prefixed_key_is_split():
    [tag] = tagGovernanceProposalImpacts([{"id": "a", "parameter_changes": ["POWRegistrationsThisInterval"]}])
    assert tag.categories == ("registration",)


def test_medium_impact_categories():
    tags = tagGovernanceProposalImpacts(
        [
            {"id": "stake", "parameter_changes": ["DefaultTake"]},
            {"id": "treasury", "type": "treasury_spend"},
            {"id": "senate", "call": "add_senate_member"},
        ]
    )
    assert [(t.categories, t.impact) for t in tags] == [
        (("staking",), "medium"),
        (("treasury",), "medium"),
        (("governance",), "medium"),
    ]


def test_rate_limit_only_is_low_and_mixed_takes_highest():
    tags = tagGovernanceProposalImpacts(
        [
            {"id": "r", "parameter_changes": ["TxRateLimit"]},
            {"id": "w", "parameter_changes": ["WeightsSetRateLimit"]},
        ]
    )
    assert tags[0].categories == ("rate_limits",)
    assert tags[0].impact == "low"
    assert tags[1].categories == ("consensus", "rate_limits")
    assert tags[1].impact == "high"


def test_call_name_contributes_categories():
    [tag] = tagGovernanceProposalImpacts([{"id": "c", "call": "sudo_set_tempo"}])
    assert tag.categories == ("emission",)


def test_unmatched_keys_and_general_fallback():
    [tag] = tagGovernanceProposalImpacts(
        [{"id": "g", "type": "text", "parameter_changes": {"MaxAllowedValidators": 64}}]
    )
    assert tag.categories == (GENERAL_CATEGORY,)
    assert tag.impact == "low"
    assert tag.matched_keys == ()
    assert tag.unmatched_keys == ("MaxAllowedValidators",)


def test_keyword_matches_whole_words_only():
    # "Mistaken" contains "take" and "Codex" contains "code", but neither is a whole word.
    [tag] = tagGovernanceProposalImpacts([{"id": "x", "parameter_changes": ["Mistaken", "Codex"]}])
    assert tag.categories == (GENERAL_CATEGORY,)


def test_parameter_change_list_of_mappings_and_dedup():
    [tag] = tagGovernanceProposalImpacts(
        [
            {
                "proposal_id": "m",
                "parameter_changes": [
                    {"key": "Tempo", "value": 99},
                    {"key": " Tempo ", "value": 100},
                    {"key": "Foo"},
                ],
            }
        ]
    )
    assert tag.proposal_id == "m"
    assert tag.matched_keys == ("Tempo",)
    assert tag.unmatched_keys == ("Foo",)


def test_empty_input_and_minimal_proposal():
    assert tagGovernanceProposalImpacts([]) == []
    [tag] = tagGovernanceProposalImpacts([{"id": 0}])
    assert tag.categories == (GENERAL_CATEGORY,)
    assert tag.title is None and tag.proposal_type is None


def test_input_order_preserved_and_deterministic():
    proposals = [
        {"id": "b", "parameter_changes": {"Burn": 1, "Rho": 10}},
        {"id": "a", "type": "runtime_upgrade"},
    ]
    first = tagGovernanceProposalImpacts(proposals)
    second = tagGovernanceProposalImpacts(list(reversed(proposals)))
    assert [t.proposal_id for t in first] == ["b", "a"]
    assert first == list(reversed(second))
    assert tagGovernanceProposalImpacts(iter(proposals)) == first


def test_snake_case_alias_and_to_dict():
    proposals = [{"id": "p", "title": "T", "type": "parameter_change", "parameter_changes": ["Tempo", "Foo"]}]
    [tag] = tag_governance_proposal_impacts(proposals)
    assert tag == tagGovernanceProposalImpacts(proposals)[0]
    assert tag.to_dict() == {
        "proposal_id": "p",
        "title": "T",
        "proposal_type": "parameter_change",
        "categories": ["emission"],
        "impact": "high",
        "matched_keys": ["Tempo"],
        "unmatched_keys": ["Foo"],
    }


def test_every_category_has_an_impact_level():
    for category in (*CATEGORY_KEYWORDS, GENERAL_CATEGORY):
        assert CATEGORY_IMPACT[category] in IMPACT_LEVELS


@pytest.mark.parametrize("proposals", ["abc", {"id": "p"}, 42, None])
def test_rejects_non_iterable_of_mappings(proposals):
    with pytest.raises(TypeError):
        tagGovernanceProposalImpacts(proposals)


@pytest.mark.parametrize(
    "proposal, error",
    [
        ("not a mapping", TypeError),
        ({}, ValueError),
        ({"id": ""}, ValueError),
        ({"id": -1}, ValueError),
        ({"id": True}, ValueError),
        ({"id": "a", "proposal_id": "b"}, ValueError),
        ({"id": "a", "title": 5}, TypeError),
        ({"id": "a", "type": ["runtime"]}, TypeError),
        ({"id": "a", "parameter_changes": "Tempo"}, TypeError),
        ({"id": "a", "parameter_changes": [""]}, ValueError),
        ({"id": "a", "parameter_changes": [{"value": 1}]}, ValueError),
        ({"id": "a", "parameter_changes": {3: "x"}}, ValueError),
    ],
)
def test_rejects_invalid_proposals(proposal, error):
    with pytest.raises(error):
        tagGovernanceProposalImpacts([proposal])


def test_rejects_duplicate_ids_across_int_and_str():
    with pytest.raises(ValueError, match="duplicate"):
        tagGovernanceProposalImpacts([{"id": 1}, {"id": "1"}])
