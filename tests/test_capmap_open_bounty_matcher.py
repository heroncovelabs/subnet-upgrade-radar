import pytest

from subnet_upgrade_radar.capability_map.open_bounty_matcher import (
    CAPACITY_EXHAUSTED,
    MATCHED,
    NO_CANDIDATE,
    BountyMatch,
    BuilderProfile,
    OpenBounty,
    match_bounties,
)


def _bounty(bounty_id, layer="inference", language="python", profile="deterministic-replay"):
    return OpenBounty(id=bounty_id, layer=layer, language=language, verification_profile=profile)


def _builder(
    builder_id,
    layers=("inference",),
    languages=("python",),
    profiles=("deterministic-replay",),
    capacity=1,
):
    return BuilderProfile(
        id=builder_id,
        layers=layers,
        languages=languages,
        verification_profiles=profiles,
        open_capacity=capacity,
    )


def _assignments(matches):
    return {match.bounty_id: match.builder_id for match in matches}


def test_single_bounty_matches_qualifying_builder():
    matches = match_bounties([_bounty("gpu-attest")], [_builder("sn-alpha")])
    assert matches == (BountyMatch("gpu-attest", "sn-alpha", MATCHED, ("sn-alpha",)),)


def test_empty_inputs():
    assert match_bounties([], []) == ()
    assert match_bounties([], [_builder("sn-alpha")]) == ()
    assert match_bounties([_bounty("gpu-attest")], []) == (
        BountyMatch("gpu-attest", None, NO_CANDIDATE, ()),
    )


@pytest.mark.parametrize(
    "builder",
    [
        _builder("sn-alpha", layers=("compute",)),
        _builder("sn-alpha", languages=("rust",)),
        _builder("sn-alpha", profiles=("human-review",)),
        _builder("sn-alpha", capacity=0),
    ],
    ids=["layer", "language", "verification-profile", "no-capacity"],
)
def test_each_requirement_is_enforced(builder):
    (match,) = match_bounties([_bounty("gpu-attest")], [builder])
    assert match == BountyMatch("gpu-attest", None, NO_CANDIDATE, ())


def test_language_comparison_is_case_insensitive():
    matches = match_bounties(
        [_bounty("gpu-attest", language="Rust")],
        [_builder("sn-alpha", languages=("python", "RUST"))],
    )
    assert _assignments(matches) == {"gpu-attest": "sn-alpha"}


def test_builder_entries_are_whitespace_trimmed():
    matches = match_bounties(
        [_bounty("gpu-attest")],
        [_builder("sn-alpha", layers=(" inference ",), profiles=("deterministic-replay ",))],
    )
    assert _assignments(matches) == {"gpu-attest": "sn-alpha"}


def test_multi_skill_builder_matches_across_layers_and_profiles():
    builder = _builder(
        "sn-omni",
        layers=("compute", "settlement"),
        languages=("go", "rust"),
        profiles=("deterministic-replay", "human-review"),
        capacity=2,
    )
    bounties = [
        _bounty("escrow", layer="settlement", language="go", profile="human-review"),
        _bounty("gpu-proof", layer="compute", language="rust"),
    ]
    matches = match_bounties(bounties, [builder])
    assert _assignments(matches) == {"escrow": "sn-omni", "gpu-proof": "sn-omni"}
    assert all(match.status == MATCHED for match in matches)


def test_capacity_is_consumed_and_overflow_reported():
    bounties = [_bounty("a-gap"), _bounty("b-gap"), _bounty("c-gap")]
    matches = match_bounties(bounties, [_builder("sn-alpha", capacity=2)])
    assert matches == (
        BountyMatch("a-gap", "sn-alpha", MATCHED, ("sn-alpha",)),
        BountyMatch("b-gap", "sn-alpha", MATCHED, ("sn-alpha",)),
        BountyMatch("c-gap", None, CAPACITY_EXHAUSTED, ("sn-alpha",)),
    )


def test_most_constrained_bounty_is_assigned_first():
    # "a-gap" sorts first but can go to either builder; "z-rust" only fits
    # sn-poly, so it must claim sn-poly's single slot before "a-gap" does.
    bounties = [_bounty("a-gap"), _bounty("z-rust", language="rust")]
    builders = [
        _builder("sn-poly", languages=("python", "rust")),
        _builder("sn-py"),
    ]
    matches = match_bounties(bounties, builders)
    assert _assignments(matches) == {"a-gap": "sn-py", "z-rust": "sn-poly"}
    assert matches[0].candidates == ("sn-poly", "sn-py")


def test_prefers_builder_with_most_remaining_capacity_then_id():
    builders = [
        _builder("sn-a", capacity=1),
        _builder("sn-b", capacity=3),
        _builder("sn-c", capacity=3),
    ]
    matches = match_bounties([_bounty("gap-1"), _bounty("gap-2")], builders)
    # gap-1 -> sn-b (3, tie with sn-c broken by id); gap-2 -> sn-c (3 vs sn-b's 2).
    assert _assignments(matches) == {"gap-1": "sn-b", "gap-2": "sn-c"}


def test_result_is_independent_of_input_order():
    bounties = [
        _bounty("escrow", layer="settlement", language="go"),
        _bounty("gpu-proof", layer="compute", language="rust"),
        _bounty("infer-1"),
        _bounty("infer-2"),
    ]
    builders = [
        _builder("sn-go", layers=("settlement",), languages=("go",)),
        _builder("sn-rust", layers=("compute", "inference"), languages=("rust", "python")),
        _builder("sn-py", capacity=1),
    ]
    forward = match_bounties(bounties, builders)
    reverse = match_bounties(list(reversed(bounties)), list(reversed(builders)))
    assert forward == reverse
    assert [match.bounty_id for match in forward] == ["escrow", "gpu-proof", "infer-1", "infer-2"]
    assert _assignments(forward) == {
        "escrow": "sn-go",
        "gpu-proof": "sn-rust",
        "infer-1": "sn-py",
        "infer-2": None,
    }
    assert forward[3].status == CAPACITY_EXHAUSTED


def test_accepts_generators():
    matches = match_bounties((b for b in [_bounty("gap-1")]), (b for b in [_builder("sn-a")]))
    assert _assignments(matches) == {"gap-1": "sn-a"}


def test_inputs_are_not_mutated():
    builder = _builder("sn-a", capacity=1)
    match_bounties([_bounty("gap-1")], [builder])
    assert builder.open_capacity == 1


@pytest.mark.parametrize(
    "bounty, message",
    [
        (_bounty("Bad Id"), "lowercase slug"),
        (_bounty("gap-1", layer="quantum"), "unknown layer"),
        (_bounty("gap-1", language="  "), "language"),
        (_bounty("gap-1", profile=""), "verification_profile"),
        ({"id": "gap-1"}, "OpenBounty"),
    ],
)
def test_invalid_bounty_rejected(bounty, message):
    with pytest.raises(ValueError, match=message):
        match_bounties([bounty], [])


@pytest.mark.parametrize(
    "builder, message",
    [
        (_builder("1-sn"), "lowercase slug"),
        (_builder("sn-a", layers=("quantum",)), "unknown layer"),
        (_builder("sn-a", layers=["inference"]), "must be a tuple"),
        (_builder("sn-a", languages=("",)), "languages"),
        (_builder("sn-a", profiles=("ok", 3)), "verification_profiles"),
        (_builder("sn-a", capacity=-1), "open_capacity"),
        (_builder("sn-a", capacity=1.5), "open_capacity"),
        (_builder("sn-a", capacity=True), "open_capacity"),
        ("sn-a", "BuilderProfile"),
    ],
)
def test_invalid_builder_rejected(builder, message):
    with pytest.raises(ValueError, match=message):
        match_bounties([], [builder])


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="duplicate bounty id 'gap-1'"):
        match_bounties([_bounty("gap-1"), _bounty("gap-1", layer="compute")], [])
    with pytest.raises(ValueError, match="duplicate builder id 'sn-a'"):
        match_bounties([], [_builder("sn-a"), _builder("sn-a", capacity=2)])
