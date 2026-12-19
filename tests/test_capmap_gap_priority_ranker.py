import pytest

from subnet_upgrade_radar.capability_map.gap_priority_ranker import (
    GAP_LAYERS,
    GapItem,
    RankedGap,
    rank_capability_gaps,
    render_gap_priority_markdown,
)


def _gap(gap_id, layer="compute", demand=0.5, readiness=0.5, depends_on=(), title=None):
    return GapItem(
        id=gap_id,
        layer=layer,
        title=title or f"Gap {gap_id}",
        demand_weight=demand,
        readiness=readiness,
        depends_on=depends_on,
    )


def _ids(ranked):
    return [row.gap.id for row in ranked]


def _roadmap():
    return [
        _gap("attested-inference", "verification", demand=0.6, readiness=0.4,
             depends_on=("gpu-proof",)),
        _gap("gpu-proof", "compute", demand=0.4, readiness=0.8),
        _gap("agent-sla", "orchestration", demand=0.9, readiness=0.3,
             depends_on=("attested-inference",)),
        _gap("escrow-settle", "settlement", demand=0.7, readiness=0.9),
    ]


def test_layers_cover_eight_layer_stack():
    assert GAP_LAYERS == (
        "compute",
        "inference",
        "memory-data",
        "verification",
        "orchestration",
        "developer-ux",
        "security-custody",
        "settlement",
    )


def test_ranks_by_score_and_respects_dependencies():
    ranked = rank_capability_gaps(_roadmap())
    assert all(isinstance(row, RankedGap) for row in ranked)
    assert [row.rank for row in ranked] == [1, 2, 3, 4]
    # gpu-proof: 0.2 + 0.3*2/3 + 0.16 = 0.56; escrow: 0.35 + 0 + 0.18 = 0.53
    # attested: 0.3 + 0.3*1/3 + 0.08 = 0.48; agent-sla: 0.45 + 0 + 0.06 = 0.51
    assert _ids(ranked) == ["gpu-proof", "escrow-settle", "attested-inference", "agent-sla"]
    assert {row.gap.id: row.score for row in ranked} == {
        "gpu-proof": 0.56,
        "escrow-settle": 0.53,
        "attested-inference": 0.48,
        "agent-sla": 0.51,
    }
    assert {row.gap.id: row.fan_out for row in ranked} == {
        "gpu-proof": 2,
        "escrow-settle": 0,
        "attested-inference": 1,
        "agent-sla": 0,
    }


def test_dependent_never_precedes_its_dependency_even_with_higher_score():
    ranked = rank_capability_gaps([
        _gap("base", demand=0.0, readiness=0.0),
        _gap("top", "settlement", demand=1.0, readiness=1.0, depends_on=("base",)),
        _gap("other", "inference", demand=0.5, readiness=0.5),
    ])
    assert _ids(ranked) == ["other", "base", "top"]


def test_output_is_independent_of_input_order():
    gaps = _roadmap()
    assert rank_capability_gaps(gaps) == rank_capability_gaps(list(reversed(gaps)))


def test_fan_out_counts_transitive_dependents_once():
    ranked = rank_capability_gaps([
        _gap("root"),
        _gap("left", depends_on=("root",)),
        _gap("right", depends_on=("root",)),
        _gap("leaf", depends_on=("left", "right")),
    ])
    fan_outs = {row.gap.id: row.fan_out for row in ranked}
    assert fan_outs == {"root": 3, "left": 1, "right": 1, "leaf": 0}
    assert _ids(ranked)[0] == "root"
    assert _ids(ranked)[-1] == "leaf"


def test_ties_break_by_layer_rank_then_id():
    ranked = rank_capability_gaps([
        _gap("b-gap", "settlement"),
        _gap("a-gap", "settlement"),
        _gap("z-gap", "compute"),
    ])
    assert _ids(ranked) == ["z-gap", "a-gap", "b-gap"]


def test_single_gap_has_no_fan_out_term():
    (row,) = rank_capability_gaps([_gap("solo", demand=1.0, readiness=1.0)])
    assert row.rank == 1
    assert row.fan_out == 0
    assert row.score == 0.7


def test_empty_input_returns_empty_roadmap():
    assert rank_capability_gaps([]) == ()
    assert rank_capability_gaps(iter([])) == ()


def test_duplicate_dependency_entries_are_tolerated():
    ranked = rank_capability_gaps([
        _gap("base"),
        _gap("child", depends_on=("base", "base")),
    ])
    assert _ids(ranked) == ["base", "child"]
    assert ranked[0].fan_out == 1


def test_boundary_weights_are_accepted():
    ranked = rank_capability_gaps([_gap("low", demand=0, readiness=0), _gap("high", demand=1, readiness=1)])
    assert _ids(ranked) == ["high", "low"]
    assert ranked[-1].score == 0.0


@pytest.mark.parametrize(
    "gap, message",
    [
        (_gap("Bad_ID"), "lowercase slug"),
        (_gap("x", layer="storage"), "unknown layer"),
        (_gap("x", title="   "), "title"),
        (_gap("x", demand=1.5), "demand_weight"),
        (_gap("x", demand=-0.1), "demand_weight"),
        (_gap("x", readiness=True), "readiness"),
        (_gap("x", readiness="high"), "readiness"),
        (_gap("x", depends_on=["y"]), "tuple"),
        (_gap("x", depends_on=("x",)), "itself"),
        (_gap("x", title="Ask @someone about it"), "personal handles"),
    ],
)
def test_malformed_gaps_are_rejected(gap, message):
    with pytest.raises(ValueError, match=message):
        rank_capability_gaps([gap])


def test_non_gap_item_is_rejected():
    with pytest.raises(ValueError, match="GapItem"):
        rank_capability_gaps([{"id": "x"}])


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate gap id 'x'"):
        rank_capability_gaps([_gap("x"), _gap("x", "inference")])


def test_unknown_dependency_is_rejected():
    with pytest.raises(ValueError, match="unknown gap 'ghost'"):
        rank_capability_gaps([_gap("x", depends_on=("ghost",))])


def test_dependency_cycle_is_rejected():
    with pytest.raises(ValueError, match="dependency cycle among gaps: a, b"):
        rank_capability_gaps([
            _gap("a", depends_on=("b",)),
            _gap("b", depends_on=("a",)),
            _gap("c"),
        ])


def test_email_like_text_is_not_mistaken_for_handle():
    ranked = rank_capability_gaps([_gap("x", title="Relay for ops@example.org inbox")])
    assert _ids(ranked) == ["x"]


def test_render_markdown_table():
    markdown = render_gap_priority_markdown(rank_capability_gaps(_roadmap()))
    assert markdown == (
        "# Capability Gap Priority Roadmap\n"
        "\n"
        "| Rank | Gap | Layer | Score | Demand | Unblocks | Readiness | Depends on |\n"
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n"
        "| 1 | `gpu-proof` Gap gpu-proof | compute | 0.5600 | 0.40 | 2 | 0.80 | - |\n"
        "| 2 | `escrow-settle` Gap escrow-settle | settlement | 0.5300 | 0.70 | 0 | 0.90 | - |\n"
        "| 3 | `attested-inference` Gap attested-inference | verification | 0.4800 | 0.60 | 1 "
        "| 0.40 | `gpu-proof` |\n"
        "| 4 | `agent-sla` Gap agent-sla | orchestration | 0.5100 | 0.90 | 0 | 0.30 "
        "| `attested-inference` |\n"
    )


def test_render_escapes_pipes_and_collapses_whitespace():
    ranked = rank_capability_gaps([_gap("x", title="Key  custody |\n rotation")])
    markdown = render_gap_priority_markdown(ranked)
    assert "`x` Key custody \\| rotation |" in markdown


def test_render_empty_roadmap():
    assert render_gap_priority_markdown(()) == "# Capability Gap Priority Roadmap\n\n_No open gaps._\n"


def test_render_is_deterministic():
    ranked = rank_capability_gaps(_roadmap())
    assert render_gap_priority_markdown(ranked) == render_gap_priority_markdown(list(ranked))
