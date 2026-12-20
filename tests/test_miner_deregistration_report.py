import copy
import json

import pytest

from subnet_upgrade_radar.miner_deregistration_report import (
    DISCLAIMER,
    main,
    rank_deregistration_risk,
    render_markdown,
)


def _metagraph():
    return {
        "netuid": 7,
        "block": 10_000,
        "immunity_period": 1_000,
        "burn": 2.5,
        "min_burn": 0.5,
        "max_burn": 10.5,
        "registrations_this_interval": 3,
        "target_registrations_per_interval": 2,
        "neurons": [
            {"uid": 0, "hotkey": "hk-0", "registered_at_block": 8_000, "incentive": 0.04, "pruning_score": 0.05},
            {"uid": 1, "hotkey": "hk-1", "registered_at_block": 9_500, "incentive": 0.0, "pruning_score": 0.01},
            {"uid": 2, "hotkey": "hk-2", "registered_at_block": 5_000, "incentive": 0.03, "pruning_score": 0.02},
            {"uid": 3, "hotkey": "hk-3", "registered_at_block": 1_000, "incentive": 0.5, "pruning_score": 0.3},
            {"uid": 4, "hotkey": "hk-4", "active": False, "registered_at_block": 0, "pruning_score": 0.0},
        ],
    }


def test_ranking_order_combines_rank_immunity_and_burn_pressure():
    report = rank_deregistration_risk(_metagraph())

    assert [row["uid"] for row in report["rows"]] == [2, 1, 0, 3]
    assert [row["position"] for row in report["rows"]] == [1, 2, 3, 4]
    assert [row["risk_score"] for row in report["rows"]] == [0.666667, 0.5, 0.333333, 0.0]
    assert [row["risk_tier"] for row in report["rows"]] == ["high", "elevated", "elevated", "low"]
    assert [row["pruning_rank"] for row in report["rows"]] == [2, 1, 3, 4]
    immune_row = report["rows"][1]
    assert immune_row["immune"] is True
    assert immune_row["immunity_remaining_blocks"] == 500
    assert immune_row["immunity_exposure"] == 0.5
    assert report["next_deregistration_candidate"] == 2


def test_report_summary_fields():
    report = rank_deregistration_risk(_metagraph())

    assert report["netuid"] == 7
    assert report["rank_metric"] == "pruning_score"
    assert report["active_uid_count"] == 4
    assert report["inactive_uid_count"] == 1
    assert report["immune_uid_count"] == 1
    assert report["burn_pressure"] == {
        "burn": 2.5,
        "min_burn": 0.5,
        "max_burn": 10.5,
        "registrations_this_interval": 3.0,
        "target_registrations_per_interval": 2.0,
        "burn_position": 0.2,
        "demand_ratio": 1.0,
        "pressure": 1.0,
    }
    assert report["disclaimer"] == DISCLAIMER
    assert "not financial, tax, or investment advice" in DISCLAIMER


def test_burn_pressure_scales_scores_but_not_order():
    metagraph = _metagraph()
    for key in ("burn", "min_burn", "max_burn", "registrations_this_interval", "target_registrations_per_interval"):
        del metagraph[key]

    report = rank_deregistration_risk(metagraph)

    assert report["burn_pressure"]["pressure"] == 0.0
    assert report["burn_pressure"]["burn_position"] is None
    assert [row["uid"] for row in report["rows"]] == [2, 1, 0, 3]
    assert [row["risk_score"] for row in report["rows"]] == [0.333333, 0.25, 0.166667, 0.0]


def test_burn_position_alone_sets_pressure():
    metagraph = _metagraph()
    del metagraph["registrations_this_interval"]

    report = rank_deregistration_risk(metagraph)

    assert report["burn_pressure"]["demand_ratio"] is None
    assert report["burn_pressure"]["pressure"] == 0.2
    assert report["rows"][0]["risk_score"] == 0.4


def test_incentive_used_when_pruning_score_missing():
    metagraph = _metagraph()
    del metagraph["neurons"][3]["pruning_score"]

    report = rank_deregistration_risk(metagraph)

    assert report["rank_metric"] == "incentive"
    assert [row["uid"] for row in report["rows"]] == [2, 1, 0, 3]
    assert [row["pruning_rank"] for row in report["rows"]] == [2, 1, 3, 4]
    assert report["rows"][0]["metric_value"] == 0.03


def test_ties_are_broken_by_uid_and_input_order_is_irrelevant():
    metagraph = _metagraph()
    for neuron in metagraph["neurons"]:
        neuron["pruning_score"] = 0.1
        neuron["registered_at_block"] = 0
    shuffled = copy.deepcopy(metagraph)
    shuffled["neurons"].reverse()

    report = rank_deregistration_risk(metagraph)

    assert [row["uid"] for row in report["rows"]] == [0, 1, 2, 3]
    assert report == rank_deregistration_risk(shuffled)


def test_all_immune_falls_back_to_lowest_rank_candidate():
    metagraph = _metagraph()
    for neuron in metagraph["neurons"]:
        neuron["registered_at_block"] = 9_999

    report = rank_deregistration_risk(metagraph)

    assert report["immune_uid_count"] == 4
    assert report["next_deregistration_candidate"] == 1
    assert report["rows"][0]["uid"] == 1


def test_zero_immunity_period_and_single_uid():
    metagraph = {"block": 5, "immunity_period": 0, "neurons": [{"uid": 9, "incentive": 0.2}]}

    report = rank_deregistration_risk(metagraph)

    assert report["netuid"] is None
    (row,) = report["rows"]
    assert row["uid"] == 9
    assert row["hotkey"] is None
    assert row["immune"] is False
    assert row["rank_factor"] == 1.0
    assert row["risk_score"] == 0.5


def test_empty_and_all_inactive_snapshots():
    report = rank_deregistration_risk(
        {"block": 1, "immunity_period": 10, "neurons": [{"uid": 0, "active": False, "incentive": 0}]}
    )

    assert report["rows"] == []
    assert report["active_uid_count"] == 0
    assert report["inactive_uid_count"] == 1
    assert report["next_deregistration_candidate"] is None
    assert "_No active UIDs in snapshot._" in render_markdown(report)


def test_top_option_limits_rows_only():
    report = rank_deregistration_risk(_metagraph(), options={"top": 2})

    assert [row["uid"] for row in report["rows"]] == [2, 1]
    assert report["active_uid_count"] == 4


def test_input_is_not_mutated():
    metagraph = _metagraph()
    original = copy.deepcopy(metagraph)

    rank_deregistration_risk(metagraph)

    assert metagraph == original


@pytest.mark.parametrize(
    ("mutate", "error", "message"),
    [
        (lambda m: m.pop("block"), ValueError, "missing 'block'"),
        (lambda m: m.update(block=-1), ValueError, "block"),
        (lambda m: m.update(neurons="x"), TypeError, "neurons"),
        (lambda m: m["neurons"].append({"uid": 0, "pruning_score": 1}), ValueError, "duplicate uid 0"),
        (lambda m: m["neurons"][0].update(pruning_score=float("nan")), ValueError, "finite"),
        (lambda m: m["neurons"][0].update(pruning_score=-1), ValueError, "non-negative"),
        (lambda m: m["neurons"][0].update(pruning_score=True), TypeError, "number"),
        (lambda m: m["neurons"][0].update(registered_at_block=10_001), ValueError, "after snapshot"),
        (lambda m: m["neurons"][0].update(active="yes"), ValueError, "boolean"),
        (lambda m: m.update(max_burn=0.5), ValueError, "max_burn"),
    ],
)
def test_invalid_metagraph_raises(mutate, error, message):
    metagraph = _metagraph()
    mutate(metagraph)

    with pytest.raises(error, match=message):
        rank_deregistration_risk(metagraph)


def test_explicit_metric_requires_values():
    metagraph = _metagraph()
    del metagraph["neurons"][0]["incentive"]

    with pytest.raises(ValueError, match="uid 0 is missing 'incentive'"):
        rank_deregistration_risk(metagraph, options={"rank_by": "incentive"})


@pytest.mark.parametrize(
    "options",
    [{"rank_by": "stake"}, {"top": 0}, {"top": True}, {"colour": "red"}],
)
def test_invalid_options_raise(options):
    with pytest.raises(ValueError):
        rank_deregistration_risk(_metagraph(), options=options)


def test_markdown_table_output():
    markdown = render_markdown(rank_deregistration_risk(_metagraph()))
    lines = markdown.splitlines()

    assert lines[0] == "# Miner deregistration risk report (netuid 7)"
    assert "- Next deregistration candidate: 2" in lines
    header = lines.index(
        "| # | UID | Hotkey | Metric | Pruning rank | Immune | Immunity left (blocks) | Risk score | Tier |"
    )
    assert lines[header + 2] == "| 1 | 2 | hk-2 | 0.02 | 2 | no | 0 | 0.666667 | high |"
    assert lines[header + 3] == "| 2 | 1 | hk-1 | 0.01 | 1 | yes | 500 | 0.5 | elevated |"
    assert lines[-1] == f"> {DISCLAIMER}"
    assert markdown == render_markdown(rank_deregistration_risk(_metagraph()))


def test_markdown_escapes_pipes_in_hotkeys():
    metagraph = {"block": 0, "immunity_period": 0, "neurons": [{"uid": 0, "hotkey": "a|b", "incentive": 0}]}

    assert "| a\\|b |" in render_markdown(rank_deregistration_risk(metagraph))


def test_cli_json_output(tmp_path, capsys):
    path = tmp_path / "metagraph.json"
    path.write_text(json.dumps(_metagraph()), encoding="utf-8")

    assert main(["--metagraph", str(path), "--format", "json"]) == 0
    out = capsys.readouterr().out

    assert json.loads(out) == rank_deregistration_risk(_metagraph())
    assert out == json.dumps(rank_deregistration_risk(_metagraph()), indent=2, sort_keys=True) + "\n"


def test_cli_markdown_output_with_top(tmp_path, capsys):
    path = tmp_path / "metagraph.json"
    path.write_text(json.dumps(_metagraph()), encoding="utf-8")

    assert main(["--metagraph", str(path), "--format", "markdown", "--top", "1"]) == 0
    out = capsys.readouterr().out

    assert out == render_markdown(rank_deregistration_risk(_metagraph(), options={"top": 1}))


def test_cli_reports_bad_input(tmp_path, capsys):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")

    assert main(["--metagraph", str(path)]) == 1
    assert capsys.readouterr().err.startswith("error:")
    assert main(["--metagraph", str(tmp_path / "missing.json")]) == 1
