import copy
import json

import pytest

from subnet_upgrade_radar.yuma_zero_explainer import (
    CODE_BELOW_THRESHOLD_STAKE,
    CODE_BURN_SINK_MAJORITY,
    CODE_CONSENSUS_SPLIT,
    CODE_IMMUNITY_OR_REGISTRATION_AGE,
    CODE_WEIGHT_UPDATE_LAG,
    DISCLAIMER,
    ROOT_CAUSE_CODES,
    explain_zero_emission,
    main,
)

BLOCK = 10_000


def _metagraph():
    return {
        "netuid": 7,
        "block": BLOCK,
        "immunity_period": 4096,
        "neurons": [
            {"uid": 0, "stake": 0.0, "registered_at_block": 1, "last_update": 9990},
            {"uid": 1, "stake": 6000.0, "validator_permit": True, "last_update": 9990},
            {"uid": 2, "stake": 4000.0, "validator_permit": True, "last_update": 9980},
            {"uid": 3, "stake": 0.0, "registered_at_block": 100, "emission": 0.0},
            {"uid": 4, "stake": 0.0, "registered_at_block": 100, "emission": 1.5},
            {"uid": 5, "stake": 50.0, "validator_permit": True, "last_update": 9990},
        ],
    }


def _weights():
    return {
        "weights": {
            "1": {"3": 0.5, "4": 0.5},
            "2": {"3": 0.5, "4": 0.5},
        }
    }


def _set(metagraph, uid, **fields):
    for neuron in metagraph["neurons"]:
        if neuron["uid"] == uid:
            neuron.update(fields)


def test_healthy_uid_has_no_root_cause():
    res = explain_zero_emission(_metagraph(), _weights(), 3)
    assert res["status"] == "no_root_cause_found"
    assert res["codes"] == []
    assert res["root_causes"] == []
    assert res["supporting_stake_fraction"] == 1.0
    assert res["uid"] == 3
    assert res["netuid"] == 7
    assert res["block"] == BLOCK
    assert res["emission"] == 0.0
    assert res["disclaimer"] == DISCLAIMER
    assert "not financial, tax, or investment advice" in res["disclaimer"]


def test_nonzero_emission_status():
    res = explain_zero_emission(_metagraph(), _weights(), 4)
    assert res["status"] == "emission_nonzero"
    assert res["emission"] == 1.5


def test_validator_view_is_sorted_and_normalised():
    weights = {"weights": {"2": {"3": 2, "4": 2}, "1": {"3": 1, "4": 3}}}
    res = explain_zero_emission(_metagraph(), weights, 3)
    assert [v["uid"] for v in res["validators"]] == [1, 2]
    v1, v2 = res["validators"]
    assert v1["weight_on_uid"] == 0.25
    assert v2["weight_on_uid"] == 0.5
    assert v1["eligible"] and v2["eligible"]
    assert v1["update_age"] == 10
    assert v1["stale"] is False


def test_consensus_split():
    weights = {"weights": {"1": {"4": 1.0}, "2": {"3": 1.0}}}
    res = explain_zero_emission(_metagraph(), weights, 3)
    assert res["status"] == "diagnosed"
    assert res["codes"] == [CODE_CONSENSUS_SPLIT]
    cause = res["root_causes"][0]
    assert cause["evidence"] == {
        "kappa": 0.5,
        "supporting_stake_fraction": 0.4,
        "supporting_validators": [2],
        "non_supporting_validators": [1],
    }
    assert cause["summary"]
    assert cause["remediation"]


def test_burn_sink_majority():
    weights = {"weights": {"1": {"0": 0.9, "3": 0.1}, "2": {"0": 0.8, "3": 0.2}}}
    res = explain_zero_emission(_metagraph(), weights, 3)
    assert res["codes"] == [CODE_BURN_SINK_MAJORITY]
    evidence = res["root_causes"][0]["evidence"]
    assert evidence["burn_sink_uid"] == 0
    assert evidence["stake_weighted_burn_share"] == pytest.approx(0.86)


def test_burn_sink_not_flagged_for_uid_zero():
    weights = {"weights": {"1": {"0": 1.0}, "2": {"0": 1.0}}}
    res = explain_zero_emission(_metagraph(), weights, 0)
    assert CODE_BURN_SINK_MAJORITY not in res["codes"]


def test_immunity_window():
    mg = _metagraph()
    _set(mg, 3, registered_at_block=9000)
    res = explain_zero_emission(mg, _weights(), 3)
    assert res["codes"] == [CODE_IMMUNITY_OR_REGISTRATION_AGE]
    evidence = res["root_causes"][0]["evidence"]
    assert evidence["in_immunity_window"] is True
    assert evidence["registration_age_blocks"] == 1000
    assert evidence["validators_updated_since_registration"] == [1, 2]


def test_registration_after_last_weight_updates():
    mg = _metagraph()
    _set(mg, 3, registered_at_block=9995)
    res = explain_zero_emission(mg, _weights(), 3, options={"immunity_period": 0})
    assert res["codes"] == [CODE_IMMUNITY_OR_REGISTRATION_AGE]
    evidence = res["root_causes"][0]["evidence"]
    assert evidence["in_immunity_window"] is False
    assert evidence["validators_updated_since_registration"] == []

    # One validator has updated since registration, so the UID is visible.
    _set(mg, 3, registered_at_block=9985)
    res = explain_zero_emission(mg, _weights(), 3, options={"immunity_period": 0})
    assert res["codes"] == []


def test_immunity_period_defaults_when_metagraph_omits_it():
    mg = _metagraph()
    del mg["immunity_period"]
    _set(mg, 3, registered_at_block=BLOCK - 4095)
    res = explain_zero_emission(mg, _weights(), 3)
    assert res["options"]["immunity_period"] == 4096
    assert res["codes"] == [CODE_IMMUNITY_OR_REGISTRATION_AGE]


def test_weight_update_lag():
    mg = _metagraph()
    _set(mg, 1, last_update=BLOCK - 1000)
    res = explain_zero_emission(mg, _weights(), 3)
    assert res["codes"] == [CODE_WEIGHT_UPDATE_LAG]
    assert res["root_causes"][0]["evidence"] == {
        "max_weight_age": 360,
        "stale_validators": [1],
        "stale_stake_fraction": 0.6,
    }


def test_minor_lag_below_stale_fraction_is_ignored():
    mg = _metagraph()
    _set(mg, 2, last_update=BLOCK - 1000)
    res = explain_zero_emission(mg, _weights(), 3)
    assert res["codes"] == []


def test_missing_last_update_counts_as_stale():
    mg = _metagraph()
    _set(mg, 1, last_update=None)
    _set(mg, 2, last_update=None)
    res = explain_zero_emission(mg, _weights(), 3)
    assert CODE_WEIGHT_UPDATE_LAG in res["codes"]
    assert res["validators"][0]["update_age"] is None


def test_below_threshold_stake_supporters_only():
    weights = {
        "weights": {"1": {"4": 1.0}, "2": {"4": 1.0}, "5": {"3": 1.0}},
    }
    res = explain_zero_emission(_metagraph(), weights, 3)
    assert res["codes"] == [CODE_BELOW_THRESHOLD_STAKE, CODE_CONSENSUS_SPLIT]
    assert res["root_causes"][0]["evidence"] == {
        "min_stake": 1000.0,
        "eligible_validators": [1, 2],
        "below_threshold_supporters": [5],
    }


def test_below_threshold_when_no_validator_is_eligible():
    weights = {"weights": {"5": {"3": 1.0}}}
    res = explain_zero_emission(_metagraph(), weights, 3)
    assert res["codes"] == [CODE_BELOW_THRESHOLD_STAKE]
    assert res["supporting_stake_fraction"] == 0.0


def test_validator_without_permit_is_ineligible():
    mg = _metagraph()
    _set(mg, 1, validator_permit=False)
    _set(mg, 2, validator_permit=False)
    res = explain_zero_emission(mg, _weights(), 3)
    assert res["codes"] == [CODE_BELOW_THRESHOLD_STAKE]


def test_options_override_threshold():
    res = explain_zero_emission(
        _metagraph(), {"weights": {"5": {"3": 1.0}}}, 3, options={"min_stake": 10}
    )
    assert res["codes"] == []
    assert res["options"]["min_stake"] == 10.0


def test_multiple_causes_follow_fixed_order():
    mg = _metagraph()
    _set(mg, 3, registered_at_block=9500)
    _set(mg, 1, last_update=1)
    _set(mg, 2, last_update=1)
    weights = {"weights": {"1": {"0": 1.0}, "2": {"0": 1.0}, "5": {"3": 1.0}}}
    res = explain_zero_emission(mg, weights, 3)
    assert res["codes"] == list(ROOT_CAUSE_CODES)
    for cause in res["root_causes"]:
        assert set(cause) == {"code", "summary", "evidence", "remediation"}


def test_output_is_deterministic_and_inputs_untouched():
    mg, weights = _metagraph(), {"weights": {"2": {"3": 1}, "1": {"4": 1}}}
    snapshot = copy.deepcopy((mg, weights))
    first = explain_zero_emission(mg, weights, 3)
    second = explain_zero_emission(mg, weights, 3)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert (mg, weights) == snapshot


def test_zero_sum_weight_rows_are_ignored():
    weights = {"weights": {"1": {"3": 0}, "2": {"3": 1.0}}}
    res = explain_zero_emission(_metagraph(), weights, 3)
    assert [v["uid"] for v in res["validators"]] == [2]


def test_no_weight_rows_reports_below_threshold():
    res = explain_zero_emission(_metagraph(), {"weights": {}}, 3)
    assert res["codes"] == [CODE_BELOW_THRESHOLD_STAKE]
    assert res["validators"] == []


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda mg, w: mg.pop("block"), "metagraph.block is required"),
        (lambda mg, w: mg.update(neurons="x"), "neurons must be a list"),
        (lambda mg, w: mg["neurons"].append({"uid": 1}), "duplicate neuron uid 1"),
        (lambda mg, w: w.update(weights=[]), "weights.weights must map"),
        (lambda mg, w: w["weights"].update({"9": {"3": 1}}), "validator uid 9 not found"),
        (lambda mg, w: w["weights"].update({"1": {"3": -1}}), "must be non-negative"),
        (lambda mg, w: _set(mg, 1, stake="lots"), "stake of uid 1 must be a number"),
    ],
)
def test_invalid_inputs_raise(mutate, message):
    mg, weights = _metagraph(), _weights()
    mutate(mg, weights)
    with pytest.raises(ValueError, match=message):
        explain_zero_emission(mg, weights, 3)


def test_unknown_uid_and_bad_options_raise():
    with pytest.raises(ValueError, match="uid 42 not found"):
        explain_zero_emission(_metagraph(), _weights(), 42)
    with pytest.raises(ValueError, match="unknown option"):
        explain_zero_emission(_metagraph(), _weights(), 3, options={"nope": 1})
    with pytest.raises(ValueError, match="kappa must be between 0 and 1"):
        explain_zero_emission(_metagraph(), _weights(), 3, options={"kappa": 2})
    with pytest.raises(ValueError, match="uid must be"):
        explain_zero_emission(_metagraph(), _weights(), -1)


def _write_fixtures(tmp_path, metagraph, weights):
    mg_path = tmp_path / "metagraph.json"
    w_path = tmp_path / "weights.json"
    mg_path.write_text(json.dumps(metagraph), encoding="utf-8")
    w_path.write_text(json.dumps(weights), encoding="utf-8")
    return str(mg_path), str(w_path)


def test_cli_prints_json(tmp_path, capsys):
    weights = {"weights": {"1": {"0": 1.0}, "2": {"0": 1.0}}}
    mg_path, w_path = _write_fixtures(tmp_path, _metagraph(), weights)
    code = main(["--metagraph", mg_path, "--weights", w_path, "--uid", "3"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["codes"] == [CODE_BURN_SINK_MAJORITY, CODE_CONSENSUS_SPLIT]
    assert out["disclaimer"] == DISCLAIMER


def test_cli_reports_errors(tmp_path, capsys):
    mg_path, w_path = _write_fixtures(tmp_path, _metagraph(), _weights())
    code = main(["--metagraph", mg_path, "--weights", w_path, "--uid", "42"])
    assert code == 2
    assert "uid 42 not found" in capsys.readouterr().err

    missing = str(tmp_path / "missing.json")
    code = main(["--metagraph", missing, "--weights", w_path, "--uid", "3"])
    assert code == 2
