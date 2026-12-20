"""Explain why a miner UID received zero emission from offline snapshots.

Pure stdlib; no network I/O. Inspects a metagraph snapshot and a validator
weight snapshot and reports deterministic root-cause codes with evidence and
plain-English remediation hints. Strictly read-only informational analytics.

Metagraph snapshot (JSON object)::

    {
      "netuid": 1,
      "block": 10000,
      "immunity_period": 4096,          # optional
      "neurons": [
        {"uid": 0, "stake": 5000.0, "validator_permit": true,
         "registered_at_block": 10, "last_update": 9990, "emission": 0.0},
        ...
      ]
    }

Weight snapshot (JSON object) mapping validator UID to its weight row::

    {"weights": {"1": {"0": 0.7, "5": 0.3}, "2": {"5": 1.0}}}

A validator is *eligible* when its stake is at least ``min_stake`` and its
``validator_permit`` is not false. Only eligible validators count towards
consensus. Rows are normalised to sum to 1 before analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Mapping, Sequence

__all__ = [
    "explain_zero_emission",
    "main",
    "DEFAULT_OPTIONS",
    "DISCLAIMER",
    "ROOT_CAUSE_CODES",
    "CODE_CONSENSUS_SPLIT",
    "CODE_BURN_SINK_MAJORITY",
    "CODE_IMMUNITY_OR_REGISTRATION_AGE",
    "CODE_WEIGHT_UPDATE_LAG",
    "CODE_BELOW_THRESHOLD_STAKE",
]

CODE_CONSENSUS_SPLIT = "VALIDATOR_STAKE_CONSENSUS_SPLIT"
CODE_BURN_SINK_MAJORITY = "BURN_SINK_MAJORITY"
CODE_IMMUNITY_OR_REGISTRATION_AGE = "IMMUNITY_OR_REGISTRATION_AGE"
CODE_WEIGHT_UPDATE_LAG = "WEIGHT_UPDATE_LAG"
CODE_BELOW_THRESHOLD_STAKE = "BELOW_THRESHOLD_STAKE"

# Fixed reporting order for root causes.
ROOT_CAUSE_CODES = (
    CODE_BELOW_THRESHOLD_STAKE,
    CODE_IMMUNITY_OR_REGISTRATION_AGE,
    CODE_WEIGHT_UPDATE_LAG,
    CODE_BURN_SINK_MAJORITY,
    CODE_CONSENSUS_SPLIT,
)

BURN_SINK_UID = 0

DEFAULT_OPTIONS = {
    # Minimum validator stake for its weights to count towards consensus.
    "min_stake": 1000.0,
    # Stake fraction that must weight a UID for it to reach consensus.
    "kappa": 0.5,
    # Stake-weighted share of weight on UID 0 that counts as a burn majority.
    "burn_majority": 0.5,
    # Blocks after which a validator's last weight update is considered stale.
    "max_weight_age": 360,
    # Share of eligible stake that must be stale to flag weight update lag.
    "stale_stake_fraction": 0.5,
    # Used when the metagraph snapshot does not carry its own value.
    "immunity_period": 4096,
}

DISCLAIMER = (
    "Read-only informational analytics derived from offline snapshots. "
    "This output is not financial, tax, or investment advice and does not "
    "recommend any staking, trading, or registration action."
)

_REMEDIATION = {
    CODE_BELOW_THRESHOLD_STAKE: (
        "Weights on this UID come only from validators below the stake "
        "threshold or without a validator permit, so they are not counted. "
        "Confirm the miner is reachable by permitted validators and compare "
        "the threshold in options with the subnet's current hyperparameters."
    ),
    CODE_IMMUNITY_OR_REGISTRATION_AGE: (
        "The UID is new: it is inside its immunity window or validators have "
        "not set weights since it registered. Keep the miner online and "
        "re-check after the next validator weight updates."
    ),
    CODE_WEIGHT_UPDATE_LAG: (
        "Most eligible validator stake has not updated weights recently, so "
        "consensus reflects an older view of the subnet. Re-check once "
        "validators submit fresh weights; no miner-side change is implied."
    ),
    CODE_BURN_SINK_MAJORITY: (
        "Validators direct most of their weight to UID 0, the burn sink, "
        "leaving little emission for miners. This is a subnet-level setting; "
        "review the subnet's published incentive mechanism notes."
    ),
    CODE_CONSENSUS_SPLIT: (
        "Eligible validators disagree about this UID and the stake weighting "
        "it is below the consensus threshold, so its weights are clipped. "
        "Compare the miner's responses against the subnet's validation logic "
        "to see why some validators score it zero."
    ),
}


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return float(value)


def _uid(value: Any, field: str) -> int:
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer uid")
    return value


def _optional_block(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer block")
    return value


def _round(value: float) -> float:
    return round(value, 6)


def _resolve_options(metagraph: Mapping, options: Mapping | None) -> dict:
    resolved = dict(DEFAULT_OPTIONS)
    if metagraph.get("immunity_period") is not None:
        resolved["immunity_period"] = metagraph["immunity_period"]
    for key, value in (options or {}).items():
        if key not in DEFAULT_OPTIONS:
            raise ValueError(f"unknown option {key!r}")
        resolved[key] = value
    for key, value in resolved.items():
        resolved[key] = _number(value, key)
    for key in ("kappa", "burn_majority", "stale_stake_fraction"):
        if resolved[key] > 1:
            raise ValueError(f"{key} must be between 0 and 1")
    for key in ("max_weight_age", "immunity_period"):
        resolved[key] = int(resolved[key])
    return resolved


def _parse_neurons(metagraph: Mapping) -> dict[int, Mapping]:
    neurons = metagraph.get("neurons")
    if not isinstance(neurons, Sequence) or isinstance(neurons, (str, bytes)):
        raise ValueError("metagraph.neurons must be a list")
    by_uid: dict[int, Mapping] = {}
    for neuron in neurons:
        if not isinstance(neuron, Mapping):
            raise ValueError("each neuron must be an object")
        uid = _uid(neuron.get("uid"), "neuron uid")
        if uid in by_uid:
            raise ValueError(f"duplicate neuron uid {uid}")
        by_uid[uid] = neuron
    return by_uid


def _parse_weights(weights: Mapping) -> dict[int, dict[int, float]]:
    rows = weights.get("weights")
    if not isinstance(rows, Mapping):
        raise ValueError("weights.weights must map validator uid to a weight row")
    parsed: dict[int, dict[int, float]] = {}
    for raw_validator, row in rows.items():
        validator = _uid(raw_validator, "validator uid")
        if validator in parsed:
            raise ValueError(f"duplicate validator uid {validator}")
        if not isinstance(row, Mapping):
            raise ValueError(f"weight row of validator {validator} must be an object")
        values = {
            _uid(target, f"target uid of validator {validator}"): _number(
                w, f"weight {validator}->{target}"
            )
            for target, w in row.items()
        }
        total = sum(values.values())
        if total > 0:
            parsed[validator] = {t: w / total for t, w in values.items()}
    return parsed


def _cause(code: str, summary: str, evidence: dict) -> dict:
    return {
        "code": code,
        "summary": summary,
        "evidence": evidence,
        "remediation": _REMEDIATION[code],
    }


def explain_zero_emission(
    metagraph: Mapping[str, Any],
    weights: Mapping[str, Any],
    uid: int,
    *,
    options: Mapping[str, Any] | None = None,
) -> dict:
    """Diagnose why ``uid`` received zero emission.

    ``options`` may override any key of :data:`DEFAULT_OPTIONS`. Returns a dict
    with ``uid``, ``netuid``, ``block``, ``emission``, ``status``
    (``"diagnosed"``, ``"no_root_cause_found"`` or ``"emission_nonzero"``),
    ``codes`` and ``root_causes`` (in :data:`ROOT_CAUSE_CODES` order, each
    with ``code``, ``summary``, ``evidence`` and ``remediation``),
    ``validators`` (per-validator view, sorted by uid), the resolved
    ``options`` and a ``disclaimer``.
    """
    if not isinstance(metagraph, Mapping):
        raise ValueError("metagraph must be an object")
    if not isinstance(weights, Mapping):
        raise ValueError("weights must be an object")
    uid = _uid(uid, "uid")
    opts = _resolve_options(metagraph, options)
    block = _optional_block(metagraph.get("block"), "metagraph.block")
    if block is None:
        raise ValueError("metagraph.block is required")
    neurons = _parse_neurons(metagraph)
    if uid not in neurons:
        raise ValueError(f"uid {uid} not found in metagraph")
    rows = _parse_weights(weights)

    validators = []
    for v_uid in sorted(rows):
        neuron = neurons.get(v_uid)
        if neuron is None:
            raise ValueError(f"validator uid {v_uid} not found in metagraph")
        stake = _number(neuron.get("stake", 0), f"stake of uid {v_uid}")
        permit = neuron.get("validator_permit", True) is not False
        last_update = _optional_block(
            neuron.get("last_update"), f"last_update of uid {v_uid}"
        )
        age = None if last_update is None else max(0, block - last_update)
        validators.append(
            {
                "uid": v_uid,
                "stake": _round(stake),
                "validator_permit": permit,
                "eligible": permit and stake >= opts["min_stake"],
                "last_update": last_update,
                "update_age": age,
                "stale": age is None or age > opts["max_weight_age"],
                "weight_on_uid": _round(rows[v_uid].get(uid, 0.0)),
                "weight_on_burn_sink": _round(rows[v_uid].get(BURN_SINK_UID, 0.0)),
            }
        )

    eligible = [v for v in validators if v["eligible"]]
    ineligible = [v for v in validators if not v["eligible"]]
    eligible_stake = sum(v["stake"] for v in eligible)
    supporters = [v for v in eligible if v["weight_on_uid"] > 0]
    support_fraction = (
        sum(v["stake"] for v in supporters) / eligible_stake if eligible_stake else 0.0
    )
    causes: dict[str, dict] = {}

    ineligible_supporters = [v["uid"] for v in ineligible if v["weight_on_uid"] > 0]
    if not eligible or (ineligible_supporters and not supporters):
        causes[CODE_BELOW_THRESHOLD_STAKE] = _cause(
            CODE_BELOW_THRESHOLD_STAKE,
            "No validator weighting this UID meets the stake threshold.",
            {
                "min_stake": opts["min_stake"],
                "eligible_validators": [v["uid"] for v in eligible],
                "below_threshold_supporters": ineligible_supporters,
            },
        )

    neuron = neurons[uid]
    registered = _optional_block(
        neuron.get("registered_at_block"), f"registered_at_block of uid {uid}"
    )
    if registered is not None:
        reg_age = max(0, block - registered)
        in_immunity = reg_age < opts["immunity_period"]
        updated_since = [
            v["uid"]
            for v in eligible
            if v["last_update"] is not None and v["last_update"] >= registered
        ]
        if in_immunity or (eligible and not updated_since):
            causes[CODE_IMMUNITY_OR_REGISTRATION_AGE] = _cause(
                CODE_IMMUNITY_OR_REGISTRATION_AGE,
                "The UID registered recently relative to validator weight updates.",
                {
                    "registered_at_block": registered,
                    "registration_age_blocks": reg_age,
                    "immunity_period": opts["immunity_period"],
                    "in_immunity_window": in_immunity,
                    "validators_updated_since_registration": updated_since,
                },
            )

    if eligible_stake:
        stale = [v for v in eligible if v["stale"]]
        stale_fraction = sum(v["stake"] for v in stale) / eligible_stake
        if stale and stale_fraction >= opts["stale_stake_fraction"]:
            causes[CODE_WEIGHT_UPDATE_LAG] = _cause(
                CODE_WEIGHT_UPDATE_LAG,
                "Most eligible validator stake has stale weight updates.",
                {
                    "max_weight_age": opts["max_weight_age"],
                    "stale_validators": [v["uid"] for v in stale],
                    "stale_stake_fraction": _round(stale_fraction),
                },
            )

        burn_share = (
            sum(v["stake"] * v["weight_on_burn_sink"] for v in eligible)
            / eligible_stake
        )
        if uid != BURN_SINK_UID and burn_share >= opts["burn_majority"]:
            causes[CODE_BURN_SINK_MAJORITY] = _cause(
                CODE_BURN_SINK_MAJORITY,
                "Stake-weighted validator weight is concentrated on UID 0.",
                {
                    "burn_sink_uid": BURN_SINK_UID,
                    "stake_weighted_burn_share": _round(burn_share),
                    "burn_majority": opts["burn_majority"],
                },
            )

        if support_fraction < opts["kappa"]:
            causes[CODE_CONSENSUS_SPLIT] = _cause(
                CODE_CONSENSUS_SPLIT,
                "Stake weighting this UID is below the consensus threshold.",
                {
                    "kappa": opts["kappa"],
                    "supporting_stake_fraction": _round(support_fraction),
                    "supporting_validators": [v["uid"] for v in supporters],
                    "non_supporting_validators": [
                        v["uid"] for v in eligible if v["weight_on_uid"] <= 0
                    ],
                },
            )

    root_causes = [causes[code] for code in ROOT_CAUSE_CODES if code in causes]
    emission = neuron.get("emission")
    if emission is not None:
        emission = _round(_number(emission, f"emission of uid {uid}"))
    if emission:
        status = "emission_nonzero"
    elif root_causes:
        status = "diagnosed"
    else:
        status = "no_root_cause_found"

    return {
        "uid": uid,
        "netuid": metagraph.get("netuid"),
        "block": block,
        "emission": emission,
        "status": status,
        "codes": [c["code"] for c in root_causes],
        "root_causes": root_causes,
        "supporting_stake_fraction": _round(support_fraction),
        "validators": validators,
        "options": opts,
        "disclaimer": DISCLAIMER,
    }


def _load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m subnet_upgrade_radar.yuma_zero_explainer",
        description="Explain why a miner UID received zero emission "
        "(read-only, offline snapshots).",
    )
    parser.add_argument("--metagraph", required=True, help="metagraph snapshot JSON")
    parser.add_argument("--weights", required=True, help="validator weight snapshot JSON")
    parser.add_argument("--uid", required=True, type=int, help="miner UID to explain")
    args = parser.parse_args(argv)
    try:
        report = explain_zero_emission(
            _load_json(args.metagraph), _load_json(args.weights), args.uid
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
