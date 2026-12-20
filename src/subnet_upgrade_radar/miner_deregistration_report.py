"""Rank active UIDs of an offline metagraph snapshot by deregistration risk.

Strictly read-only informational analytics (stdlib only): the snapshot is read
from a fixture, nothing is submitted on chain and nothing is recommended.

The metagraph is a mapping such as::

    {
        "netuid": 7,
        "block": 10000,
        "immunity_period": 4096,
        "burn": 2.5, "min_burn": 0.5, "max_burn": 10.5,
        "registrations_this_interval": 3,
        "target_registrations_per_interval": 2,
        "neurons": [
            {"uid": 0, "hotkey": "5F...", "active": true,
             "registered_at_block": 9000, "incentive": 0.01,
             "pruning_score": 0.02}
        ]
    }

``block``, ``immunity_period`` and ``neurons`` are required; the burn and
registration fields are optional.  Neurons with ``"active": false`` are left
out of the ranking.  Each active UID gets three factors in ``[0, 1]``:

* ``rank_factor`` -- ``1`` for the lowest pruning rank (lowest
  ``pruning_score`` or ``incentive``), falling linearly to ``0`` for the
  highest;
* ``immunity_exposure`` -- ``1 - immunity_remaining_blocks / immunity_period``,
  so a freshly registered UID is ``0`` and a UID past its window is ``1``;
* ``burn_pressure`` -- subnet-wide: the larger of the burn's position between
  ``min_burn`` and ``max_burn`` and the ratio of registrations to target this
  interval (``0`` when neither is available).

``risk_score = rank_factor * immunity_exposure * (0.5 + 0.5 * burn_pressure)``.
Exact :class:`fractions.Fraction` arithmetic is used and ties are broken by
pruning rank then UID, so equal inputs always give byte-identical output.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

__all__ = [
    "DISCLAIMER",
    "RANK_METRICS",
    "RISK_TIERS",
    "rank_deregistration_risk",
    "render_markdown",
    "main",
]

DISCLAIMER = (
    "Read-only informational analytics derived from an offline metagraph snapshot. "
    "This report is not financial, tax, or investment advice, and it neither "
    "performs nor recommends any on-chain action."
)

RANK_METRICS = ("auto", "pruning_score", "incentive")
"""Accepted ``rank_by`` options; ``auto`` prefers ``pruning_score`` when every active UID has one."""

RISK_TIERS = ((Fraction(3, 5), "high"), (Fraction(3, 10), "elevated"))
"""Inclusive lower risk-score bound of each tier; anything below is ``"low"``."""

SCORE_DECIMALS = 6
"""Decimal places kept on reported ratios and scores."""

_DEFAULT_OPTIONS = {"rank_by": "auto", "top": None}


def _number(value: Any, label: str) -> Fraction:
    """Return ``value`` as an exact non-negative Fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return Fraction(value)


def _block(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    return value


def _ratio(value: Fraction) -> float:
    return round(float(value), SCORE_DECIMALS)


def _options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    if options is None:
        return dict(_DEFAULT_OPTIONS)
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping")
    unknown = sorted(set(options) - set(_DEFAULT_OPTIONS))
    if unknown:
        raise ValueError(f"unknown options: {', '.join(unknown)}")
    merged = {**_DEFAULT_OPTIONS, **options}
    if merged["rank_by"] not in RANK_METRICS:
        raise ValueError(f"rank_by must be one of {', '.join(RANK_METRICS)}, got {merged['rank_by']!r}")
    top = merged["top"]
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or top < 1):
        raise ValueError(f"top must be a positive integer or None, got {top!r}")
    return merged


def _active_neurons(neurons: Any) -> tuple[list[Mapping[str, Any]], int]:
    """Return validated active neurons and the number of inactive ones."""
    if isinstance(neurons, (str, bytes, Mapping)) or not isinstance(neurons, Sequence):
        raise TypeError("metagraph 'neurons' must be a list of neuron mappings")
    active: list[Mapping[str, Any]] = []
    inactive = 0
    seen: set[int] = set()
    for neuron in neurons:
        if not isinstance(neuron, Mapping):
            raise TypeError(f"each neuron must be a mapping, got {type(neuron).__name__}")
        if "uid" not in neuron:
            raise ValueError("neuron is missing 'uid'")
        uid = _block(neuron["uid"], "uid")
        if uid in seen:
            raise ValueError(f"duplicate uid {uid}")
        seen.add(uid)
        is_active = neuron.get("active", True)
        if not isinstance(is_active, bool):
            raise ValueError(f"active of uid {uid} must be a boolean, got {is_active!r}")
        if is_active:
            active.append(neuron)
        else:
            inactive += 1
    return active, inactive


def _rank_metric(neurons: list[Mapping[str, Any]], rank_by: str) -> str:
    if rank_by != "auto":
        return rank_by
    if neurons and all(neuron.get("pruning_score") is not None for neuron in neurons):
        return "pruning_score"
    return "incentive"


def _burn_pressure(metagraph: Mapping[str, Any]) -> dict[str, Any]:
    """Return the subnet-wide registration burn pressure breakdown."""
    fields = ("burn", "min_burn", "max_burn", "registrations_this_interval", "target_registrations_per_interval")
    values = {
        name: _number(metagraph[name], name) if metagraph.get(name) is not None else None for name in fields
    }
    components: list[Fraction] = []
    burn_position = None
    burn, low, high = values["burn"], values["min_burn"], values["max_burn"]
    if burn is not None and low is not None and high is not None:
        if high <= low:
            raise ValueError("max_burn must be greater than min_burn")
        burn_position = min(Fraction(1), max(Fraction(0), (burn - low) / (high - low)))
        components.append(burn_position)
    demand_ratio = None
    registrations, target = values["registrations_this_interval"], values["target_registrations_per_interval"]
    if registrations is not None and target:
        demand_ratio = min(Fraction(1), registrations / target)
        components.append(demand_ratio)
    pressure = max(components, default=Fraction(0))
    return {
        "pressure": pressure,
        "breakdown": {
            **{name: None if value is None else float(value) for name, value in values.items()},
            "burn_position": None if burn_position is None else _ratio(burn_position),
            "demand_ratio": None if demand_ratio is None else _ratio(demand_ratio),
            "pressure": _ratio(pressure),
        },
    }


def _tier(score: Fraction) -> str:
    for bound, name in RISK_TIERS:
        if score >= bound:
            return name
    return "low"


def rank_deregistration_risk(metagraph: Mapping[str, Any], *, options: Mapping[str, Any] | None = None) -> dict:
    """Rank active UIDs of ``metagraph`` by deregistration risk, highest first.

    ``options`` may set ``rank_by`` (one of :data:`RANK_METRICS`) and ``top``
    (keep only the first N rows).  ``next_deregistration_candidate`` is the
    lowest-ranked UID outside its immunity window, or the lowest-ranked UID
    overall when every active UID is still immune.  Raises ``TypeError`` or
    ``ValueError`` for malformed snapshots or options.
    """
    if not isinstance(metagraph, Mapping):
        raise TypeError("metagraph must be a mapping")
    opts = _options(options)
    for key in ("block", "immunity_period", "neurons"):
        if key not in metagraph:
            raise ValueError(f"metagraph is missing {key!r}")
    block = _block(metagraph["block"], "block")
    immunity_period = _block(metagraph["immunity_period"], "immunity_period")
    neurons, inactive = _active_neurons(metagraph["neurons"])
    metric = _rank_metric(neurons, opts["rank_by"])
    burn = _burn_pressure(metagraph)
    pressure_weight = Fraction(1, 2) + burn["pressure"] / 2

    entries = []
    for neuron in neurons:
        uid = neuron["uid"]
        if neuron.get(metric) is None:
            raise ValueError(f"uid {uid} is missing {metric!r}")
        value = _number(neuron[metric], f"{metric} of uid {uid}")
        registered = _block(neuron.get("registered_at_block", 0), f"registered_at_block of uid {uid}")
        if registered > block:
            raise ValueError(f"registered_at_block of uid {uid} is after snapshot block {block}")
        remaining = max(0, registered + immunity_period - block)
        entries.append({"uid": uid, "hotkey": neuron.get("hotkey"), "value": value, "remaining": remaining})

    entries.sort(key=lambda entry: (entry["value"], entry["uid"]))
    last_rank = len(entries) - 1
    rows = []
    for index, entry in enumerate(entries):
        rank_factor = Fraction(1) if last_rank == 0 else 1 - Fraction(index, last_rank)
        exposure = Fraction(1) if immunity_period == 0 else 1 - Fraction(entry["remaining"], immunity_period)
        score = rank_factor * exposure * pressure_weight
        rows.append(
            {
                "uid": entry["uid"],
                "hotkey": entry["hotkey"],
                "metric_value": float(entry["value"]),
                "pruning_rank": index + 1,
                "immune": entry["remaining"] > 0,
                "immunity_remaining_blocks": entry["remaining"],
                "rank_factor": _ratio(rank_factor),
                "immunity_exposure": _ratio(exposure),
                "risk_score": _ratio(score),
                "risk_tier": _tier(score),
                "_score": score,
            }
        )

    exposed = [row for row in rows if not row["immune"]]
    candidate = (exposed or rows)[0]["uid"] if rows else None
    rows.sort(key=lambda row: (-row["_score"], row["pruning_rank"]))
    for position, row in enumerate(rows, start=1):
        del row["_score"]
        row["position"] = position
    if opts["top"] is not None:
        rows = rows[: opts["top"]]

    return {
        "netuid": metagraph.get("netuid"),
        "block": block,
        "immunity_period": immunity_period,
        "rank_metric": metric,
        "active_uid_count": len(entries),
        "inactive_uid_count": inactive,
        "immune_uid_count": len(entries) - len(exposed),
        "burn_pressure": burn["breakdown"],
        "next_deregistration_candidate": candidate,
        "rows": rows,
        "disclaimer": DISCLAIMER,
    }


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a :func:`rank_deregistration_risk` report as a Markdown table."""
    netuid = report.get("netuid")
    title = "Miner deregistration risk report" + (f" (netuid {netuid})" if netuid is not None else "")
    burn = report["burn_pressure"]
    lines = [
        f"# {title}",
        "",
        f"- Snapshot block: {report['block']}",
        f"- Immunity period: {report['immunity_period']} blocks",
        f"- Rank metric: {report['rank_metric']}",
        f"- Active UIDs: {report['active_uid_count']} "
        f"(immune: {report['immune_uid_count']}, inactive excluded: {report['inactive_uid_count']})",
        f"- Registration burn pressure: {burn['pressure']}",
        f"- Next deregistration candidate: {_cell(report['next_deregistration_candidate'])}",
        "",
    ]
    if report["rows"]:
        lines += [
            "| # | UID | Hotkey | Metric | Pruning rank | Immune | Immunity left (blocks) | Risk score | Tier |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in report["rows"]:
            cells = (
                row["position"],
                row["uid"],
                row["hotkey"],
                row["metric_value"],
                row["pruning_rank"],
                row["immune"],
                row["immunity_remaining_blocks"],
                row["risk_score"],
                row["risk_tier"],
            )
            lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    else:
        lines.append("_No active UIDs in snapshot._")
    lines += ["", f"> {report['disclaimer']}", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m subnet_upgrade_radar.miner_deregistration_report",
        description="Rank active UIDs of an offline metagraph snapshot by deregistration risk (read-only).",
    )
    parser.add_argument("--metagraph", required=True, help="path to a metagraph snapshot JSON file")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument("--rank-by", choices=RANK_METRICS, default="auto")
    parser.add_argument("--top", type=int, default=None, help="only show the first N rows")
    args = parser.parse_args(argv)
    try:
        with open(args.metagraph, encoding="utf-8") as handle:
            metagraph = json.load(handle)
        report = rank_deregistration_risk(metagraph, options={"rank_by": args.rank_by, "top": args.top})
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_markdown(report), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
