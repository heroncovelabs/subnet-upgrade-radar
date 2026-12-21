"""Detect high-stake validators falling back to a 100% UID-0 burn (stdlib only).

Some subnet validators, when their scoring pipeline breaks, stop setting live
miner weights and instead put the entire weight vector on UID 0 (the subnet
owner / burn UID).  When a validator with meaningful stake does this, miner
incentive on the subnet collapses at the next epoch, so operators want to hear
about it immediately rather than at the next scheduled digest.

A snapshot is an iterable of :class:`ValidatorWeights` records, one per
validator hotkey, holding the validator's stake and its weight vector
``{uid: weight}``.  Each weight vector is classified as:

* ``"live"`` -- at least one non-burn UID carries a positive weight.
* ``"burn"`` -- every positive weight sits on the burn UID (100% burn).
* ``"idle"`` -- no positive weight at all (nothing set yet).

:func:`detect_burn_fallbacks` compares two snapshots and raises one
:class:`BurnFallbackAlert` per validator that was ``"live"`` in the previous
snapshot, is ``"burn"`` in the current one, and holds at least ``min_stake``
in the current snapshot.  Validators missing from either snapshot, or whose
previous state was ``"idle"`` or already ``"burn"``, never alert: only a
fresh switch away from live miner weights is reported.

Stakes are exact (``int`` or finite ``Decimal``); weights are non-negative
``int`` values as stored on chain.  ``bool`` and ``float`` are rejected.
Alerts are ordered by decreasing stake, then by hotkey.  Everything is pure:
no I/O, no clocks, no randomness.  :func:`render_burn_fallback_message` turns
alerts into a plain-text notice suitable for the public repo status feed or a
private repo on-call channel, signed "The Ormas team".
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

__all__ = [
    "DEFAULT_BURN_UID",
    "SIGNATURE",
    "STATE_BURN",
    "STATE_IDLE",
    "STATE_LIVE",
    "BurnFallbackAlert",
    "ValidatorWeights",
    "classify_weights",
    "detect_burn_fallbacks",
    "render_burn_fallback_message",
]

DEFAULT_BURN_UID = 0
"""UID that receives burned weight on Bittensor subnets."""

STATE_LIVE = "live"
STATE_BURN = "burn"
STATE_IDLE = "idle"

SIGNATURE = "The Ormas team"
"""Signature appended to every rendered external message."""


@dataclass(frozen=True)
class ValidatorWeights:
    """One validator's stake and weight vector in a snapshot.

    Attributes:
        hotkey: Validator hotkey (SS58 address or any non-empty label).
        stake: Validator stake as an ``int`` (rao) or finite ``Decimal`` (TAO).
        weights: Mapping of miner UID to the raw on-chain weight it receives.
    """

    hotkey: str
    stake: int | Decimal
    weights: Mapping[int, int]


@dataclass(frozen=True)
class BurnFallbackAlert:
    """A high-stake validator that switched from live weights to 100% burn.

    Attributes:
        hotkey: Validator hotkey.
        stake: Stake held in the current snapshot.
        burn_uid: UID now receiving all of the validator's weight.
        previous_live_uids: Number of non-burn UIDs that previously had weight.
        previous_burn_share: Fraction of the previous weight already on the
            burn UID (``Fraction(0)`` when the validator burned nothing).
        detail: Human-readable one-line explanation.
    """

    hotkey: str
    stake: int | Decimal
    burn_uid: int
    previous_live_uids: int
    previous_burn_share: Fraction
    detail: str


def _uid(value: Any, field: str) -> int:
    """Return ``value`` as a non-negative int UID."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")
    return value


def _stake(value: Any, field: str) -> int | Decimal:
    """Return ``value`` as a finite non-negative ``int`` or ``Decimal``."""
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise TypeError(f"{field} must be an int or Decimal, got {type(value).__name__}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return value


def _weights(value: Any, hotkey: str) -> dict[int, int]:
    """Validate a weight vector and return it as a plain ``{uid: weight}`` dict."""
    if not isinstance(value, Mapping):
        raise TypeError(f"weights of {hotkey!r} must be a mapping, got {type(value).__name__}")
    result: dict[int, int] = {}
    for raw_uid, raw_weight in value.items():
        uid = _uid(raw_uid, f"uid in weights of {hotkey!r}")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, int):
            raise TypeError(
                f"weight for uid {uid} of {hotkey!r} must be an int, got {type(raw_weight).__name__}"
            )
        if raw_weight < 0:
            raise ValueError(f"weight for uid {uid} of {hotkey!r} must be >= 0, got {raw_weight}")
        result[uid] = raw_weight
    return result


def _snapshot(records: Any, name: str) -> dict[str, ValidatorWeights]:
    """Validate a snapshot and index it by hotkey."""
    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(f"{name} must be an iterable of ValidatorWeights records")
    result: dict[str, ValidatorWeights] = {}
    for record in records:
        if not isinstance(record, ValidatorWeights):
            raise TypeError(f"{name} entries must be ValidatorWeights, got {type(record).__name__}")
        if not isinstance(record.hotkey, str) or not record.hotkey.strip():
            raise ValueError(f"{name} has a validator with an empty or non-string hotkey")
        if record.hotkey in result:
            raise ValueError(f"{name} has duplicate hotkey {record.hotkey!r}")
        result[record.hotkey] = ValidatorWeights(
            hotkey=record.hotkey,
            stake=_stake(record.stake, f"stake of {record.hotkey!r}"),
            weights=_weights(record.weights, record.hotkey),
        )
    return result


def classify_weights(weights: Mapping[int, int], *, burn_uid: int = DEFAULT_BURN_UID) -> str:
    """Return ``"live"``, ``"burn"`` or ``"idle"`` for one weight vector.

    Raises:
        TypeError: for a non-mapping vector, non-int UIDs or weights, or bools.
        ValueError: for negative UIDs or weights.
    """
    burn_uid = _uid(burn_uid, "burn_uid")
    vector = _weights(weights, "validator")
    return _classify(vector, burn_uid)


def _classify(vector: Mapping[int, int], burn_uid: int) -> str:
    """Classify an already validated weight vector."""
    if any(weight > 0 for uid, weight in vector.items() if uid != burn_uid):
        return STATE_LIVE
    if vector.get(burn_uid, 0) > 0:
        return STATE_BURN
    return STATE_IDLE


def _alert(
    previous: ValidatorWeights, current: ValidatorWeights, burn_uid: int
) -> BurnFallbackAlert:
    """Build the alert for a validator known to have switched to full burn."""
    total = sum(previous.weights.values())
    burn_share = Fraction(previous.weights.get(burn_uid, 0), total)
    live_uids = sum(1 for uid, weight in previous.weights.items() if uid != burn_uid and weight > 0)
    return BurnFallbackAlert(
        hotkey=current.hotkey,
        stake=current.stake,
        burn_uid=burn_uid,
        previous_live_uids=live_uids,
        previous_burn_share=burn_share,
        detail=(
            f"Validator {current.hotkey} (stake {current.stake}) switched from live weights "
            f"on {live_uids} miner UID(s) to 100% burn on UID {burn_uid}."
        ),
    )


def detect_burn_fallbacks(
    previous: Iterable[ValidatorWeights],
    current: Iterable[ValidatorWeights],
    *,
    min_stake: int | Decimal,
    burn_uid: int = DEFAULT_BURN_UID,
) -> list[BurnFallbackAlert]:
    """Alert on validators that moved from live miner weights to 100% burn.

    A validator alerts when it is ``"live"`` in ``previous``, ``"burn"`` in
    ``current`` and its current stake is at least ``min_stake`` (inclusive).
    Alerts are ordered by decreasing stake, then by increasing hotkey.  The
    caller's inputs are never mutated.

    Raises:
        TypeError: for non-iterable snapshots, entries that are not
            :class:`ValidatorWeights`, or badly typed stakes, UIDs or weights.
        ValueError: for empty or duplicate hotkeys, negative or non-finite
            stakes, negative UIDs or weights, or a negative ``min_stake``.
    """
    threshold = _stake(min_stake, "min_stake")
    burn_uid = _uid(burn_uid, "burn_uid")
    before = _snapshot(previous, "previous")
    after = _snapshot(current, "current")

    alerts = [
        _alert(before[hotkey], record, burn_uid)
        for hotkey, record in after.items()
        if hotkey in before
        and record.stake >= threshold
        and _classify(before[hotkey].weights, burn_uid) == STATE_LIVE
        and _classify(record.weights, burn_uid) == STATE_BURN
    ]
    alerts.sort(key=lambda alert: (-alert.stake, alert.hotkey))
    return alerts


def render_burn_fallback_message(alerts: Iterable[BurnFallbackAlert]) -> str:
    """Render alerts as a plain-text notice signed by :data:`SIGNATURE`.

    Alerts are listed in the order given.  An empty iterable renders an
    all-clear notice so a scheduled job can still post a heartbeat.
    """
    items = list(alerts)
    for item in items:
        if not isinstance(item, BurnFallbackAlert):
            raise TypeError(f"alerts must be BurnFallbackAlert records, got {type(item).__name__}")
    if not items:
        lines = ["No validator burn fallback detected."]
    else:
        lines = [f"Validator burn fallback detected on {len(items)} validator(s):"]
        lines.extend(f"- {item.detail}" for item in items)
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines)
