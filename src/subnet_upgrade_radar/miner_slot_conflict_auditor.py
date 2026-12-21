"""Audit multi-worker miner slot bindings for sibling conflicts (stdlib only).

A single miner identity (``miner_id``) may run several worker processes
("runners"). Each runner must bind to its own ``miner_slot`` name, and every
sibling runner of one miner must credit the same SN76 UID. Each record is a
mapping describing one runner::

    {
        "runner_id": "worker-a",   # required, non-empty str
        "miner_id": "miner-1",     # required, non-empty str
        "miner_slot": "slot-0",    # required, non-empty str
        "uid": 12,                 # required, non-negative int
        "netuid": 76,              # optional, defaults to SN76
    }

The inventory is *injected*: nothing here performs I/O or reads clocks, so
equal inputs always produce equal findings.

:func:`audit_miner_slot_conflicts` returns one :class:`SlotFinding` per
problem, ordered by input index and then by rule id:

* :data:`RULE_MALFORMED` -- the record is not a mapping, a required string
  field is missing or blank, ``uid`` is not a non-negative integer, or
  ``netuid`` is not a non-negative integer. Each defect is its own finding.
* :data:`RULE_WRONG_SUBNET` -- the record declares a ``netuid`` other than
  :data:`SN76_NETUID`.
* :data:`RULE_DUPLICATE_SLOT` -- an earlier well-formed sibling under the same
  ``miner_id`` already bound this ``miner_slot``. Slot names are compared
  after trimming and case-folding.
* :data:`RULE_SPLIT_UID` -- the record credits a UID different from the one
  credited by the first well-formed sibling under the same ``miner_id``.

The first well-formed runner of a miner is authoritative; every later
conflicting sibling is flagged and names the index of that earlier runner.
Malformed records produce findings rather than exceptions; only a
non-iterable inventory (or a bare string, bytes or mapping) raises
``TypeError``.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "RULES",
    "RULE_DUPLICATE_SLOT",
    "RULE_MALFORMED",
    "RULE_SPLIT_UID",
    "RULE_WRONG_SUBNET",
    "SN76_NETUID",
    "SlotFinding",
    "audit_miner_slot_conflicts",
]

#: Subnet whose UIDs sibling runners are expected to credit.
SN76_NETUID = 76

#: Rule id for a malformed runner record.
RULE_MALFORMED = "MSC000"
#: Rule id for a runner bound to a subnet other than SN76.
RULE_WRONG_SUBNET = "MSC001"
#: Rule id for a sibling runner reusing a miner_slot name.
RULE_DUPLICATE_SLOT = "MSC002"
#: Rule id for a sibling runner crediting a different UID.
RULE_SPLIT_UID = "MSC003"

#: rule_id -> message template.
RULES: dict[str, str] = {
    RULE_MALFORMED: "Malformed runner record: {reason}.",
    RULE_WRONG_SUBNET: "Runner targets netuid {netuid}, expected SN{expected}.",
    RULE_DUPLICATE_SLOT: (
        "Miner {miner_id} slot {slot} is already bound by runner #{first}."
    ),
    RULE_SPLIT_UID: (
        "Miner {miner_id} credits UID {uid}, but runner #{first} credits UID {first_uid}."
    ),
}

_REQUIRED_TEXT_FIELDS: tuple[str, ...] = ("runner_id", "miner_id", "miner_slot")


@dataclass(frozen=True)
class SlotFinding:
    """A single problem detected in a runner slot binding.

    Attributes:
        rule_id: One of the keys in :data:`RULES`.
        index: Position of the offending record in the audited inventory.
        miner_id: The record's trimmed ``miner_id``, or ``None`` if unusable.
        message: Deterministic, human-readable description.
        related_index: For sibling conflicts, the index of the earlier runner
            the record conflicts with; ``None`` otherwise.
    """

    rule_id: str
    index: int
    miner_id: str | None
    message: str
    related_index: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a deterministic, JSON-serialisable mapping of the finding."""
        return {
            "rule_id": self.rule_id,
            "index": self.index,
            "miner_id": self.miner_id,
            "message": self.message,
            "related_index": self.related_index,
        }

    def to_json(self) -> str:
        """Return the finding as canonical JSON (sorted keys)."""
        return json.dumps(self.to_dict(), sort_keys=True)


@dataclass
class _MinerState:
    """First UID binding and claimed slots for one miner_id."""

    first_index: int
    uid: int
    slots: dict[str, int]


def _finding(
    rule_id: str,
    index: int,
    miner_id: str | None,
    *,
    related_index: int | None = None,
    **fmt: object,
) -> SlotFinding:
    return SlotFinding(
        rule_id=rule_id,
        index=index,
        miner_id=miner_id,
        message=RULES[rule_id].format(miner_id=miner_id, **fmt),
        related_index=related_index,
    )


def _text(record: Mapping[object, object], key: str) -> str | None:
    raw = record.get(key)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _audit_record(
    index: int,
    record: object,
    miners: dict[str, _MinerState],
) -> list[SlotFinding]:
    """Audit one runner record against its earlier siblings."""
    if not isinstance(record, Mapping):
        return [_finding(RULE_MALFORMED, index, None, reason="expected a mapping")]

    findings: list[SlotFinding] = []
    texts = {key: _text(record, key) for key in _REQUIRED_TEXT_FIELDS}
    miner_id = texts["miner_id"]
    for key, value in texts.items():
        if value is None:
            findings.append(
                _finding(RULE_MALFORMED, index, miner_id, reason=f"missing or blank {key}")
            )

    uid = record.get("uid")
    if not _non_negative_int(uid):
        findings.append(
            _finding(
                RULE_MALFORMED, index, miner_id, reason="uid must be a non-negative integer"
            )
        )

    netuid = record.get("netuid", SN76_NETUID)
    if not _non_negative_int(netuid):
        findings.append(
            _finding(
                RULE_MALFORMED,
                index,
                miner_id,
                reason="netuid must be a non-negative integer",
            )
        )
    elif netuid != SN76_NETUID:
        findings.append(
            _finding(
                RULE_WRONG_SUBNET, index, miner_id, netuid=netuid, expected=SN76_NETUID
            )
        )

    slot = texts["miner_slot"]
    if findings or miner_id is None or slot is None or not isinstance(uid, int):
        return findings

    slot_key = slot.casefold()

    state = miners.get(miner_id)
    if state is None:
        miners[miner_id] = _MinerState(first_index=index, uid=uid, slots={slot_key: index})
        return findings

    first_slot = state.slots.setdefault(slot_key, index)
    if first_slot != index:
        findings.append(
            _finding(
                RULE_DUPLICATE_SLOT,
                index,
                miner_id,
                related_index=first_slot,
                slot=slot,
                first=first_slot,
            )
        )
    if uid != state.uid:
        findings.append(
            _finding(
                RULE_SPLIT_UID,
                index,
                miner_id,
                related_index=state.first_index,
                uid=uid,
                first=state.first_index,
                first_uid=state.uid,
            )
        )
    return findings


def audit_miner_slot_conflicts(runners: Iterable[object] | None) -> list[SlotFinding]:
    """Audit sibling runner slot bindings and return deterministic findings.

    ``runners`` is an iterable of runner record mappings (``None`` is an empty
    inventory). Runners sharing a ``miner_id`` are siblings: each must use a
    unique ``miner_slot`` and all must credit the same SN76 ``uid``.

    Only well-formed SN76 records take part in sibling comparisons, so a
    malformed record never becomes the authoritative binding for its miner.
    Findings are sorted by ``(index, rule_id)``; the input is never mutated.

    Raises ``TypeError`` if ``runners`` is not an iterable of records (strings,
    bytes, mappings and other non-iterables are rejected).
    """
    if runners is None:
        return []
    if isinstance(runners, (str, bytes, bytearray, Mapping)) or not isinstance(
        runners, Iterable
    ):
        raise TypeError("runners must be an iterable of runner records")

    findings: list[SlotFinding] = []
    miners: dict[str, _MinerState] = {}
    for index, record in enumerate(runners):
        findings.extend(_audit_record(index, record, miners))

    findings.sort(key=lambda f: (f.index, f.rule_id))
    return findings
