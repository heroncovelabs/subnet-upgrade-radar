"""Parse an enclave ``frames.jsonl`` log into its boot lifecycle (pure stdlib).

Each non-blank line is one JSON object whose frame name is read from ``type``
(or ``event`` when ``type`` is absent)::

    {"type": "booted"}
    {"type": "ready"}
    {"type": "queue_received"}
    {"type": "offer_ready"}

A boot attempt must pass through those four transitions in that order. A
``startup_refused`` (or ``startup_refusal``, ``refused``, ``refusal``) frame seen
before ``offer_ready`` is a startup refusal: the attempt is terminal and can no
longer advance. A ``booted`` frame seen after an attempt has already booted or
been refused starts a new attempt. Other frame names are counted and ignored.

Problems are reported as anomalies instead of raising, so a truncated or noisy
log still yields a result. Reports never echo raw lines or payload values; a
refusal ``reason`` is kept only when it is a short code such as
``attestation_failed``.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable

LIFECYCLE = ("booted", "ready", "queue_received", "offer_ready")
REFUSAL_FRAMES = frozenset({"startup_refused", "startup_refusal", "refused", "refusal"})

_REASON_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


@dataclass(frozen=True)
class Transition:
    """An accepted lifecycle transition and the 1-based line it came from."""

    state: str
    line: int


@dataclass(frozen=True)
class StartupRefusal:
    """A refusal before ``offer_ready``.

    ``after_state`` is the last accepted state (``None`` if nothing had booted).
    """

    line: int
    after_state: str | None
    reason: str | None


@dataclass(frozen=True)
class Anomaly:
    """A problem found in the log.

    ``kind`` is one of ``malformed_line``, ``missing_type``,
    ``duplicate_transition``, ``out_of_order``, ``transition_after_refusal`` or
    ``refusal_after_offer_ready``. ``frame`` is the known frame name involved,
    or ``None`` when the line could not be read.
    """

    line: int
    kind: str
    frame: str | None = None


@dataclass(frozen=True)
class BootAttempt:
    """One pass through the boot lifecycle."""

    transitions: tuple[Transition, ...] = ()
    refusals: tuple[StartupRefusal, ...] = ()

    @property
    def state(self) -> str | None:
        """Last accepted lifecycle state, or ``None``."""
        return self.transitions[-1].state if self.transitions else None

    @property
    def status(self) -> str:
        """``refused``, ``offer_ready`` or ``incomplete``."""
        if self.refusals:
            return "refused"
        return "offer_ready" if self.state == LIFECYCLE[-1] else "incomplete"

    @property
    def missing_states(self) -> tuple[str, ...]:
        """Lifecycle states this attempt never reached, in order."""
        return LIFECYCLE[len(self.transitions):]


@dataclass(frozen=True)
class BootReport:
    """Everything learned from one frames log."""

    attempts: tuple[BootAttempt, ...]
    anomalies: tuple[Anomaly, ...]
    ignored_frames: int

    @property
    def status(self) -> str:
        """Status of the latest attempt, or ``no_boot`` when there is none."""
        return self.attempts[-1].status if self.attempts else "no_boot"

    @property
    def refusals(self) -> tuple[StartupRefusal, ...]:
        """Startup refusals across all attempts, including superseded ones."""
        return tuple(r for attempt in self.attempts for r in attempt.refusals)

    @property
    def startup_refused(self) -> bool:
        """``True`` when any attempt was refused, even if a later one recovered."""
        return bool(self.refusals)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view of the report."""
        return {
            "status": self.status,
            "startup_refused": self.startup_refused,
            "ignored_frames": self.ignored_frames,
            "attempts": [
                {
                    "status": a.status,
                    "state": a.state,
                    "missing_states": list(a.missing_states),
                    "transitions": [{"state": t.state, "line": t.line} for t in a.transitions],
                    "refusals": [
                        {"line": r.line, "after_state": r.after_state, "reason": r.reason}
                        for r in a.refusals
                    ],
                }
                for a in self.attempts
            ],
            "anomalies": [
                {"line": a.line, "kind": a.kind, "frame": a.frame} for a in self.anomalies
            ],
        }


def _decode_frame(line: str | bytes) -> dict | None:
    """Return the JSON object on ``line``, or ``None`` if it does not hold one."""
    try:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        frame = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return frame if isinstance(frame, dict) else None


def _reason_code(value: Any) -> str | None:
    if isinstance(value, str) and _REASON_CODE.fullmatch(value):
        return value
    return None


def parse_frames(source: str | bytes | Iterable[str | bytes]) -> BootReport:
    """Parse frames from JSONL text, or from an iterable of individual lines."""
    if isinstance(source, str):
        source = source.removeprefix("\ufeff").split("\n")
    elif isinstance(source, bytes):
        source = source.removeprefix(b"\xef\xbb\xbf").split(b"\n")

    attempts: list[tuple[list[Transition], list[StartupRefusal]]] = []
    anomalies: list[Anomaly] = []
    ignored = 0

    for number, line in enumerate(source, start=1):
        if not line.strip():
            continue
        frame = _decode_frame(line)
        if frame is None:
            anomalies.append(Anomaly(number, "malformed_line"))
            continue
        name = frame["type"] if "type" in frame else frame.get("event")
        if not isinstance(name, str) or not name:
            anomalies.append(Anomaly(number, "missing_type"))
            continue
        if name not in LIFECYCLE and name not in REFUSAL_FRAMES:
            ignored += 1
            continue

        if not attempts or (name == LIFECYCLE[0] and any(attempts[-1])):
            attempts.append(([], []))
        transitions, refusals = attempts[-1]

        if name in REFUSAL_FRAMES:
            if len(transitions) == len(LIFECYCLE):
                anomalies.append(Anomaly(number, "refusal_after_offer_ready", name))
            else:
                after = transitions[-1].state if transitions else None
                refusals.append(StartupRefusal(number, after, _reason_code(frame.get("reason"))))
            continue

        position = LIFECYCLE.index(name)
        if refusals:
            anomalies.append(Anomaly(number, "transition_after_refusal", name))
        elif position == len(transitions):
            transitions.append(Transition(name, number))
        elif position < len(transitions):
            anomalies.append(Anomaly(number, "duplicate_transition", name))
        else:
            anomalies.append(Anomaly(number, "out_of_order", name))

    return BootReport(
        attempts=tuple(BootAttempt(tuple(t), tuple(r)) for t, r in attempts),
        anomalies=tuple(anomalies),
        ignored_frames=ignored,
    )


def parse_frames_file(path: str | os.PathLike[str]) -> BootReport:
    """Parse a ``frames.jsonl`` file; undecodable lines become ``malformed_line``.

    Raises ``OSError`` when the file cannot be read.
    """
    with open(path, "rb") as handle:
        return parse_frames(handle.read())
