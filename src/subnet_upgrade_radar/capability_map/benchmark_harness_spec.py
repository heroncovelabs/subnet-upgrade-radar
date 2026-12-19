"""Validation and canonical digests for public capability-map benchmark specs.

A benchmark spec is only publishable on the capability map when a third party
can re-run it and reach the same verdict. :class:`BenchmarkSpec` therefore
requires:

  - ``task_set_hash``: the pinned task set, as ``sha256:<64 hex digits>``
  - ``task_count`` and ``public_ratio``: the public share of tasks, strictly
    between 0 and 1 and splitting ``task_count`` into whole public and
    held-out subsets (so at least one task is always held out)
  - ``verification_command``: an argv list (not a shell string) free of shell
    metacharacters and floating ``latest`` references, so the run is
    reproducible
  - ``metric_fields``: at least the Cost per Accepted Outcome inputs listed
    in :data:`REQUIRED_METRIC_FIELDS`
  - ``disclosures``: non-blank text for every key in
    :data:`REQUIRED_DISCLOSURES`
  - ``submitter`` and ``grader``: distinct parties; self-graded submissions
    are rejected

Invalid specs raise ``ValueError``. :func:`canonical_spec_digest` hashes a
sorted, whitespace-free JSON rendering of the normalised spec, so equivalent
specs (e.g. ``"0.80"`` vs ``0.8``, reordered fields or disclosures) share a
digest.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from decimal import Decimal, InvalidOperation
from typing import Any

__all__ = [
    "REQUIRED_DISCLOSURES",
    "REQUIRED_METRIC_FIELDS",
    "BenchmarkSpec",
    "canonical_spec_digest",
    "validate_benchmark_spec",
]

REQUIRED_METRIC_FIELDS = (
    "compute_cost",
    "retry_cost",
    "verification_cost",
    "review_cost",
    "independently_accepted_outcomes",
)
REQUIRED_DISCLOSURES = (
    "compute_provider",
    "conflicts_of_interest",
    "data_sources",
    "model_provenance",
)
SELF_GRADER_ALIASES = frozenset({"self", "submitter"})

_TASK_SET_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_SHELL_METACHARACTERS = frozenset("|&;<>$`\\\n*?")
_FLOATING_REFERENCE = re.compile(r"[:@]latest\b", re.IGNORECASE)


def _text(value: Any, name: str) -> str:
    """Return ``value`` stripped if it is a non-blank string, else raise ``ValueError``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _task_set_hash(value: Any) -> str:
    digest = _text(value, "task_set_hash").lower()
    if not _TASK_SET_HASH.fullmatch(digest):
        raise ValueError("task_set_hash must be pinned as 'sha256:<64 hex digits>'")
    return digest


def _task_count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError("task_count must be an integer >= 2")
    return value


def _public_ratio(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"public_ratio must be a number, got {type(value).__name__}")
    try:
        ratio = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except InvalidOperation:
        raise ValueError("public_ratio is not a valid number") from None
    if not ratio.is_finite() or not 0 < ratio < 1:
        raise ValueError("public_ratio must be strictly between 0 and 1")
    return ratio


def _verification_command(value: Any) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, (list, tuple)) or not value:
        raise ValueError("verification_command must be a non-empty argv list, not a shell string")
    argv = tuple(_text(arg, "verification_command argument") for arg in value)
    for arg in argv:
        if any(char in _SHELL_METACHARACTERS for char in arg):
            raise ValueError(f"verification_command argument {arg!r} contains shell metacharacters")
        if _FLOATING_REFERENCE.search(arg):
            raise ValueError(f"verification_command argument {arg!r} uses a floating 'latest' reference")
    return argv


def _metric_fields(value: Any) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, (list, tuple, set, frozenset)):
        raise ValueError("metric_fields must be a collection of field names")
    names = {_text(name, "metric_fields entry") for name in value}
    missing = [name for name in REQUIRED_METRIC_FIELDS if name not in names]
    if missing:
        raise ValueError(f"metric_fields missing Cost per Accepted Outcome fields: {', '.join(missing)}")
    return tuple(sorted(names))


def _disclosures(value: Any) -> tuple[tuple[str, str], ...]:
    if isinstance(value, Mapping):
        pairs = list(value.items())
    elif isinstance(value, tuple) and all(isinstance(pair, tuple) and len(pair) == 2 for pair in value):
        pairs = list(value)
    else:
        raise ValueError("disclosures must be a mapping or tuple of (name, text) pairs")
    entries: dict[str, str] = {}
    for key, text in pairs:
        name = _text(key, "disclosure name")
        if name in entries:
            raise ValueError(f"duplicate disclosure: {name}")
        entries[name] = _text(text, f"disclosure {name}")
    missing = [name for name in REQUIRED_DISCLOSURES if name not in entries]
    if missing:
        raise ValueError(f"disclosures missing required entries: {', '.join(missing)}")
    return tuple(sorted(entries.items()))


@dataclass(frozen=True)
class BenchmarkSpec:
    """A validated, normalised benchmark specification.

    ``metric_fields`` is stored sorted and de-duplicated and ``disclosures``
    as sorted ``(name, text)`` pairs, so equal specs compare equal.
    """

    name: str
    version: str
    task_set_hash: str
    task_count: int
    public_ratio: Decimal
    verification_command: tuple[str, ...]
    metric_fields: tuple[str, ...]
    disclosures: tuple[tuple[str, str], ...]
    submitter: str
    grader: str

    def __post_init__(self) -> None:
        normalised = {
            "name": _text(self.name, "name"),
            "version": _text(self.version, "version"),
            "task_set_hash": _task_set_hash(self.task_set_hash),
            "task_count": _task_count(self.task_count),
            "public_ratio": _public_ratio(self.public_ratio),
            "verification_command": _verification_command(self.verification_command),
            "metric_fields": _metric_fields(self.metric_fields),
            "disclosures": _disclosures(self.disclosures),
            "submitter": _text(self.submitter, "submitter"),
            "grader": _text(self.grader, "grader"),
        }
        for name, value in normalised.items():
            object.__setattr__(self, name, value)

        public = self.task_count * self.public_ratio
        if public != public.to_integral_value():
            raise ValueError("public_ratio must split task_count into whole public and held-out tasks")

        grader = self.grader.casefold()
        if grader in SELF_GRADER_ALIASES or grader == self.submitter.casefold():
            raise ValueError("self-graded submissions are not accepted; grader must be independent")

    @property
    def public_task_count(self) -> int:
        return int(self.task_count * self.public_ratio)

    @property
    def heldout_task_count(self) -> int:
        return self.task_count - self.public_task_count

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable rendering with the ratio as a plain decimal string."""
        return {
            "name": self.name,
            "version": self.version,
            "task_set_hash": self.task_set_hash,
            "task_count": self.task_count,
            "public_ratio": format(self.public_ratio.normalize(), "f"),
            "verification_command": list(self.verification_command),
            "metric_fields": list(self.metric_fields),
            "disclosures": dict(self.disclosures),
            "submitter": self.submitter,
            "grader": self.grader,
        }


_FIELD_NAMES = frozenset(field.name for field in fields(BenchmarkSpec))


def validate_benchmark_spec(spec: BenchmarkSpec | Mapping[str, Any]) -> BenchmarkSpec:
    """Return ``spec`` as a validated :class:`BenchmarkSpec` or raise ``ValueError``.

    Mappings must contain exactly the :class:`BenchmarkSpec` fields; unknown
    keys are rejected rather than silently dropped.
    """
    if isinstance(spec, BenchmarkSpec):
        return spec
    if not isinstance(spec, Mapping):
        raise ValueError(f"spec must be a BenchmarkSpec or mapping, got {type(spec).__name__}")
    missing = sorted(_FIELD_NAMES - spec.keys())
    if missing:
        raise ValueError(f"spec missing fields: {', '.join(missing)}")
    unknown = sorted(str(key) for key in spec.keys() - _FIELD_NAMES)
    if unknown:
        raise ValueError(f"spec has unknown fields: {', '.join(unknown)}")
    return BenchmarkSpec(**spec)


def canonical_spec_digest(spec: BenchmarkSpec | Mapping[str, Any]) -> str:
    """Return ``sha256:<hex>`` of the canonical JSON form of a validated spec."""
    payload = json.dumps(
        validate_benchmark_spec(spec).to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
