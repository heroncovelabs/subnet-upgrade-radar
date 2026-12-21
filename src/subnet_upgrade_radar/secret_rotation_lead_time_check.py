"""Operator credential and token expiry lead-time checker (stdlib only).

Given the expiry time of every operator-held credential or token, grade how
much lead time remains before rotation is due and flag every credential that is
inside its renewal window, so an operator can rotate it ahead of expiry.

The module is deterministic and uses only the standard library: no wall clock,
no randomness, no I/O. Callers pass the reference moment explicitly (``now``),
so results are reproducible and testable.

A credential's *renewal window* is the lead time before expiry during which it
should be rotated. The window may be given globally (per kind or for every
kind) or per credential; the per-credential value wins. Each credential lands
in one of four statuses:

* ``expired`` -- the expiry moment is at or before ``now``.
* ``renewal_due`` -- the credential is inside its renewal window and its
  remaining time is below ``lead * due_soon_fraction`` (the urgent slice).
* ``renewal_window`` -- the credential is inside its renewal window but not in
  the urgent slice.
* ``ok`` -- the credential is outside its renewal window.

Outputs identify credentials by ``name``, ``kind`` and derived durations only.
Secret material (values, token strings) is never echoed and full expiry
timestamps are not stored on the result objects. This report is Graded output
suitable for a public repo run summary as well as a private repo rotation
note: it flags credentials entering renewal windows without printing secret
material.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Iterable, Mapping

__all__ = [
    "CredentialKind",
    "CredentialRecord",
    "RotationSummary",
    "SecretRotationStatus",
    "STATUS_EXPIRED",
    "STATUS_OK",
    "STATUS_RENEWAL_DUE",
    "STATUS_RENEWAL_WINDOW",
    "STATUSES",
    "SUMMARY_STATUSES",
    "MAX_LEAD_SECONDS",
    "MAX_HISTORY",
    "check_secret_rotation_lead_time",
    "check_secret_rotation_lead_time_many",
    "summarize_rotation_statuses",
]

STATUS_EXPIRED = "expired"
STATUS_RENEWAL_DUE = "renewal_due"
STATUS_RENEWAL_WINDOW = "renewal_window"
STATUS_OK = "ok"
STATUSES: tuple[str, ...] = (
    STATUS_EXPIRED,
    STATUS_RENEWAL_DUE,
    STATUS_RENEWAL_WINDOW,
    STATUS_OK,
)
SUMMARY_STATUSES: tuple[str, ...] = (STATUS_EXPIRED, STATUS_RENEWAL_DUE, STATUS_RENEWAL_WINDOW)

MAX_LEAD_SECONDS = 10 * 365 * 24 * 60 * 60
"""Largest accepted length for a lead time, in seconds (ten years)."""

MAX_HISTORY = 8
"""Maximum number of history entries produced for one credential."""

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_STATUS_RANK = {
    STATUS_EXPIRED: 0,
    STATUS_RENEWAL_DUE: 1,
    STATUS_RENEWAL_WINDOW: 2,
    STATUS_OK: 3,
}

_MILLISECOND_MAGNITUDE = 100_000_000_000  # 1e11
_MICROSECOND_MAGNITUDE = 100_000_000_000_000  # 1e14


class CredentialKind(StrEnum):
    """Canonical credential families understood by the checker.

    Inputs may use any case, hyphens or spaces and common aliases, for example
    ``"API-KEY"``, ``"access token"`` or ``"signing-key"``; every spelling
    normalises to one canonical value.
    """

    API_TOKEN = "api_token"
    CREDENTIAL = "credential"

    @classmethod
    def from_value(cls, value: Any) -> CredentialKind:
        """Return the canonical kind for ``value`` or raise ``ValueError``.

        Lists the valid spellings in the error message but never echoes the
        offending value.
        """
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(
                "kind must be a string naming a credential kind, "
                f"got {type(value).__name__}"
            )
        kind = _KIND_ALIASES.get(_normalize_kind(value))
        if kind is None:
            raise ValueError(
                "kind is not a recognised credential kind; expected one of "
                f"{', '.join(sorted(_KIND_ALIASES))}"
            )
        return kind


def _normalize_kind(value: str) -> str:
    return " ".join(value.strip().lower().replace("-", " ").replace("_", " ").split())


_KIND_ALIASES: dict[str, CredentialKind] = {}
for _alias in (
    "api_token", "token", "access_token", "bearer_token", "bearer", "pat",
    "personal_access_token", "oauth_token", "refresh_token", "api_key",
    "api_key_secret", "service_token", "auth_token", "session_token",
):
    _KIND_ALIASES[_normalize_kind(_alias)] = CredentialKind.API_TOKEN
for _alias in (
    "credential", "secret", "password", "passwd", "passphrase", "private_key",
    "signing_key", "client_secret", "hmac_key", "encryption_key", "ssh_key",
    "service_account", "certificate", "database_credential",
):
    _KIND_ALIASES[_normalize_kind(_alias)] = CredentialKind.CREDENTIAL
del _alias

_DEFAULT_LEAD_SECONDS: dict[CredentialKind, int] = {
    CredentialKind.CREDENTIAL: 14 * 24 * 60 * 60,
    CredentialKind.API_TOKEN: 7 * 24 * 60 * 60,
}


@dataclass(frozen=True)
class CredentialRecord:
    """One operator-held credential or token and when it expires.

    Attributes:
        name: Human-readable identifier, e.g. ``"public-repo-ci-token"``.
            Must be a non-empty single-line string; never a secret value.
        kind: Credential family (see :class:`CredentialKind`). Accepts any
            spelling or alias that :meth:`CredentialKind.from_value` accepts.
        expires_at: Expiry moment as an aware or naive :class:`~datetime.datetime`
            (naive values are treated as UTC), an ISO 8601 string (a trailing
            ``Z`` is accepted; offsets are converted to UTC), or a numeric
            epoch. Epoch magnitudes of 1e14 or more are read as microseconds,
            1e11 or more as milliseconds, anything else as seconds; ``bool``
            values and non-finite floats are rejected.
        renewal_lead_seconds: Optional per-credential renewal window in seconds
            (an ``int`` in ``0..MAX_LEAD_SECONDS``). ``None`` uses the
            default lead time.
        last_rotated_at: Optional moment the credential was last rotated, same
            accepted formats as ``expires_at``. Must not be after ``expires_at``.
        notes: Optional free-text context (single line, at most 200 characters).
            The checker never emits notes; they are kept for callers that
            serialize the record themselves.

    Raises:
        ValueError: If any field is malformed.
    """

    name: str
    kind: CredentialKind
    expires_at: datetime
    renewal_lead_seconds: int | None = None
    last_rotated_at: datetime | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _require_name(self.name))
        object.__setattr__(self, "kind", CredentialKind.from_value(self.kind))
        expires_at = _parse_timestamp(self.expires_at, "expires_at")
        object.__setattr__(self, "expires_at", expires_at)
        object.__setattr__(
            self,
            "renewal_lead_seconds",
            _optional_lead(self.renewal_lead_seconds, "renewal_lead_seconds"),
        )
        if self.last_rotated_at is not None:
            rotated_at = _parse_timestamp(self.last_rotated_at, "last_rotated_at")
            if rotated_at > expires_at:
                raise ValueError(
                    "last_rotated_at must not be after expires_at "
                    f"({_format_utc(rotated_at)} > {_format_utc(expires_at)})"
                )
            object.__setattr__(self, "last_rotated_at", rotated_at)
        if self.notes is not None:
            object.__setattr__(self, "notes", _require_notes(self.notes))


@dataclass(frozen=True)
class SecretRotationStatus:
    """Lead-time verdict for one credential.

    The result carries derived durations and labels only; the expiry timestamp
    and any secret material are never included.

    Attributes:
        name: Credential name copied from the record.
        kind: Canonical credential kind.
        status: One of ``STATUSES``.
        expired: True when the credential has expired at the reference moment.
        in_renewal_window: True when the credential is expiring and its
            remaining time is at or below its renewal window.
        seconds_remaining: Whole seconds until expiry (0 once expired).
        expires_in: Human-readable remaining time, e.g. ``"3d 4h"``;
            ``"expired"`` once expired.
        renewal_lead_seconds: Renewal window actually applied, in seconds.
        history_entries: Number of rotation-log entries the recommendation asks
            the operator to keep, one per whole day of the rotation span
            (at least 1, at most :data:`MAX_HISTORY`; ``0`` when the last
            rotation time is unknown).
        last_rotated_at: UTC timestamp (``YYYY-MM-DDTHH:MM:SSZ``) of the last
            rotation, or ``None`` when it was not supplied.
        recommendation: Deterministic one-line operator guidance.
        severity: Numeric urgency rank, ``0`` (expired) through ``3`` (ok).
    """

    name: str
    kind: CredentialKind
    status: str
    expired: bool
    in_renewal_window: bool
    seconds_remaining: int
    expires_in: str
    renewal_lead_seconds: int
    history_entries: int
    last_rotated_at: str | None
    recommendation: str
    severity: int

    @property
    def requires_action(self) -> bool:
        """True when the credential is expired or inside its renewal window."""
        return self.status in SUMMARY_STATUSES

    def to_dict(self) -> dict[str, Any]:
        """Return the status as a plain JSON-compatible dict."""
        return {
            "name": self.name,
            "kind": str(self.kind),
            "status": self.status,
            "expired": self.expired,
            "in_renewal_window": self.in_renewal_window,
            "seconds_remaining": self.seconds_remaining,
            "expires_in": self.expires_in,
            "renewal_lead_seconds": self.renewal_lead_seconds,
            "history_entries": self.history_entries,
            "last_rotated_at": self.last_rotated_at,
            "recommendation": self.recommendation,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class RotationSummary:
    """Aggregate view of many :class:`SecretRotationStatus` results.

    ``status_counts`` always holds every status in ``STATUSES`` order, so
    summaries for different fleets compare and serialize identically.

    Attributes:
        total: Number of credentials checked.
        status_counts: Count per status, in ``STATUSES`` order.
        action_required: Names of expired and in-window credentials, sorted by
            status urgency (expired, due, window) and then by name.
        due_soon: Names of ``renewal_due`` credentials, in name order.
    """

    total: int
    status_counts: Mapping[str, int]
    action_required: tuple[str, ...]
    due_soon: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the summary as a plain JSON-compatible dict."""
        return {
            "total": self.total,
            "status_counts": dict(self.status_counts),
            "action_required": list(self.action_required),
            "due_soon": list(self.due_soon),
        }


def _require_name(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"name must be a non-empty string, got {type(value).__name__}")
    name = value.strip()
    if not name:
        raise ValueError("name must be a non-empty string")
    if "\n" in name or "\r" in name:
        raise ValueError("name must be a single line")
    if len(name) > 128:
        raise ValueError("name must be at most 128 characters")
    return name


def _require_notes(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"notes must be a string, got {type(value).__name__}")
    if "\n" in value or "\r" in value:
        raise ValueError("notes must be a single line")
    if len(value) > 200:
        raise ValueError("notes must be at most 200 characters")
    return value


def _parse_timestamp(value: Any, context: str) -> datetime:
    """Return ``value`` as an aware UTC datetime, or raise ``ValueError``.

    Error messages name ``context`` and never echo the offending value.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{context} must be a non-empty ISO 8601 timestamp")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError(f"{context} is not a valid ISO 8601 timestamp") from None
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{context} must be an ISO 8601 string, datetime or epoch number, "
            f"got {type(value).__name__}"
        )
    else:
        parsed = _from_epoch(value, context)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _from_epoch(value: int | float, context: str) -> datetime:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{context} epoch must be finite")
    magnitude = abs(value)
    if magnitude >= _MICROSECOND_MAGNITUDE:
        seconds = value / 1_000_000
    elif magnitude >= _MILLISECOND_MAGNITUDE:
        seconds = value / 1_000
    else:
        seconds = value
    try:
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        raise ValueError(f"{context} epoch is out of range") from None


def _format_utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime(_TIMESTAMP_FORMAT)


def _require_lead(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer number of seconds")
    if not 0 <= value <= MAX_LEAD_SECONDS:
        raise ValueError(f"{context} must be in [0, {MAX_LEAD_SECONDS}]")
    return value


def _optional_lead(value: Any, context: str) -> int | None:
    if value is None:
        return None
    return _require_lead(value, context)


def _format_duration(seconds: int) -> str:
    """Render whole seconds as a compact duration, e.g. ``"3d 4h"`` or ``"45m"``."""
    seconds = max(0, int(seconds))
    days, remainder = divmod(seconds, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, secs = divmod(remainder, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs:
        parts.append(f"{secs}s")
    return " ".join(parts) if parts else "0s"


def _history_entries(record: CredentialRecord) -> int:
    """How many rotation entries the recommendation asks to keep for ``record``.

    Derived from the credential's rotation span (``expires_at -
    last_rotated_at``) in whole days: a shorter-lived credential needs fewer
    audited entries. The count is at least 1 whenever the last rotation time
    is known and is capped at :data:`MAX_HISTORY`; it is 0 when the rotation
    time is unknown.
    """
    if record.last_rotated_at is None:
        return 0
    span_days = (record.expires_at - record.last_rotated_at) // timedelta(days=1)
    return max(1, min(MAX_HISTORY, span_days))


def _history_suffix(entries: int) -> str:
    """A trailing clause telling the operator how much rotation history to keep."""
    if entries <= 0:
        return " (rotation time unknown; record it once rotated)"
    noun = "entry" if entries == 1 else "entries"
    return f" (keep the last {entries} rotation {noun} in your rotation log)"


def _recommendation(
    status: str,
    seconds_remaining: int,
    lead: int,
    entries: int,
) -> str:
    """Build the deterministic one-line guidance sentence for one status."""
    suffix = _history_suffix(entries)
    if status == STATUS_EXPIRED:
        return "expired; rotate now" + suffix
    if status == STATUS_RENEWAL_DUE:
        return (
            f"inside renewal window ({_format_duration(lead)}); "
            f"rotate within {_format_duration(seconds_remaining)}{suffix}"
        )
    if status == STATUS_RENEWAL_WINDOW:
        return (
            f"inside renewal window ({_format_duration(lead)}); "
            f"{_format_duration(seconds_remaining)} left{suffix}"
        )
    return (
        f"outside renewal window; next rotation due in "
        f"{_format_duration(seconds_remaining - lead)}{suffix}"
    )


def _resolve_lead(record: CredentialRecord, default_lead: int) -> int:
    if record.renewal_lead_seconds is not None:
        return record.renewal_lead_seconds
    return default_lead


def _evaluate(
    record: CredentialRecord,
    now_utc: datetime,
    default_leads: Mapping[CredentialKind, int],
    due_soon_fraction: float,
) -> SecretRotationStatus:
    lead = _resolve_lead(record, default_leads[record.kind])
    raw_remaining = record.expires_at - now_utc
    if raw_remaining <= timedelta(0):
        expired = True
        seconds_remaining = 0
        status = STATUS_EXPIRED
        expires_in = "expired"
    else:
        expired = False
        seconds_remaining = int(raw_remaining.total_seconds())
        expires_in = _format_duration(seconds_remaining)
        if seconds_remaining <= lead:
            # The urgent slice is the final ``due_soon_fraction`` share of the
            # window: remaining time strictly below ``lead * due_soon_fraction``.
            # A fraction of 1.0 leaves no urgent slice, so every in-window
            # credential grades ``renewal_window``.
            urgent = (
                due_soon_fraction < 1.0
                and seconds_remaining < int(lead * due_soon_fraction)
            )
            status = STATUS_RENEWAL_DUE if urgent else STATUS_RENEWAL_WINDOW
        else:
            status = STATUS_OK
    history = _history_entries(record)
    return SecretRotationStatus(
        name=record.name,
        kind=record.kind,
        status=status,
        expired=expired,
        in_renewal_window=(not expired and seconds_remaining <= lead),
        seconds_remaining=seconds_remaining,
        expires_in=expires_in,
        renewal_lead_seconds=lead,
        history_entries=history,
        last_rotated_at=(
            None if record.last_rotated_at is None else _format_utc(record.last_rotated_at)
        ),
        recommendation=_recommendation(status, seconds_remaining, lead, history),
        severity=_STATUS_RANK[status],
    )


def _sort_key(item: SecretRotationStatus) -> tuple[int, int, str]:
    return (item.severity, item.seconds_remaining, item.name)


def _validate_due_soon_fraction(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("due_soon_fraction must be a number in (0, 1]")
    fraction = float(value)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("due_soon_fraction must be in (0, 1]")
    return fraction


def _resolve_default_leads(default_lead: Any) -> dict[CredentialKind, int]:
    """Expand a lead-time override into one lead per kind.

    ``default_lead`` is ``None`` (built-in leads), a single number of seconds
    applied to every kind, or a mapping from kind to number of seconds. A
    mapping changes only the kinds it names. Keys that normalise to the same
    kind (for example ``"token"`` and ``"api_token"``) are rejected.
    """
    if default_lead is None:
        return dict(_DEFAULT_LEAD_SECONDS)
    if isinstance(default_lead, Mapping):
        overrides: dict[CredentialKind, int] = {}
        for key, value in default_lead.items():
            kind = CredentialKind.from_value(key)
            if kind in overrides:
                raise ValueError(f"default_renewal_lead repeats kind {kind.value}")
            overrides[kind] = _require_lead(value, f"default_renewal_lead[{kind.value}]")
        leads = dict(_DEFAULT_LEAD_SECONDS)
        leads.update(overrides)
        return leads
    global_lead = _require_lead(default_lead, "default_renewal_lead")
    return {kind: global_lead for kind in CredentialKind}


def _coerce_record(value: Any) -> CredentialRecord:
    if isinstance(value, CredentialRecord):
        return value
    if isinstance(value, Mapping):
        allowed = {"name", "kind", "expires_at", "renewal_lead_seconds", "last_rotated_at", "notes"}
        unknown = sorted(str(key) for key in value if key not in allowed)
        if unknown:
            raise ValueError(f"credential mapping has unexpected keys: {', '.join(unknown)}")
        missing = [key for key in ("name", "kind", "expires_at") if key not in value]
        if missing:
            raise ValueError(f"credential mapping is missing keys: {', '.join(missing)}")
        return CredentialRecord(
            name=value["name"],
            kind=value["kind"],
            expires_at=value["expires_at"],
            renewal_lead_seconds=value["renewal_lead_seconds"] if "renewal_lead_seconds" in value else None,
            last_rotated_at=value["last_rotated_at"] if "last_rotated_at" in value else None,
            notes=value["notes"] if "notes" in value else None,
        )
    raise ValueError(
        f"credential must be a CredentialRecord or mapping, got {type(value).__name__}"
    )


def check_secret_rotation_lead_time(
    credentials: Iterable[CredentialRecord],
    *,
    now: datetime | str | int | float,
    due_soon_fraction: float = 0.5,
) -> list[SecretRotationStatus]:
    """Check every credential's remaining lead time against its renewal window.

    The output is sorted deterministically: expired credentials first, then
    due-soon renewals, then in-window renewals, then healthy ones; within a
    status, by ``seconds_remaining`` ascending and then by ``name``.

    ``due_soon_fraction`` splits an active renewal window into its final
    urgent share: a credential whose remaining time is below
    ``lead * due_soon_fraction`` is graded ``renewal_due``, while one at or
    above that boundary is graded ``renewal_window``. A fraction of ``1.0``
    leaves no urgent share, so every in-window credential is
    ``renewal_window``.

    Args:
        credentials: Iterable of :class:`CredentialRecord` instances or
            mappings with the same keys.
        now: Reference moment (see :class:`CredentialRecord` for accepted
            formats). Naive values are treated as UTC.
        due_soon_fraction: Number in ``(0, 1]``, default ``0.5``.

    Returns:
        A list of :class:`SecretRotationStatus`, one per credential.

    Raises:
        ValueError: If ``now`` is malformed, ``due_soon_fraction`` is out of
            range, ``credentials`` is not an iterable or contains a malformed
            item, or two credentials share a name.
    """
    now_utc = _parse_timestamp(now, "now")
    fraction = _validate_due_soon_fraction(due_soon_fraction)
    return _check_all(credentials, now_utc, _resolve_default_leads(_DEFAULT_LEAD_SECONDS), fraction)


def check_secret_rotation_lead_time_many(
    credentials: Iterable[CredentialRecord],
    *,
    now: datetime | str | int | float,
    default_renewal_lead: Mapping[CredentialKind, int] | int | None = None,
    due_soon_fraction: float = 0.5,
) -> list[SecretRotationStatus]:
    """Like :func:`check_secret_rotation_lead_time`, with configurable defaults.

    ``default_renewal_lead`` is either a single lead time in seconds applied to
    every kind, or a mapping from kind to lead time in seconds. ``None`` (the
    default) keeps the built-in leads: 14 days for ``credential`` and 7 days
    for ``api_token``; a mapping changes only the kinds it names. A
    credential's own ``renewal_lead_seconds`` always wins over these defaults.
    """
    now_utc = _parse_timestamp(now, "now")
    fraction = _validate_due_soon_fraction(due_soon_fraction)
    default_leads = _resolve_default_leads(default_renewal_lead)
    return _check_all(credentials, now_utc, default_leads, fraction)


def _check_all(
    credentials: Iterable[CredentialRecord],
    now_utc: datetime,
    default_leads: Mapping[CredentialKind, int],
    due_soon_fraction: float,
) -> list[SecretRotationStatus]:
    """Validate, evaluate and sort every credential; shared by both checkers."""
    if credentials is None or isinstance(credentials, (str, bytes, Mapping)):
        raise ValueError("credentials must be an iterable of CredentialRecord or mappings")
    try:
        iterator = iter(credentials)
    except TypeError:
        raise ValueError("credentials must be an iterable of CredentialRecord or mappings") from None
    results: list[SecretRotationStatus] = []
    seen_names: set[str] = set()
    for index, item in enumerate(iterator):
        try:
            record = _coerce_record(item)
        except ValueError as error:
            raise ValueError(f"credential #{index}: {error}") from None
        if record.name in seen_names:
            raise ValueError(f"duplicate credential name: {record.name}")
        seen_names.add(record.name)
        results.append(_evaluate(record, now_utc, default_leads, due_soon_fraction))
    results.sort(key=_sort_key)
    return results


def summarize_rotation_statuses(
    statuses: Iterable[SecretRotationStatus],
) -> RotationSummary:
    """Aggregate statuses into counts and deterministic action lists.

    ``action_required`` lists every ``expired`` and ``renewal_window`` /
    ``renewal_due`` credential, ordered by urgency (expired, due, window) and
    then by name. ``due_soon`` lists the ``renewal_due`` names in name order.

    Raises:
        ValueError: If an item is not a :class:`SecretRotationStatus` or names
            a status outside ``STATUSES``.
    """
    if statuses is None or isinstance(statuses, (str, bytes, Mapping)):
        raise ValueError("statuses must be an iterable of SecretRotationStatus")
    counts: dict[str, int] = {status: 0 for status in STATUSES}
    action: list[tuple[int, str]] = []
    due: list[str] = []
    try:
        iterator = iter(statuses)
    except TypeError:
        raise ValueError("statuses must be an iterable of SecretRotationStatus") from None
    for index, status in enumerate(iterator):
        if not isinstance(status, SecretRotationStatus):
            raise ValueError(
                f"status #{index} must be a SecretRotationStatus, got {type(status).__name__}"
            )
        if status.status not in counts:
            raise ValueError(
                f"status #{index} status must be one of {', '.join(STATUSES)}"
            )
        counts[status.status] += 1
        if status.status == STATUS_EXPIRED:
            action.append((0, status.name))
        elif status.status == STATUS_RENEWAL_DUE:
            action.append((1, status.name))
            due.append(status.name)
        elif status.status == STATUS_RENEWAL_WINDOW:
            action.append((2, status.name))
    action.sort()
    due.sort()
    return RotationSummary(
        total=sum(counts.values()),
        status_counts=counts,
        action_required=tuple(name for _, name in action),
        due_soon=tuple(due),
    )
