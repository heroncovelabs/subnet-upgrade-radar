"""Scrub secrets from support bundles before they leave an operator's machine.

``redact_support_payload`` accepts free text or a JSON-like object (mappings,
lists, tuples, strings, bytes and scalars) and returns a redacted copy together
with a :class:`RedactionReport` holding exact per-category redaction counts.

Detection is purely local (stdlib ``re`` and ``hashlib``); nothing touches the
network. Rules run in a fixed precedence order and each secret span is counted
once, by the first rule that claims it:

1. ``env_secret``   -- ``NAME=value`` assignments (and mapping entries) whose
   name looks secret, e.g. ``API_KEY``, ``DB_PASSWORD``, ``WALLET_MNEMONIC``.
2. ``api_token``    -- ``Bearer <token>`` headers and ``sk-``, ``ghp_``,
   ``ormr_`` and ``ormas_`` prefixed tokens.
3. ``private_key``  -- 32- or 64-byte hex strings, with or without ``0x``.
4. ``mnemonic``     -- runs of exactly 12 or 24 lowercase words of 3-8 letters
   (the BIP-39 English word shape); longer or shorter runs are left alone.
5. ``ss58_address`` -- checksum-valid SS58 addresses, masked to ``6...4``
   characters rather than removed so tickets stay correlatable.

Redaction is idempotent: placeholders are never matched again, so redacting an
already-redacted payload yields the same payload and an all-zero report.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

CATEGORIES = ("env_secret", "api_token", "private_key", "mnemonic", "ss58_address")

_SECRET_NAME = (
    r"[A-Za-z0-9_]*"
    r"(?:SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY"
    r"|MNEMONIC|SEED|CREDENTIAL)"
    r"[A-Za-z0-9_]*"
)
_SECRET_NAME_RE = re.compile(rf"{_SECRET_NAME}", re.IGNORECASE)
_NOT_REDACTED = r"(?!\[REDACTED)"

_ENV_ASSIGNMENT_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(?P<name>{_SECRET_NAME})[ \t]*=[ \t]*"
    rf"{_NOT_REDACTED}(?P<value>\"[^\"\n]+\"|'[^'\n]+'|[^\s\"']+)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(
    rf"\b(?P<scheme>Bearer)[ \t]+{_NOT_REDACTED}[A-Za-z0-9\-._~+/]+=*",
    re.IGNORECASE,
)
_PREFIXED_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_\-])(?:sk-|ghp_|ormr_|ormas_)[A-Za-z0-9_\-]{8,}")
_HEX_KEY_RE = re.compile(r"(?<![0-9A-Za-z])(?:0x)?(?:[0-9a-fA-F]{64}){1,2}(?![0-9A-Za-z])")
_WORD_RUN_RE = re.compile(r"(?<![\w\-])[a-z]{3,8}(?:\s+[a-z]{3,8})*(?![\w\-])")
_MNEMONIC_LENGTHS = frozenset({12, 24})

_BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_SS58_CANDIDATE_RE = re.compile(rf"(?<![0-9A-Za-z])[{_BASE58_ALPHABET}]{{46,48}}(?![0-9A-Za-z])")


def _placeholder(category: str) -> str:
    return f"[REDACTED:{category}]"


@dataclass(frozen=True)
class RedactionReport:
    """Exact number of redactions applied per category.

    ``counts`` always contains every name in :data:`CATEGORIES`, in that order,
    so reports for different payloads compare and serialize identically.
    """

    counts: Mapping[str, int] = field(default_factory=lambda: dict.fromkeys(CATEGORIES, 0))

    @property
    def total(self) -> int:
        """Total redactions across all categories."""
        return sum(self.counts.values())


def _base58_decode(text: str) -> bytes:
    number = 0
    for char in text:
        number = number * 58 + _BASE58_ALPHABET.index(char)
    leading_zeros = len(text) - len(text.lstrip("1"))
    body = number.to_bytes((number.bit_length() + 7) // 8, "big")
    return b"\x00" * leading_zeros + body


def _is_ss58(candidate: str) -> bool:
    """True if ``candidate`` decodes to a 32-byte account id with a valid SS58 checksum."""
    raw = _base58_decode(candidate)
    if not raw:
        return False
    prefix_len = 1 if raw[0] < 64 else 2
    if len(raw) != prefix_len + 32 + 2:
        return False
    checksum = hashlib.blake2b(b"SS58PRE" + raw[:-2], digest_size=64).digest()[:2]
    return checksum == raw[-2:]


class _Redactor:
    """Applies the redaction rules and accumulates counts across one payload."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = dict.fromkeys(CATEGORIES, 0)
        self._active: set[int] = set()

    def _sub(self, pattern: re.Pattern[str], text: str, category: str,
             replace: Callable[[re.Match[str]], str | None]) -> str:
        def substitute(match: re.Match[str]) -> str:
            replacement = replace(match)
            if replacement is None:
                return match.group(0)
            self.counts[category] += 1
            return replacement

        return pattern.sub(substitute, text)

    def text(self, text: str) -> str:
        env = _placeholder("env_secret")
        token = _placeholder("api_token")
        text = self._sub(_ENV_ASSIGNMENT_RE, text, "env_secret",
                         lambda m: f"{m.group(0)[:m.start('value') - m.start()]}{env}")
        text = self._sub(_BEARER_RE, text, "api_token", lambda m: f"{m.group('scheme')} {token}")
        text = self._sub(_PREFIXED_TOKEN_RE, text, "api_token", lambda m: token)
        text = self._sub(_HEX_KEY_RE, text, "private_key", lambda m: _placeholder("private_key"))
        text = self._sub(
            _WORD_RUN_RE, text, "mnemonic",
            lambda m: _placeholder("mnemonic") if len(m.group(0).split()) in _MNEMONIC_LENGTHS else None,
        )
        return self._sub(
            _SS58_CANDIDATE_RE, text, "ss58_address",
            lambda m: f"{m.group(0)[:6]}...{m.group(0)[-4:]}" if _is_ss58(m.group(0)) else None,
        )

    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, (bytes, bytearray)):
            redacted = self.text(bytes(value).decode("utf-8", "surrogateescape"))
            return type(value)(redacted.encode("utf-8", "surrogateescape"))
        if not isinstance(value, (Mapping, list, tuple)):
            return value
        if id(value) in self._active:
            raise ValueError("cannot redact a self-referencing payload")
        self._active.add(id(value))
        try:
            if isinstance(value, Mapping):
                return {key: self._entry(key, item) for key, item in value.items()}
            items = [self.value(item) for item in value]
            return items if isinstance(value, list) else tuple(items)
        finally:
            self._active.discard(id(value))

    def _entry(self, key: Any, item: Any) -> Any:
        """Redact a mapping value, wiping string values stored under secret-looking keys."""
        if (isinstance(key, str) and isinstance(item, str) and item
                and not item.startswith("[REDACTED") and _SECRET_NAME_RE.fullmatch(key)):
            self.counts["env_secret"] += 1
            return _placeholder("env_secret")
        return self.value(item)


def redact_support_payload(text_or_obj: Any) -> tuple[Any, RedactionReport]:
    """Return a redacted copy of ``text_or_obj`` and the per-category redaction counts.

    Strings are scrubbed in place; bytes are scrubbed losslessly as UTF-8 and
    keep their type; mappings become dicts, lists stay lists and tuples stay
    tuples, with mapping keys left untouched. Other values (numbers, booleans,
    ``None``, arbitrary objects) are returned as-is and never stringified.
    The input is never mutated.

    Raises:
        ValueError: if a container contains itself.
    """
    redactor = _Redactor()
    redacted = redactor.value(text_or_obj)
    return redacted, RedactionReport(counts=redactor.counts)
