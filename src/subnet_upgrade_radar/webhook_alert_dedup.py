"""Persistent JSON deduplication store for webhook alerts (stdlib only).

Scheduled cron runs re-detect the same runtime upgrade until it is resolved,
so without memory every run would post the same Discord message or open the
same GitHub issue again. :class:`AlertDedupStore` remembers, per channel,
which alert keys were already delivered and when, and persists that state to a
small JSON file between runs.

Typical use in a cron job::

    store = AlertDedupStore.load("state/alert-dedup.json", ttl_s=7 * 86400)
    if store.claim("discord", payload_fingerprint(payload), now=time.time()):
        post_to_discord(payload)
    store.prune(now=time.time())
    store.save()

Timestamps are Unix epoch seconds supplied by the caller, so behaviour is
fully deterministic. Saving writes a temporary file next to the target and
atomically renames it, so an interrupted run never leaves a truncated store.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "subnet_upgrade_radar.alert_dedup/v1"
CHANNELS = ("discord", "github_issue")
DEFAULT_TTL_S = 7 * 24 * 60 * 60


class DedupStoreError(ValueError):
    """Raised when the store file or an argument is malformed."""


def payload_fingerprint(payload: Any) -> str:
    """Return a stable SHA-256 hex digest of a JSON-serializable ``payload``.

    Key order does not affect the digest, so semantically equal payloads built
    in different runs map to the same dedup key.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_channel(channel: Any) -> str:
    if channel not in CHANNELS:
        raise DedupStoreError(f"channel must be one of {', '.join(CHANNELS)}")
    return channel


def _check_key(key: Any) -> str:
    if not isinstance(key, str) or not key.strip():
        raise DedupStoreError("alert key must be a non-empty string")
    return key


def _check_time(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DedupStoreError(f"{field} must be a number of epoch seconds")
    if not math.isfinite(value) or value < 0:
        raise DedupStoreError(f"{field} must be a finite, non-negative number")
    return value


def _check_ttl(ttl_s: Any) -> float | None:
    if ttl_s is None:
        return None
    ttl = _check_time(ttl_s, "ttl_s")
    if ttl == 0:
        raise DedupStoreError("ttl_s must be positive, or None to never expire")
    return ttl


def _parse_entries(document: Any) -> dict[str, dict[str, float]]:
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise DedupStoreError(f"store file is not a {SCHEMA} document")
    raw_entries = document.get("entries")
    if not isinstance(raw_entries, dict):
        raise DedupStoreError("store file 'entries' must be an object")
    entries: dict[str, dict[str, float]] = {channel: {} for channel in CHANNELS}
    for channel, keys in raw_entries.items():
        _check_channel(channel)
        if not isinstance(keys, dict):
            raise DedupStoreError(f"store file entries for {channel} must be an object")
        for key, sent_at in keys.items():
            entries[channel][_check_key(key)] = _check_time(sent_at, f"{channel} sent_at")
    return entries


class AlertDedupStore:
    """Per-channel record of delivered alert keys, persisted as JSON.

    An alert counts as a duplicate while less than ``ttl_s`` seconds have
    passed since it was last sent; ``ttl_s=None`` suppresses repeats forever.
    """

    def __init__(self, path: str | os.PathLike[str], *, ttl_s: float | None = DEFAULT_TTL_S) -> None:
        self.path = Path(path)
        self.ttl_s = _check_ttl(ttl_s)
        self._entries: dict[str, dict[str, float]] = {channel: {} for channel in CHANNELS}

    @classmethod
    def load(cls, path: str | os.PathLike[str], *, ttl_s: float | None = DEFAULT_TTL_S) -> AlertDedupStore:
        """Load the store from ``path``; a missing file yields an empty store."""
        store = cls(path, ttl_s=ttl_s)
        try:
            text = store.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return store
        try:
            document = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DedupStoreError("store file is not valid JSON") from exc
        store._entries = _parse_entries(document)
        return store

    def is_duplicate(self, channel: str, key: str, *, now: float) -> bool:
        """Return True if ``key`` was sent on ``channel`` within the TTL."""
        sent_at = self._entries[_check_channel(channel)].get(_check_key(key))
        if sent_at is None:
            return False
        return not self._expired(sent_at, _check_time(now, "now"))

    def mark_sent(self, channel: str, key: str, *, now: float) -> None:
        """Record that ``key`` was delivered on ``channel`` at ``now``."""
        self._entries[_check_channel(channel)][_check_key(key)] = _check_time(now, "now")

    def claim(self, channel: str, key: str, *, now: float) -> bool:
        """Return True and record ``key`` if it should be sent, else False."""
        if self.is_duplicate(channel, key, now=now):
            return False
        self.mark_sent(channel, key, now=now)
        return True

    def forget(self, channel: str, key: str) -> bool:
        """Drop ``key`` from ``channel`` so it alerts again; return True if it existed."""
        return self._entries[_check_channel(channel)].pop(_check_key(key), None) is not None

    def prune(self, *, now: float) -> int:
        """Remove expired entries and return how many were removed."""
        now = _check_time(now, "now")
        removed = 0
        for keys in self._entries.values():
            for key in [key for key, sent_at in keys.items() if self._expired(sent_at, now)]:
                del keys[key]
                removed += 1
        return removed

    def keys(self, channel: str) -> list[str]:
        """Return the recorded keys for ``channel`` in sorted order."""
        return sorted(self._entries[_check_channel(channel)])

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON document persisted by :meth:`save`."""
        return {
            "schema": SCHEMA,
            "entries": {
                channel: dict(sorted(self._entries[channel].items())) for channel in CHANNELS
            },
        }

    def save(self) -> None:
        """Atomically write the store to :attr:`path`, creating parent directories."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(tmp_name, self.path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def _expired(self, sent_at: float, now: float) -> bool:
        return self.ttl_s is not None and now - sent_at >= self.ttl_s
