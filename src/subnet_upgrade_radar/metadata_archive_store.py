"""Content-addressed JSON archive for Finney runtime metadata snapshots.

Snapshots are stored on disk as canonical JSON blobs named after their
SHA-256 digest, so identical metadata always maps to the same file and the
archive is safe to copy, deduplicate or verify offline. A small index maps
``spec_version`` to the digests observed for that version, which lets callers
look up "what did spec 506 look like" and diff any two archived snapshots.

Everything here is pure stdlib (``hashlib``/``json``/``os``/``pathlib``) and
performs no network I/O. Error messages name the offending field but never
echo snapshot contents, so metadata passed in cannot leak through exceptions.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .diff import MetadataChange, diff_runtime_metadata

SCHEMA_VERSION = "1"
INDEX_FILENAME = "index.json"
BLOBS_DIRNAME = "blobs"
MAX_SPEC_VERSION = 2**32 - 1  # spec_version is a u32 on-chain

_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ArchiveError(ValueError):
    """Raised when a snapshot, digest or archive layout is malformed."""


@dataclass(frozen=True)
class ArchiveEntry:
    """One archived snapshot: its digest, spec_version and byte size."""

    sha256: str
    spec_version: int
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        """Return the entry as a plain JSON-compatible dict."""
        return {
            "sha256": self.sha256,
            "spec_version": self.spec_version,
            "size_bytes": self.size_bytes,
        }


def canonical_json(value: Any) -> str:
    """Serialise ``value`` to canonical JSON (sorted keys, no whitespace, ASCII).

    Equal snapshots always produce byte-identical text, which is what makes the
    digest a stable content address.

    Raises:
        ArchiveError: If ``value`` is not JSON-serialisable.
    """
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        raise ArchiveError("snapshot: not JSON-serialisable") from None


def snapshot_digest(snapshot: Mapping[str, Any]) -> str:
    """Return the lowercase hex SHA-256 of the canonical JSON of ``snapshot``.

    Raises:
        ArchiveError: If ``snapshot`` is not a mapping or not serialisable.
    """
    _check_snapshot(snapshot)
    return hashlib.sha256(canonical_json(snapshot).encode("ascii")).hexdigest()


class MetadataArchiveStore:
    """Filesystem-backed, content-addressed archive of metadata snapshots.

    Layout under ``root``::

        index.json          # {"schema_version": "1", "spec_versions": {...}}
        blobs/<sha256>.json # canonical JSON snapshot bodies

    The index maps ``str(spec_version)`` to the sorted list of digests seen for
    that version, so re-archiving an identical snapshot is idempotent.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self._root = Path(root)
        self._blobs = self._root / BLOBS_DIRNAME
        self._index_path = self._root / INDEX_FILENAME

    @property
    def root(self) -> Path:
        """Archive root directory."""
        return self._root

    # -- writes ---------------------------------------------------------
    def put(self, snapshot: Mapping[str, Any]) -> ArchiveEntry:
        """Archive ``snapshot`` and return its :class:`ArchiveEntry`.

        The snapshot must carry an integer ``spec_version``. Writing the same
        snapshot twice is a no-op beyond rewriting identical bytes.

        Raises:
            ArchiveError: If the snapshot is malformed.
        """
        _check_snapshot(snapshot)
        spec_version = _check_spec_version(snapshot.get("spec_version"))
        body = canonical_json(snapshot)
        digest = hashlib.sha256(body.encode("ascii")).hexdigest()

        self._blobs.mkdir(parents=True, exist_ok=True)
        blob_path = self._blob_path(digest)
        if not blob_path.exists():
            _atomic_write(blob_path, body)

        index = self._read_index()
        digests = index.setdefault(str(spec_version), [])
        if digest not in digests:
            digests.append(digest)
            digests.sort()
            self._write_index(index)

        return ArchiveEntry(sha256=digest, spec_version=spec_version, size_bytes=len(body))

    def put_many(self, snapshots: Iterable[Mapping[str, Any]]) -> list[ArchiveEntry]:
        """Archive each snapshot in order and return the resulting entries."""
        return [self.put(snapshot) for snapshot in snapshots]

    # -- reads ----------------------------------------------------------
    def get(self, digest: str) -> dict[str, Any]:
        """Return the snapshot stored under ``digest``.

        Raises:
            ArchiveError: If ``digest`` is malformed, unknown, or the stored
                blob is not a JSON object.
        """
        _check_digest(digest)
        blob_path = self._blob_path(digest)
        if not blob_path.is_file():
            raise ArchiveError("sha256: no snapshot archived under this digest")
        try:
            data = json.loads(blob_path.read_text(encoding="ascii"))
        except (OSError, ValueError, UnicodeDecodeError):
            raise ArchiveError("blob: unreadable or invalid JSON") from None
        if not isinstance(data, dict):
            raise ArchiveError("blob: expected a JSON object")
        return data

    def has(self, digest: str) -> bool:
        """Return True if a snapshot is archived under ``digest``.

        Raises:
            ArchiveError: If ``digest`` is not 64 lowercase hex characters.
        """
        _check_digest(digest)
        return self._blob_path(digest).is_file()

    def digests_for_spec_version(self, spec_version: int) -> list[str]:
        """Return the sorted digests archived for ``spec_version`` (may be empty).

        Raises:
            ArchiveError: If ``spec_version`` is not a valid u32.
        """
        version = _check_spec_version(spec_version)
        return list(self._read_index().get(str(version), []))

    def spec_versions(self) -> list[int]:
        """Return every archived spec_version in ascending order."""
        return sorted(int(key) for key in self._read_index())

    def latest_for_spec_version(self, spec_version: int) -> dict[str, Any]:
        """Return the snapshot for ``spec_version``.

        When several distinct snapshots share a spec_version the
        lexicographically greatest digest wins, which keeps the choice
        deterministic.

        Raises:
            ArchiveError: If nothing is archived for ``spec_version``.
        """
        digests = self.digests_for_spec_version(spec_version)
        if not digests:
            raise ArchiveError("spec_version: no snapshot archived for this version")
        return self.get(digests[-1])

    def entries(self) -> list[ArchiveEntry]:
        """Return every archived entry ordered by (spec_version, digest)."""
        result: list[ArchiveEntry] = []
        for key, digests in self._read_index().items():
            version = int(key)
            for digest in digests:
                blob_path = self._blob_path(digest)
                size = blob_path.stat().st_size if blob_path.is_file() else 0
                result.append(ArchiveEntry(sha256=digest, spec_version=version, size_bytes=size))
        result.sort(key=lambda entry: (entry.spec_version, entry.sha256))
        return result

    def verify(self) -> list[str]:
        """Return the digests whose stored bytes no longer match their name.

        Missing blobs referenced by the index are reported too, so a corrupted
        or partially copied archive is detectable without network access.
        """
        broken: list[str] = []
        for key, digests in self._read_index().items():
            for digest in digests:
                blob_path = self._blob_path(digest)
                if not blob_path.is_file():
                    broken.append(digest)
                    continue
                try:
                    body = blob_path.read_bytes()
                except OSError:
                    broken.append(digest)
                    continue
                if hashlib.sha256(body).hexdigest() != digest:
                    broken.append(digest)
        return sorted(broken)

    # -- diffing --------------------------------------------------------
    def diff(
        self,
        before_digest: str,
        after_digest: str,
    ) -> list[MetadataChange]:
        """Diff two archived snapshots by digest.

        Raises:
            ArchiveError: If either digest is malformed or unknown.
        """
        return diff_runtime_metadata(self.get(before_digest), self.get(after_digest))

    def diff_spec_versions(
        self,
        before_spec_version: int,
        after_spec_version: int,
    ) -> list[MetadataChange]:
        """Diff the snapshots archived for two spec_versions.

        Raises:
            ArchiveError: If either spec_version has no archived snapshot.
        """
        return diff_runtime_metadata(
            self.latest_for_spec_version(before_spec_version),
            self.latest_for_spec_version(after_spec_version),
        )

    # -- internals ------------------------------------------------------
    def _blob_path(self, digest: str) -> Path:
        return self._blobs / f"{digest}.json"

    def _read_index(self) -> dict[str, list[str]]:
        if not self._index_path.is_file():
            return {}
        try:
            raw = json.loads(self._index_path.read_text(encoding="ascii"))
        except (OSError, ValueError, UnicodeDecodeError):
            raise ArchiveError("index: unreadable or invalid JSON") from None
        if not isinstance(raw, dict):
            raise ArchiveError("index: expected a JSON object")
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ArchiveError("index: unsupported schema_version")
        spec_versions = raw.get("spec_versions")
        if not isinstance(spec_versions, dict):
            raise ArchiveError("index: expected a spec_versions object")
        index: dict[str, list[str]] = {}
        for key, digests in spec_versions.items():
            version = _check_spec_version(_parse_version_key(key))
            if not isinstance(digests, list):
                raise ArchiveError("index: expected a list of digests")
            for digest in digests:
                _check_digest(digest)
            index[str(version)] = sorted(set(digests))
        return index

    def _write_index(self, index: Mapping[str, list[str]]) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "spec_versions": {key: sorted(set(value)) for key, value in index.items()},
        }
        self._root.mkdir(parents=True, exist_ok=True)
        _atomic_write(self._index_path, canonical_json(payload))


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(handle, "w", encoding="ascii", newline="\n") as stream:
            stream.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _parse_version_key(key: Any) -> Any:
    if not isinstance(key, str) or not key.isdigit():
        raise ArchiveError("index: spec_version keys must be decimal strings")
    return int(key)


def _check_snapshot(snapshot: Any) -> None:
    if not isinstance(snapshot, Mapping):
        raise ArchiveError("snapshot: expected a mapping")


def _check_spec_version(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ArchiveError("spec_version: expected an integer")
    if value < 0 or value > MAX_SPEC_VERSION:
        raise ArchiveError(f"spec_version: must be in [0, {MAX_SPEC_VERSION}]")
    return value


def _check_digest(value: Any) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ArchiveError("sha256: expected 64 lowercase hex characters")
