"""Static scanner for btcli invocations affected by known breaking changes.

Shell scripts, CI workflows and Makefiles are scanned line by line (with
backslash continuations joined) for btcli usage that is silently ignored,
crashes, or relies on removed/deprecated flags. Findings never include the
scanned text itself, so secrets passed on the command line are not echoed.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = frozenset({".git", ".venv", "__pycache__", "node_modules"})
SCRIPT_SUFFIXES = frozenset({".sh", ".bash", ".yml", ".yaml"})
MAKEFILE_NAMES = frozenset({"Makefile", "makefile", "GNUmakefile"})
MAX_FILE_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True)
class BtcliFinding:
    """A single btcli compatibility issue found in a script file.

    ``relpath`` is POSIX-style and relative to the scanned root; ``line`` is
    the 1-based physical line where the offending (logical) command starts.
    """

    rule_id: str
    severity: str  # "breaking" | "warning"
    relpath: str
    line: int
    message: str
    migration_hint: str


_BTCLI = r"\bbtcli\b"
_FLAG_END = r"(?![\w.-])"

# rule_id -> (pattern, severity, message, migration_hint)
_RULES: dict[str, tuple[re.Pattern[str], str, str, str]] = {
    "BTCLI001": (
        re.compile(_BTCLI + r".*\s--announce[-_]only" + _FLAG_END),
        "breaking",
        "btcli --announce-only is silently dropped and the command is not "
        "announced as intended (btcli #898).",
        "Remove --announce-only and run the explicit announce/commit step, "
        "then verify the on-chain state after the command.",
    ),
    "BTCLI002": (
        re.compile(r"(?<!\w)max[_-]uids(?![\w-])"),
        "warning",
        "Legacy max_uids hyperparameter reference (btcli #759).",
        "Use the max_allowed_uids hyperparameter name expected by current btcli.",
    ),
    "BTCLI003": (
        re.compile(
            _BTCLI + r"\s+(?:stake|st)\s+(?:remove|unstake)\b.*\s--all" + _FLAG_END
        ),
        "breaking",
        "btcli stake remove --all crashes instead of unstaking (btcli #1021).",
        "Unstake per hotkey/netuid with explicit --amount, or upgrade btcli to "
        "a release containing the #1021 fix.",
    ),
    "BTCLI004": (
        re.compile(r"--subtensor\.(?:network|chain_endpoint)" + _FLAG_END),
        "warning",
        "Deprecated --subtensor.network/--subtensor.chain_endpoint flag.",
        "Use --network (accepts a network name or a ws:// endpoint).",
    ),
}


def _is_script(name: str) -> bool:
    return name in MAKEFILE_NAMES or os.path.splitext(name)[1] in SCRIPT_SUFFIXES


def _iter_script_files(root: Path) -> Iterator[Path]:
    """Yield regular script files under root, never escaping it via symlinks."""
    real_root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if not _is_script(name):
                continue
            path = Path(dirpath) / name
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if resolved.is_file() and resolved.is_relative_to(real_root):
                yield path


def _read_text(path: Path) -> str | None:
    """Return decoded file text, or None for unreadable, huge or binary files."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data:
        return None
    return data.decode("utf-8", errors="replace")


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield (start_line, text) pairs, joining backslash-continued lines.

    Full-line ``#`` comments are skipped since they are never executed.
    """
    start = 0
    parts: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not parts:
            if stripped.startswith("#"):
                continue
            start = lineno
        if stripped.endswith("\\"):
            parts.append(stripped[:-1])
            continue
        parts.append(stripped)
        yield start, " ".join(parts)
        parts = []
    if parts:
        yield start, " ".join(parts)


def _scan_text(text: str, relpath: str) -> set[BtcliFinding]:
    findings: set[BtcliFinding] = set()
    for line, logical in _logical_lines(text):
        for rule_id, (pattern, severity, message, hint) in _RULES.items():
            if pattern.search(logical):
                findings.add(BtcliFinding(
                    rule_id=rule_id, severity=severity, relpath=relpath,
                    line=line, message=message, migration_hint=hint,
                ))
    return findings


def scan_scripts_for_btcli(root: Path) -> list[BtcliFinding]:
    """Scan shell, YAML and Makefile files under root for btcli breaking patterns.

    Only ``.sh``, ``.bash``, ``.yml``, ``.yaml`` and Makefile files located
    inside ``root`` are read; symlinks resolving outside it, binary files and
    unreadable files are skipped. A missing or non-directory root yields no
    findings. Results are sorted by (relpath, line, rule_id).
    """
    root = Path(root)
    if not root.is_dir():
        return []
    findings: set[BtcliFinding] = set()
    for path in _iter_script_files(root):
        text = _read_text(path)
        if text is None:
            continue
        findings |= _scan_text(text, path.relative_to(root).as_posix())
    return sorted(findings, key=lambda f: (f.relpath, f.line, f.rule_id))
