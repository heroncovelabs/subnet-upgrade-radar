"""Storage cutover readiness checklist evaluator.

Pure stdlib and deterministic. Validates, for a cutover from a public repo
data store to a private repo data store (Graded rollout):

- snapshot parity (row counts and checksums match)
- write-probe latency (p95 within a limit)
- rollback tags (required tags present)
- writer-fence confirmation (old writers fenced)

Input is a mapping with keys ``snapshot``, ``write_probe``, ``rollback``
and ``writer_fence``.
"""
from __future__ import annotations

from typing import Any, Mapping

DEFAULT_MAX_LATENCY_MS = 250.0
DEFAULT_REQUIRED_TAGS = ("pre-cutover", "rollback-ready")


def _num(label: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, got {type(value).__name__}")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{label} must be finite")
    if value < 0:
        raise ValueError(f"{label} must be >= 0, got {value}")
    return float(value)


def _section(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    sec = data.get(key)
    if not isinstance(sec, Mapping):
        raise ValueError(f"{key} must be a mapping")
    return sec


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "status": "pass" if ok else "fail", "detail": detail}


def _snapshot(sec: Mapping[str, Any]) -> dict[str, Any]:
    tables = sec.get("tables")
    if not isinstance(tables, Mapping) or not tables:
        raise ValueError("snapshot.tables must be a non-empty mapping")
    bad: list[str] = []
    for name in sorted(tables, key=str):
        t = tables[name]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("snapshot table names must be non-empty strings")
        if not isinstance(t, Mapping):
            raise ValueError(f"snapshot table {name!r} must be a mapping")
        src = _num(f"snapshot table {name!r} public_rows", t.get("public_rows"))
        dst = _num(f"snapshot table {name!r} private_rows", t.get("private_rows"))
        c1, c2 = t.get("public_checksum"), t.get("private_checksum")
        for c in (c1, c2):
            if not isinstance(c, str) or not c:
                raise ValueError(f"snapshot table {name!r} checksums must be non-empty strings")
        if src != dst or c1 != c2:
            bad.append(name)
    if bad:
        return _check("snapshot_parity", False, "mismatch in: " + ", ".join(bad))
    return _check("snapshot_parity", True, f"{len(tables)} table(s) match")


def _latency(sec: Mapping[str, Any]) -> dict[str, Any]:
    samples = sec.get("latencies_ms")
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError("write_probe.latencies_ms must be a non-empty list")
    vals = sorted(_num("write_probe latency", s) for s in samples)
    limit = _num("write_probe.max_p95_ms", sec.get("max_p95_ms", DEFAULT_MAX_LATENCY_MS))
    idx = -(-95 * len(vals) // 100) - 1  # nearest-rank p95
    p95 = vals[max(idx, 0)]
    return _check(
        "write_probe_latency",
        p95 <= limit,
        f"p95 {p95:.1f} ms vs limit {limit:.1f} ms",
    )


def _rollback(sec: Mapping[str, Any]) -> dict[str, Any]:
    tags = sec.get("tags")
    if not isinstance(tags, (list, tuple)) or any(not isinstance(t, str) for t in tags):
        raise ValueError("rollback.tags must be a list of strings")
    required = sec.get("required_tags", list(DEFAULT_REQUIRED_TAGS))
    if not isinstance(required, (list, tuple)) or not required or any(
        not isinstance(t, str) or not t for t in required
    ):
        raise ValueError("rollback.required_tags must be a non-empty list of strings")
    missing = sorted(set(required) - set(tags))
    if missing:
        return _check("rollback_tags", False, "missing tags: " + ", ".join(missing))
    return _check("rollback_tags", True, "all required tags present")


def _fence(sec: Mapping[str, Any]) -> dict[str, Any]:
    writers = sec.get("writers")
    if not isinstance(writers, Mapping) or not writers:
        raise ValueError("writer_fence.writers must be a non-empty mapping")
    unfenced: list[str] = []
    for name in sorted(writers, key=str):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("writer names must be non-empty strings")
        if not isinstance(writers[name], bool):
            raise ValueError(f"writer {name!r} fence flag must be bool")
        if not writers[name]:
            unfenced.append(name)
    if unfenced:
        return _check("writer_fence", False, "unfenced writers: " + ", ".join(unfenced))
    return _check("writer_fence", True, f"{len(writers)} writer(s) fenced")


def evaluate_cutover_readiness(data: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate the checklist; raises ValueError on invalid input."""
    if not isinstance(data, Mapping):
        raise ValueError("input must be a mapping")
    checks = [
        _snapshot(_section(data, "snapshot")),
        _latency(_section(data, "write_probe")),
        _rollback(_section(data, "rollback")),
        _fence(_section(data, "writer_fence")),
    ]
    ready = all(c["status"] == "pass" for c in checks)
    return {"ready": ready, "verdict": "Graded: ready" if ready else "Graded: blocked", "checks": checks}


def render_markdown(result: Mapping[str, Any]) -> str:
    """Render an evaluation result as markdown."""
    lines = ["# Cutover readiness", "", f"Verdict: {result['verdict']}", ""]
    for c in result["checks"]:
        lines.append(f"- [{'x' if c['status'] == 'pass' else ' '}] {c['name']}: {c['detail']}")
    lines += ["", "The Ormas team", ""]
    return "\n".join(lines)
