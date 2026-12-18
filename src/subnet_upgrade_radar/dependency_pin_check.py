"""Check bittensor/substrate-interface pins against runtime requirements (stdlib only).

:func:`check_bittensor_sdk_pins` reads ``requirements.txt`` text and compares
the version specifiers of ``bittensor`` and ``substrate-interface`` with the
version window an upcoming runtime upgrade needs (``min_version`` up to an
optional ``max_version``, both inclusive).

``min_version``/``max_version`` are either a version string, which applies to
``bittensor``, or a mapping of package name to version string, so that
``substrate-interface`` can be given its own window. Only packages with a
``min_version`` are checked.

Each occurrence of a checked package gets one of these statuses:

* ``compatible``: every version the pin allows lies inside the window.
* ``loose``: the pin allows versions inside the window, but also outside it.
* ``incompatible``: the pin allows no version inside the window.
* ``unpinned``: the requirement has no version specifier.
* ``unverifiable``: a direct URL reference (``pkg @ url``).
* ``invalid``: the version specifier could not be parsed.
* ``missing``: the package does not appear in the requirements at all.

Versions follow a PEP 440 subset: release segments with optional ``aN``,
``bN``, ``rcN``, ``.postN`` and ``.devN`` suffixes. The result is a plain,
deterministic dict.
"""
from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any, Union

TRACKED_PACKAGES = ("bittensor", "substrate-interface")

STATUS_COMPATIBLE = "compatible"
STATUS_LOOSE = "loose"
STATUS_INCOMPATIBLE = "incompatible"
STATUS_UNPINNED = "unpinned"
STATUS_UNVERIFIABLE = "unverifiable"
STATUS_INVALID = "invalid"
STATUS_MISSING = "missing"

VersionSpec = Union[str, Mapping[str, str]]
# A version key is an orderable tuple; a bound is (key, inclusive).
Key = tuple[Any, ...]
Bound = tuple[Key, bool]

_VERSION_RE = re.compile(
    r"[vV]?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre_phase>a|b|rc)(?P<pre_num>\d*))?"
    r"(?:[-_.]?post(?P<post>\d*))?"
    r"(?:[-_.]?dev(?P<dev>\d*))?",
    re.ASCII | re.IGNORECASE,
)
_PRE_PHASES = ("a", "b", "rc")
_CLAUSE_RE = re.compile(r"(~=|===|==|!=|<=|>=|<|>)\s*(\S+)")
_REQUIREMENT_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[[^\]]*\])?\s*(?P<rest>.*)",
    re.DOTALL,
)
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#.*")
_OPTION_RE = re.compile(r"\s--?[A-Za-z]")


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _release_key(release: tuple[int, ...], pre: Key, post: int, dev: Key) -> Key:
    stripped = list(release)
    while len(stripped) > 1 and stripped[-1] == 0:
        stripped.pop()
    return (tuple(stripped), pre, post, dev)


def _final_key(release: tuple[int, ...]) -> Key:
    """Return the key of the final (non pre-, post- or dev-) release."""
    return _release_key(release, (1,), -1, (1, 0))


def _parse_version(text: str) -> tuple[tuple[int, ...], Key]:
    """Return ``(release, sort_key)`` for a version string.

    Raises:
        ValueError: if ``text`` is not a supported version.
    """
    match = _VERSION_RE.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"invalid version: {text!r}")
    release = tuple(int(part) for part in match["release"].split("."))
    phase = (match["pre_phase"] or "").lower()
    post = match["post"]
    dev = match["dev"]
    if phase:
        pre: Key = (0, _PRE_PHASES.index(phase), int(match["pre_num"] or 0))
    elif post is None and dev is not None:
        pre = (-1,)  # X.devN sorts before X.aN
    else:
        pre = (1,)
    post_key = -1 if post is None else int(post or 0)
    dev_key = (1, 0) if dev is None else (0, int(dev or 0))
    return release, _release_key(release, pre, post_key, dev_key)


def _bump(release: tuple[int, ...]) -> tuple[int, ...]:
    return release[:-1] + (release[-1] + 1,)


def _tighter_lower(a: Bound | None, b: Bound | None) -> Bound | None:
    """Return the more restrictive lower bound, preferring ``a`` on ties."""
    if a is None or b is None:
        return b if a is None else a
    if b[0] > a[0] or (b[0] == a[0] and a[1] and not b[1]):
        return b
    return a


def _tighter_upper(a: Bound | None, b: Bound | None) -> Bound | None:
    """Return the more restrictive upper bound, preferring ``a`` on ties."""
    if a is None or b is None:
        return b if a is None else a
    if b[0] < a[0] or (b[0] == a[0] and a[1] and not b[1]):
        return b
    return a


class _Range:
    """A version interval with optional excluded single versions."""

    def __init__(self) -> None:
        self.lower: Bound | None = None
        self.upper: Bound | None = None
        self.excluded: list[Key] = []

    def restrict(self, lower: Bound | None, upper: Bound | None) -> None:
        self.lower = _tighter_lower(self.lower, lower)
        self.upper = _tighter_upper(self.upper, upper)

    def is_empty_with(self, lower: Bound | None, upper: Bound | None) -> bool:
        """Return True if this range intersected with [lower, upper] is empty."""
        low = _tighter_lower(self.lower, lower)
        high = _tighter_upper(self.upper, upper)
        if low is None or high is None or low[0] < high[0]:
            return False
        if low[0] > high[0] or not (low[1] and high[1]):
            return True
        return low[0] in self.excluded

    def within(self, lower: Bound | None, upper: Bound | None) -> bool:
        """Return True if every version in this range lies in [lower, upper]."""
        return (
            _tighter_lower(self.lower, lower) == self.lower
            and _tighter_upper(self.upper, upper) == self.upper
        )


def _apply_clause(spec_range: _Range, operator: str, version: str) -> None:
    """Narrow ``spec_range`` by one specifier clause; raise ValueError if invalid."""
    if version.endswith(".*"):
        if operator not in ("==", "!="):
            raise ValueError(f"wildcard not allowed with {operator}")
        release, _ = _parse_version(version[:-2])
        if operator == "==":
            spec_range.restrict(
                (_final_key(release), True), (_final_key(_bump(release)), False)
            )
        # "!= X.*" removes a whole sub-range; it never narrows the outer bounds.
        return
    release, key = _parse_version(version)
    if operator in ("==", "==="):
        spec_range.restrict((key, True), (key, True))
    elif operator == "!=":
        spec_range.excluded.append(key)
    elif operator == ">=":
        spec_range.restrict((key, True), None)
    elif operator == ">":
        spec_range.restrict((key, False), None)
    elif operator == "<=":
        spec_range.restrict(None, (key, True))
    elif operator == "<":
        spec_range.restrict(None, (key, False))
    else:  # "~="
        if len(release) < 2:
            raise ValueError("~= needs at least two release segments")
        spec_range.restrict((key, True), (_final_key(_bump(release[:-1])), False))


def _parse_specifier(specifier: str) -> _Range:
    """Parse a comma-separated specifier set; raise ValueError if invalid."""
    spec_range = _Range()
    for clause in specifier.split(","):
        match = _CLAUSE_RE.fullmatch(clause.strip())
        if match is None:
            raise ValueError(f"invalid specifier clause: {clause.strip()!r}")
        _apply_clause(spec_range, match[1], match[2])
    return spec_range


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(start_line, line)`` with continuations joined and comments removed."""
    start = 0
    parts: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not parts:
            start = lineno
        line = _INLINE_COMMENT_RE.sub("", raw).strip()
        if line.endswith("\\"):
            parts.append(line[:-1])
            continue
        parts.append(line)
        yield start, " ".join(parts).strip()
        parts = []
    if parts:
        yield start, " ".join(parts).strip()


def _requirements(text: str) -> Iterator[tuple[int, str, str]]:
    """Yield ``(line, normalized_name, rest)`` for each requirement line."""
    for lineno, line in _logical_lines(text):
        if not line or line.startswith("-"):
            continue
        line = _OPTION_RE.split(line, maxsplit=1)[0]
        match = _REQUIREMENT_RE.fullmatch(line)
        if match is not None:
            yield lineno, normalize_name(match["name"]), match["rest"].strip()


def _window_text(window: Mapping[str, str | None]) -> str:
    if window["max_version"] is None:
        return f">={window['min_version']}"
    return f">={window['min_version']}, <={window['max_version']}"


def _evaluate(rest: str, window: Mapping[str, Any]) -> tuple[str, str, str]:
    """Return ``(specifier, status, message)`` for one requirement remainder."""
    if rest.startswith("@"):
        return "", STATUS_UNVERIFIABLE, "Direct URL reference; version cannot be checked."
    specifier = rest.split(";", 1)[0].strip()
    if specifier.startswith("(") and specifier.endswith(")"):
        specifier = specifier[1:-1].strip()
    required = _window_text(window)
    if not specifier:
        return "", STATUS_UNPINNED, f"No version pin; runtime requires {required}."
    try:
        spec_range = _parse_specifier(specifier)
    except ValueError:
        return specifier, STATUS_INVALID, "Version specifier could not be parsed."
    lower, upper = window["lower"], window["upper"]
    if spec_range.is_empty_with(lower, upper):
        return specifier, STATUS_INCOMPATIBLE, (
            f"Pin {specifier} allows no version in the required range {required}."
        )
    if spec_range.within(lower, upper):
        return specifier, STATUS_COMPATIBLE, f"Pin {specifier} satisfies {required}."
    return specifier, STATUS_LOOSE, (
        f"Pin {specifier} also allows versions outside the required range {required}."
    )


def _as_mapping(value: VersionSpec | None, argument: str) -> dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, str):
        value = {"bittensor": value}
    if not isinstance(value, Mapping):
        raise TypeError(f"{argument} must be a string or a mapping")
    result: dict[str, str] = {}
    for name, version in value.items():
        package = normalize_name(name) if isinstance(name, str) else name
        if package not in TRACKED_PACKAGES:
            raise ValueError(f"{argument} names an untracked package: {name!r}")
        if not isinstance(version, str):
            raise TypeError(f"{argument} versions must be strings")
        result[package] = version.strip()
    return result


def _required_windows(
    min_version: VersionSpec, max_version: VersionSpec | None
) -> dict[str, dict[str, Any]]:
    """Validate the requirement arguments and return per-package windows."""
    minimums = _as_mapping(min_version, "min_version")
    maximums = _as_mapping(max_version, "max_version")
    if not minimums:
        raise ValueError("min_version must name at least one package")
    extra = sorted(set(maximums) - set(minimums))
    if extra:
        raise ValueError(f"max_version given without min_version for: {', '.join(extra)}")
    windows: dict[str, dict[str, Any]] = {}
    for package in TRACKED_PACKAGES:
        if package not in minimums:
            continue
        _, low_key = _parse_version(minimums[package])
        maximum = maximums.get(package)
        high_key = None if maximum is None else _parse_version(maximum)[1]
        if high_key is not None and high_key < low_key:
            raise ValueError(f"max_version is below min_version for {package}")
        windows[package] = {
            "min_version": minimums[package],
            "max_version": maximum,
            "lower": (low_key, True),
            "upper": None if high_key is None else (high_key, True),
        }
    return windows


def check_bittensor_sdk_pins(
    requirements_text: str,
    *,
    min_version: VersionSpec,
    max_version: VersionSpec | None = None,
) -> dict[str, Any]:
    """Validate SDK pins in ``requirements_text`` against a required version window.

    Args:
        requirements_text: Contents of a pip ``requirements.txt`` file.
        min_version: Lowest version the upcoming runtime needs (inclusive);
            a string applies to ``bittensor``, a mapping names packages.
        max_version: Optional highest supported version (inclusive), in the
            same form as ``min_version``.

    Returns:
        A dict with ``ok`` (True only if every checked pin is compatible),
        ``required`` (package -> ``min_version``/``max_version``) and ``pins``
        (one entry per occurrence, plus ``missing`` entries, sorted by package
        and line). Each pin has ``package``, ``line``, ``specifier``,
        ``status`` and ``message``.

    Raises:
        TypeError: if an argument has the wrong type.
        ValueError: if a version is invalid, a package is not tracked, or
            ``max_version`` is below ``min_version``.
    """
    if not isinstance(requirements_text, str):
        raise TypeError("requirements_text must be a string")
    windows = _required_windows(min_version, max_version)

    pins: list[dict[str, Any]] = []
    for lineno, package, rest in _requirements(requirements_text):
        if package not in windows:
            continue
        specifier, status, message = _evaluate(rest, windows[package])
        pins.append({
            "package": package, "line": lineno, "specifier": specifier,
            "status": status, "message": message,
        })
    found = {pin["package"] for pin in pins}
    for package, window in windows.items():
        if package not in found:
            pins.append({
                "package": package, "line": None, "specifier": "",
                "status": STATUS_MISSING,
                "message": f"Not listed; runtime requires {_window_text(window)}.",
            })
    pins.sort(key=lambda pin: (TRACKED_PACKAGES.index(pin["package"]), pin["line"] or 0))

    return {
        "ok": all(pin["status"] == STATUS_COMPATIBLE for pin in pins),
        "required": {
            package: {
                "min_version": window["min_version"],
                "max_version": window["max_version"],
            }
            for package, window in windows.items()
        },
        "pins": pins,
    }
