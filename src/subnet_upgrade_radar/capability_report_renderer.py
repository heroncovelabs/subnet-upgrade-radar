"""Render a static Markdown capability report from a subnet capability index.

The report is built from plain :class:`CapabilityRow` records, each describing
one subnet's position on the Bittensor capability stack: its ``netuid``, an
optional display ``name``, the capability ids it offers, a ``maturity`` label
and the structural ``gaps`` that remain open.

The renderer is deliberately pure and deterministic:

* only the standard library is used;
* the clock is never read, so repeated renders are byte-identical;
* subnets are grouped into one section per capability, sections follow the
  canonical stack order with unknown capability ids appended in lexical order,
  and each section lists its subnets by ascending ``netuid``;
* every value that reaches a Markdown table cell passes through
  :func:`sanitize_cell`, which flattens whitespace, neutralises HTML and
  escapes pipe characters so a value can never break the table.

:func:`render_capability_report` returns Markdown ending with a single trailing
newline. Malformed input raises ``ValueError``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_TITLE",
    "CAPABILITY_ORDER",
    "CapabilityRow",
    "sanitize_cell",
    "render_capability_report",
]

DEFAULT_TITLE = "Bittensor Subnet Capability Report"
MAX_NETUID = 65535

# Canonical 8-layer stack, bottom to top. Stored as plain data so this module
# needs no intra-package imports and can be used on its own.
CAPABILITY_ORDER: tuple[str, ...] = (
    "compute",
    "storage",
    "data",
    "training",
    "inference",
    "agents",
    "applications",
    "distribution",
)
_CAPABILITY_RANK = {capability: rank for rank, capability in enumerate(CAPABILITY_ORDER)}

# Any run of whitespace, including newlines, tabs and Unicode spaces.
_WHITESPACE = re.compile(r"\s+")
# C0, DEL and C1 control characters that would corrupt tables or terminals.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def sanitize_cell(value: object) -> str:
    """Return ``value`` as a single-line, table-safe Markdown cell string.

    The transformation is conservative:

    * control characters become spaces and runs of whitespace collapse to one
      space, with surrounding whitespace stripped;
    * backslashes are doubled before pipes are escaped, so a literal ``|``
      always reads as ``\\|`` and can never terminate a table column;
    * angle brackets are entity-escaped so raw HTML cannot be injected.

    ``None`` and blank text both become ``"-"`` so columns stay aligned. The
    function is idempotent for all text that contains no backslash, pipe or
    angle bracket; escaping those characters is deliberately not reversible
    by re-sanitising.
    """
    if value is None:
        return "-"
    text = _CONTROL.sub(" ", str(value))
    text = _WHITESPACE.sub(" ", text).strip()
    if not text:
        return "-"
    text = text.replace("\\", "\\\\")
    text = text.replace("|", "\\|")
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    return text


def _flat(value: object) -> str:
    """Flatten ``value`` to single-line text without Markdown escaping."""
    return _WHITESPACE.sub(" ", _CONTROL.sub(" ", str(value))).strip()


def _require_netuid(netuid: object) -> int:
    if isinstance(netuid, bool) or not isinstance(netuid, int):
        raise ValueError("netuid must be an integer")
    if not 0 <= netuid <= MAX_NETUID:
        raise ValueError(f"netuid must be in 0..{MAX_NETUID}")
    return netuid


def _label(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string")
    cleaned = _flat(value)
    if not cleaned:
        raise ValueError(f"{what} must be a non-empty string")
    return cleaned


def _labels(value: object, what: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise ValueError(f"{what} must be an iterable of strings")
    unique = {_label(item, what) for item in value}
    return tuple(sorted(unique))


@dataclass(frozen=True)
class CapabilityRow:
    """One subnet's entry in the capability index.

    ``capabilities`` and ``gaps`` may be passed as any iterable of strings; they
    are normalised to de-duplicated, sorted tuples on construction. ``name`` is
    optional and may be blank; ``maturity`` defaults to ``"unknown"``.
    """

    netuid: int
    name: str = ""
    capabilities: tuple[str, ...] = ()
    maturity: str = "unknown"
    gaps: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        _require_netuid(self.netuid)
        if not isinstance(self.name, str):
            raise ValueError("name must be a string")
        object.__setattr__(self, "name", _flat(self.name))
        object.__setattr__(self, "capabilities", _labels(self.capabilities, "capability"))
        object.__setattr__(self, "maturity", _label(self.maturity, "maturity"))
        object.__setattr__(self, "gaps", _labels(self.gaps, "gap"))

    @property
    def subnet_label(self) -> str:
        """``SN<netuid> <name>`` when a name is known, otherwise ``SN<netuid>``."""
        return f"SN{self.netuid} {self.name}" if self.name else f"SN{self.netuid}"


def _normalise_rows(rows: object) -> list[CapabilityRow]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Iterable):
        raise ValueError("rows must be an iterable of CapabilityRow")
    seen: dict[int, CapabilityRow] = {}
    for row in rows:
        if not isinstance(row, CapabilityRow):
            raise ValueError("each row must be a CapabilityRow")
        if row.netuid in seen:
            raise ValueError(f"duplicate row for SN{row.netuid}")
        seen[row.netuid] = row
    return [seen[netuid] for netuid in sorted(seen)]


def _section_key(capability: str) -> tuple[int, int, str]:
    """Known capabilities by stack rank; unknown ones afterwards, alphabetically."""
    rank = _CAPABILITY_RANK.get(capability)
    if rank is None:
        return (1, 0, capability)
    return (0, rank, capability)


def _section_heading(capability: str) -> str:
    """Heading text that cannot be mistaken for Markdown markup."""
    return sanitize_cell(capability).replace("`", "\\`")


def _table(header: tuple[str, ...], body: Iterable[tuple[str, ...]]) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines.extend("| " + " | ".join(cells) + " |" for cells in body)
    return lines


def _subnet_table(rows: list[CapabilityRow]) -> list[str]:
    return _table(
        ("Subnet", "Name", "Maturity", "Gaps"),
        (
            (
                f"SN{row.netuid}",
                sanitize_cell(row.name),
                sanitize_cell(row.maturity),
                sanitize_cell(", ".join(row.gaps)),
            )
            for row in rows
        ),
    )


def _summary(rows: list[CapabilityRow]) -> list[str]:
    with_gaps = sum(1 for row in rows if row.gaps)
    maturity_counts: dict[str, int] = {}
    for row in rows:
        maturity_counts[row.maturity] = maturity_counts.get(row.maturity, 0) + 1
    lines = [
        "## Summary",
        "",
        f"- {len(rows)} subnet{'s' if len(rows) != 1 else ''} indexed",
        f"- {with_gaps} with open gaps",
        "",
        "| Maturity | Subnets |",
        "| --- | ---: |",
    ]
    lines.extend(
        f"| {sanitize_cell(maturity)} | {maturity_counts[maturity]} |"
        for maturity in sorted(maturity_counts)
    )
    return lines


def render_capability_report(rows: Iterable[CapabilityRow], *, title: str = DEFAULT_TITLE) -> str:
    """Render ``rows`` as a deterministic Markdown capability report.

    The output opens with a level-1 heading built from ``title``, then a summary
    table, then one ``## Capability`` section per capability id in canonical
    stack order (unknown ids sorted alphabetically afterwards). Each section
    lists the subnets offering it by ascending ``netuid``. Rows with no
    capabilities are collected in a final ``## Uncategorised subnets`` section
    so nothing is silently dropped.

    Raises ``ValueError`` if ``title`` is blank, if any item is not a
    :class:`CapabilityRow`, or if two rows share a ``netuid``.
    """
    heading = _label(title, "title")
    ordered = _normalise_rows(rows)
    lines = [f"# {sanitize_cell(heading)}", ""]

    if not ordered:
        lines.append("_No subnets indexed._")
        return "\n".join(lines) + "\n"

    lines += _summary(ordered)

    by_capability: dict[str, list[CapabilityRow]] = {}
    uncategorised: list[CapabilityRow] = []
    for row in ordered:  # already ordered by netuid, so sections inherit the order
        if not row.capabilities:
            uncategorised.append(row)
        for capability in row.capabilities:
            by_capability.setdefault(capability, []).append(row)

    for capability in sorted(by_capability, key=_section_key):
        covered = by_capability[capability]
        lines += [
            "",
            f"## Capability: {_section_heading(capability)}",
            "",
            (
                f"_{len(covered)} subnet offers this capability._"
                if len(covered) == 1
                else f"_{len(covered)} subnets offer this capability._"
            ),
            "",
        ]
        lines += _subnet_table(covered)

    if uncategorised:
        lines += ["", "## Uncategorised subnets", ""]
        lines += _subnet_table(uncategorised)

    return "\n".join(lines) + "\n"
