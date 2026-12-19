"""Subnet upgrade readiness matrix built from capability, maturity and gap facts.

Each :class:`ReadinessRow` describes one subnet with three independent,
directly recorded facts:

* its *capabilities* -- the capability ids it offers on the stack;
* its *maturity* -- a short label such as ``"live"``, ``"beta"`` or ``"idea"``;
* its *gaps* -- the structural gaps that remain open.

:func:`build_subnet_readiness_matrix` folds those facts into one deterministic
report whose cells are classified as ``ready``, ``provisional`` or ``blocked``.
The rule is pure and mechanical so the same facts always yield the same cell::

    empty        the capability column is not offered by the subnet (no cell);
    blocked      the capability is offered and at least one open gap remains,
                 whatever the maturity label;
    ready        the capability is offered, no gap remains, and the maturity is
                 production-grade (one of :data:`READY_MATURITIES`);
    provisional  the capability is offered, no gap remains, and the maturity
                 is any other label.

An empty cell is never reported as ready, and a recorded gap blocks every
capability its subnet offers.

The report is deliberately pure and deterministic:

* only the standard library is used;
* the clock is never read, so repeated builds are byte-identical;
* callers may optionally supply the ordered capability list; otherwise
  capabilities are listed in ascending lexical order;
* subnets are ordered by ascending ``netuid`` and cells within a row follow the
  capability order, so neither depends on input ordering;
* every value that reaches a Markdown table cell passes through
  :func:`sanitize_cell`, which flattens whitespace, neutralises HTML and
  escapes pipe characters so a value can never break the table.

Malformed input raises ``ValueError``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CELL_READY",
    "CELL_PROVISIONAL",
    "CELL_BLOCKED",
    "CELL_EMPTY",
    "CELLS",
    "CLASSIFICATIONS",
    "READY_MATURITIES",
    "MAX_NETUID",
    "DEFAULT_TITLE",
    "ReadinessRow",
    "build_subnet_readiness_matrix",
    "readiness_cell",
    "render_readiness_matrix_markdown",
    "sanitize_cell",
]

CELL_READY = "ready"
CELL_PROVISIONAL = "provisional"
CELL_BLOCKED = "blocked"
#: Classification of a cell whose subnet or capability was not recorded.
CELL_EMPTY = ""
CELLS: tuple[str, ...] = (CELL_READY, CELL_PROVISIONAL, CELL_BLOCKED, CELL_EMPTY)

#: Maturity labels that, with a capability and no open gap, make a cell ready.
READY_MATURITIES: tuple[str, ...] = ("production", "live", "stable")
_READY_MATURITIES = frozenset(READY_MATURITIES)
#: Every classification a non-empty cell can take, worst first.
CLASSIFICATIONS: tuple[str, ...] = (CELL_READY, CELL_PROVISIONAL, CELL_BLOCKED)

MAX_NETUID = 65535
DEFAULT_TITLE = "Bittensor Subnet Upgrade Readiness Matrix"

# Any run of whitespace, including newlines, tabs and Unicode spaces.
_WHITESPACE = re.compile(r"\s+")
# C0, DEL and C1 control characters that would corrupt tables or terminals.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")

# Internal ranking used only to order the overall verdict worst first.
_SEVERITY = {CELL_READY: 0, CELL_PROVISIONAL: 1, CELL_BLOCKED: 2}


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
class ReadinessRow:
    """One subnet's entry in the readiness matrix.

    ``capabilities`` and ``gaps`` may be passed as any iterable of strings; they
    are normalised to de-duplicated, sorted tuples on construction. ``name`` is
    optional and may be blank; an empty ``maturity`` is recorded as
    ``"unknown"``.
    """

    netuid: int
    name: str = ""
    capabilities: tuple[str, ...] = ()
    maturity: str = "unknown"
    gaps: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_netuid(self.netuid)
        if not isinstance(self.name, str):
            raise ValueError("name must be a string")
        object.__setattr__(self, "name", _flat(self.name))
        maturity = _flat(self.maturity) if isinstance(self.maturity, str) else self.maturity
        object.__setattr__(
            self, "maturity", _label(maturity if maturity != "" else "unknown", "maturity")
        )
        object.__setattr__(self, "capabilities", _labels(self.capabilities, "capability"))
        object.__setattr__(self, "gaps", _labels(self.gaps, "gap"))

    @property
    def subnet_label(self) -> str:
        """``SN<netuid> <name>`` when a name is known, otherwise ``SN<netuid>``."""
        return f"SN{self.netuid} {self.name}" if self.name else f"SN{self.netuid}"

    def cell(self, capability: str) -> str:
        """Classify this subnet's cell for ``capability``.

        Returns ``CELL_EMPTY`` when the subnet does not offer ``capability``;
        otherwise the shared classification rule applies (see module docs).
        """
        return readiness_cell(self, capability)


def readiness_cell(row: ReadinessRow, capability: str) -> str:
    """Return the classification of ``row``'s cell for ``capability``.

    ``capability`` is matched exactly after flattening whitespace. Unknown
    capability ids simply yield ``CELL_EMPTY``. Raises ``ValueError`` for a
    non-:class:`ReadinessRow` row or a blank capability.
    """
    if not isinstance(row, ReadinessRow):
        raise ValueError("row must be a ReadinessRow")
    label = _label(capability, "capability")
    if label not in row.capabilities:
        return CELL_EMPTY
    if row.gaps:
        return CELL_BLOCKED
    if row.maturity.lower() in _READY_MATURITIES:
        return CELL_READY
    return CELL_PROVISIONAL


def _ordered_rows(rows: object) -> list[ReadinessRow]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Iterable):
        raise ValueError("rows must be an iterable of ReadinessRow")
    seen: dict[int, ReadinessRow] = {}
    for row in rows:
        if not isinstance(row, ReadinessRow):
            raise ValueError("each row must be a ReadinessRow")
        if row.netuid in seen:
            raise ValueError(f"duplicate row for SN{row.netuid}")
        seen[row.netuid] = row
    return [seen[netuid] for netuid in sorted(seen)]


def _ordered_capabilities(
    rows: list[ReadinessRow], capabilities: object | None
) -> list[str]:
    if capabilities is None:
        collected: set[str] = set()
        for row in rows:
            collected.update(row.capabilities)
        return sorted(collected)
    if isinstance(capabilities, (str, bytes)) or not isinstance(capabilities, Iterable):
        raise ValueError("capabilities must be an iterable of strings")
    ordered: list[str] = []
    seen: set[str] = set()
    for item in capabilities:
        label = _label(item, "capability")
        if label not in seen:
            seen.add(label)
            ordered.append(label)
    return ordered


def _format_fraction(part: int, whole: int) -> str:
    """``part/whole`` as an exact percentage with one decimal, e.g. ``66.7%``."""
    if whole == 0:
        return "n/a"
    tenths = (part * 1000 + whole // 2) // whole
    whole_percent, decimal = divmod(tenths, 10)
    return f"{whole_percent}.{decimal}%"


def _overall(cells: Iterable[str]) -> str:
    """Worst classification across ``cells``, or ``-`` when every cell is empty."""
    worst: str | None = None
    for cell in cells:
        if cell == CELL_EMPTY:
            continue
        if worst is None or _SEVERITY[cell] > _SEVERITY[worst]:
            worst = cell
    return worst if worst is not None else "-"


def build_subnet_readiness_matrix(
    rows: Iterable[ReadinessRow],
    *,
    capabilities: Iterable[str] | None = None,
    title: str = DEFAULT_TITLE,
) -> str:
    """Build the upgrade readiness matrix for ``rows`` as deterministic Markdown.

    The output opens with a level-1 heading built from ``title``, followed by a
    summary (subnet count, per-classification cell counts and an overall
    verdict) and a single ``| Subnet | Name | Maturity | Gaps | ... | Overall |``
    table with one column per capability plus the overall row verdict.

    ``capabilities`` optionally fixes the capability columns; omitted or
    ``None``, the columns are every capability named by the rows in ascending
    lexical order. Capabilities are never invented: asking for a capability no
    row offers yields an empty column, and a row with no capabilities still
    appears with its overall verdict.

    Raises ``ValueError`` if ``title`` is blank, if any item is not a
    :class:`ReadinessRow`, if two rows share a ``netuid``, if ``capabilities``
    is not an iterable of non-blank strings, or if no capability columns exist
    (an empty row list without ``capabilities``).
    """
    heading = _label(title, "title")
    ordered = _ordered_rows(rows)
    columns = _ordered_capabilities(ordered, capabilities)
    if not columns:
        raise ValueError("cannot build a readiness matrix without capability columns")

    lines = [f"# {sanitize_cell(heading)}", ""]

    cell_counts = {CELL_READY: 0, CELL_PROVISIONAL: 0, CELL_BLOCKED: 0, CELL_EMPTY: 0}
    table_body: list[tuple[str, ...]] = []
    row_verdicts: list[str] = []
    for row in ordered:
        verdicts = [readiness_cell(row, capability) for capability in columns]
        cell_counts[CELL_EMPTY] += verdicts.count(CELL_EMPTY)
        overall = _overall(verdicts)
        if overall in _SEVERITY:
            row_verdicts.append(overall)
        for cell in verdicts:
            if cell != CELL_EMPTY:
                cell_counts[cell] += 1
        table_body.append(
            (
                f"SN{row.netuid}",
                sanitize_cell(row.name),
                sanitize_cell(row.maturity),
                sanitize_cell(", ".join(row.gaps)),
                *(sanitize_cell(cell) for cell in verdicts),
                sanitize_cell(overall),
            )
        )

    populated = sum(cell_counts[cell] for cell in CLASSIFICATIONS)
    subnet_word = "subnet" if len(ordered) == 1 else "subnets"
    cell_word = "cell" if populated == 1 else "cells"
    lines += [
        "## Summary",
        "",
        f"- {len(ordered)} {subnet_word} across {len(columns)} "
        f"capabilit{'y' if len(columns) == 1 else 'ies'} ({populated} {cell_word})",
        f"- {cell_counts[CELL_READY]} {CELL_READY}",
        f"- {cell_counts[CELL_PROVISIONAL]} {CELL_PROVISIONAL}",
        f"- {cell_counts[CELL_BLOCKED]} {CELL_BLOCKED}",
        f"- {cell_counts[CELL_EMPTY]} empty",
        f"- Overall: {sanitize_cell(_overall(row_verdicts))}",
        f"- Ready share: {_format_fraction(cell_counts[CELL_READY], populated)}",
        "",
    ]

    header = ("Subnet", "Name", "Maturity", "Gaps", *(sanitize_cell(c) for c in columns), "Overall")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    lines.extend("| " + " | ".join(cells) + " |" for cells in table_body)
    return "\n".join(lines) + "\n"


def render_readiness_matrix_markdown(
    rows: Iterable[ReadinessRow],
    *,
    capabilities: Iterable[str] | None = None,
    title: str = DEFAULT_TITLE,
) -> str:
    """Alias of :func:`build_subnet_readiness_matrix` for callers that render."""
    return build_subnet_readiness_matrix(rows, capabilities=capabilities, title=title)
