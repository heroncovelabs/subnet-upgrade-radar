"""Neutral, verifiable Capability Map benchmark scoreboard (stdlib + Decimal only).

A :class:`ScoreboardRow` captures one observed benchmark subject on one
capability track::

    ScoreboardRow(
        track="coding-patch",
        subject="subnet-18",
        attempts=50,
        accepted=40,
        median_latency_ms=Decimal("850.5"),
        total_cost_usd=Decimal("120.00"),
    )

:func:`build_scoreboard` validates the rows, derives each row's pass rate,
median latency and Cost per Accepted Outcome (CPAO = total cost / independently
accepted outcomes, ``None`` when nothing was accepted), and orders the board by
track (first-seen order) then by ranking keys: highest pass rate, lowest CPAO,
lowest median latency and subject name. Rows with fewer than ``min_attempts``
trials are listed after the ranked rows and labelled unranked.

:func:`render_scoreboard_md` renders the board as a deterministic GitHub-style
Markdown document with one table per capability track. Every cell is escaped
so it cannot inject table structure, HTML or Markdown links. Subject labels
must already be neutral: anything that looks like a model brand name (GPT-4o,
Claude, Llama, Gemini and friends), a social handle (``@someone``), an
honourific name (``Dr Jane``) or an e-mail address is rejected at construction
time, and the rendered document is re-checked before it is returned. The
document never reads the clock or any environment data, so repeated renders are
byte-identical.

Displayed ratios are exact when the quotient terminates in base 10. A
repeating quotient (for example 1/3) is shown as :data:`NON_TERMINATING_TEXT`
unless ``max_fraction_digits`` is given to :func:`build_scoreboard`, in which
case it is rounded half-up to at most that many decimal places.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

__all__ = [
    "BANNED_BRAND_TERMS",
    "DEFAULT_MIN_ATTEMPTS",
    "NON_TERMINATING_TEXT",
    "SCOREBOARD_TITLE",
    "TOTAL_LABEL",
    "Scoreboard",
    "ScoreboardRow",
    "build_scoreboard",
    "render_scoreboard_md",
]

SCOREBOARD_TITLE = "Bittensor Capability Map benchmark scoreboard"
TOTAL_LABEL = "total"
DEFAULT_MIN_ATTEMPTS = 1
NON_TERMINATING_TEXT = "non-terminating"
EMPTY_BOARD_LINE = "No benchmark rows."
NA_TEXT = "n/a"
TOTAL_RANK_TEXT = "-"
QA_NOTE = (
    "Independently verifiable runs only. Pass rate = accepted / attempts; "
    "CPAO = total cost / accepted outcomes; n/a = undefined; "
    f"{NON_TERMINATING_TEXT} = repeating fraction left unrounded."
)

_HEADER = (
    "Rank",
    "Track",
    "Subject",
    "Attempts",
    "Accepted",
    "Pass rate",
    "Median latency (ms)",
    "Total cost (USD)",
    "CPAO (USD)",
)
_ALIGN = ("---:", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:")

# Substrings that identify a proprietary model family. A subject label that
# contains any of them (case-insensitive) is rejected.
BANNED_BRAND_TERMS: tuple[str, ...] = (
    "openai",
    "chatgpt",
    "gpt-",
    "gpt4",
    "gpt5",
    "claude",
    "anthropic",
    "gemini",
    "gemma",
    "llama",
    "mistral",
    "mixtral",
    "deepseek",
    "qwen",
    "grok",
    "copilot",
    "perplexity",
)

_SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_HANDLE = re.compile(r"(?<![\w.])@\w+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PERSONAL_TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Mx|Dr|Prof)\.?\s+[A-Z][\w'-]+", re.IGNORECASE)
_MD_SPECIALS = "\\`*_[]<>#|"
# Ratios whose exact decimal expansion has more than this many digits are
# treated as repeating fractions: they are printed as NON_TERMINATING_TEXT
# unless a caller opts into rounding with max_fraction_digits.
_MAX_EXACT_DIGITS = 10
_MIN_FRACTION_DIGITS = 1
_MAX_COUNT = 10**18


def _text(value: Any, name: str) -> str:
    """Return ``value`` stripped if it is a non-blank string, else raise ``ValueError``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _slug(value: Any, name: str) -> str:
    """Return ``value`` as a lowercase slug or raise ``ValueError``."""
    slug = _text(value, name).lower()
    if not _SLUG.match(slug):
        raise ValueError(f"{name} must be a lowercase slug (letters, digits, '.', '_' or '-')")
    return slug


def _decimal(value: Any, name: str) -> Decimal:
    """Return ``value`` as a finite, non-negative ``Decimal`` or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid number") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite")
    if amount < 0:
        raise ValueError(f"{name} must be non-negative")
    return amount


def _int(value: Any, name: str, minimum: int) -> int:
    """Return ``value`` if it is an ``int`` >= ``minimum``, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= _MAX_COUNT:
        raise ValueError(f"{name} must be an integer between {minimum} and {_MAX_COUNT}")
    return value


def _plain(value: Decimal) -> str:
    """Render a ``Decimal`` in plain (non-exponent) notation."""
    return format(value, "f")


def _trim(value: Decimal) -> str:
    """Render ``value`` in plain notation without trailing fractional zeros."""
    text = _plain(value.normalize())
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _money(value: Decimal) -> str:
    """Render ``value`` rounded half-up to cents, never as ``-0.00``."""
    quantised = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if quantised == 0:
        quantised = Decimal("0.00")
    return format(quantised, "f")


def _money_rounded(value: Decimal, digits: int) -> str:
    """Render a non-terminating currency ratio rounded to ``digits`` decimals."""
    quantised = value.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    if quantised == 0:
        quantised = Decimal(0).quantize(Decimal(1).scaleb(-digits))
    return format(quantised, "f")


def _is_exact(value: Decimal) -> bool:
    """True when ``value`` terminates in base 10 and is short enough to print in full."""
    if value == 0:
        return True
    exponent = value.normalize().as_tuple().exponent
    if not isinstance(exponent, int) or exponent >= 0:
        return True
    return -exponent <= _MAX_EXACT_DIGITS


def _rounded(value: Decimal, digits: int) -> Decimal:
    """Round ``value`` half-up to at most ``digits`` decimal places."""
    quantised = value.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return quantised.normalize() if quantised != 0 else Decimal(0)


def _ratio_text(value: Decimal | None, digits: int | None, *, percent: bool) -> str:
    """Render a ratio: ``None`` -> n/a; repeating values honour ``digits``.

    ``percent=True`` multiplies the ratio by 100 and appends ``%``;
    ``percent=False`` renders a currency amount rounded half-up to cents.
    Ratios whose exact decimal has more than :data:`_MAX_EXACT_DIGITS`
    fractional digits are rendered as :data:`NON_TERMINATING_TEXT` unless
    ``digits`` requests rounding.
    """
    if value is None:
        return NA_TEXT
    if percent:
        value = value * Decimal(100)
    if _is_exact(value):
        return _trim(value) + "%" if percent else _money(value)
    if digits is None:
        return NON_TERMINATING_TEXT
    rounded = _rounded(value, digits)
    if percent:
        return _trim(rounded) + "%"
    return _money_rounded(value, digits)


def _md_cell(text: str) -> str:
    """Escape Markdown-significant characters so ``text`` stays a single table cell.

    Backslashes are escaped first so an existing escape cannot neutralise the
    characters after it; runs of whitespace collapse to single spaces so a
    cell cannot break the table row.
    """
    flat = " ".join(text.split())
    escaped = []
    for char in flat:
        if char in _MD_SPECIALS:
            escaped.append("\\")
        escaped.append(char)
    return "".join(escaped)


def _find_personal_identifier(text: str) -> str | None:
    if _EMAIL.search(text):
        return "an e-mail address"
    if _HANDLE.search(text):
        return "a social handle"
    if _PERSONAL_TITLE.search(text):
        return "a personal name"
    return None


def _neutral_label(value: Any, name: str) -> str:
    """Return a stripped display label, rejecting model brands and personal identifiers."""
    label = _text(value, name)
    folded = label.casefold()
    for term in BANNED_BRAND_TERMS:
        if term in folded:
            raise ValueError(f"{name} must not contain model brand term {term!r}")
    leak = _find_personal_identifier(label)
    if leak is not None:
        raise ValueError(f"{name} must not contain {leak}")
    return label


@dataclass(frozen=True)
class ScoreboardRow:
    """One benchmark subject's observed results on one capability track.

    ``accepted`` counts independently accepted outcomes and may not exceed
    ``attempts``; a zero-attempt row records a subject that was listed but
    never measured. ``track`` and slug-like ``subject`` values are stripped and
    lowercased. Invalid field values raise ``ValueError``.
    """

    track: str
    subject: str
    attempts: int
    accepted: int
    median_latency_ms: Decimal
    total_cost_usd: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "track", _slug(self.track, "track"))
        subject = _neutral_label(self.subject, "subject")
        if _SLUG.match(subject) and subject == subject.lower():
            subject = subject.lower()
        object.__setattr__(self, "subject", subject)
        _int(self.attempts, "attempts", 0)
        _int(self.accepted, "accepted", 0)
        if self.accepted > self.attempts:
            raise ValueError("accepted must not exceed attempts")
        object.__setattr__(
            self, "median_latency_ms", _decimal(self.median_latency_ms, "median_latency_ms")
        )
        object.__setattr__(self, "total_cost_usd", _decimal(self.total_cost_usd, "total_cost_usd"))

    @property
    def pass_rate(self) -> Decimal | None:
        """Accepted outcomes divided by attempts, or ``None`` when nothing was attempted."""
        if self.attempts == 0:
            return None
        return Decimal(self.accepted) / Decimal(self.attempts)

    @property
    def cost_per_accepted_outcome(self) -> Decimal | None:
        """Total cost divided by accepted outcomes, or ``None`` when nothing was accepted."""
        if self.accepted == 0:
            return None
        return self.total_cost_usd / Decimal(self.accepted)

    @property
    def rankable(self) -> bool:
        """True when the row was measured (``attempts`` > 0)."""
        return self.attempts > 0

    @property
    def is_total(self) -> bool:
        """True for the synthetic per-track total rows produced by :func:`build_scoreboard`."""
        return self.subject == TOTAL_LABEL


@dataclass(frozen=True)
class Scoreboard:
    """Ranked rows grouped by track, plus per-track totals.

    ``rows`` holds the real rows in ranked order and ``tracks`` is in first-seen
    order. :meth:`entries` returns every row with each track's total row placed
    after its real rows. For total rows ``median_latency_ms`` is the slowest
    measured row's latency (percentiles do not aggregate) and only attempts,
    accepted, pass rate and CPAO are meaningful. ``max_fraction_digits`` bounds
    the decimals shown for repeating fractions in the Markdown rendering.
    """

    rows: tuple[ScoreboardRow, ...] = ()
    tracks: tuple[str, ...] = ()
    totals: tuple[ScoreboardRow, ...] = ()
    min_attempts: int = DEFAULT_MIN_ATTEMPTS
    max_fraction_digits: int | None = None

    @property
    def total_rows(self) -> int:
        return len(self.rows)

    @property
    def total_tracks(self) -> int:
        return len(self.tracks)

    @property
    def total_attempts(self) -> int:
        return sum(row.attempts for row in self.rows)

    @property
    def total_accepted(self) -> int:
        return sum(row.accepted for row in self.rows)

    @property
    def total_cost_usd(self) -> Decimal:
        return sum((row.total_cost_usd for row in self.rows), Decimal(0))

    @property
    def overall_pass_rate(self) -> Decimal | None:
        if self.total_attempts == 0:
            return None
        return Decimal(self.total_accepted) / Decimal(self.total_attempts)

    @property
    def overall_cpao(self) -> Decimal | None:
        if self.total_accepted == 0:
            return None
        return self.total_cost_usd / Decimal(self.total_accepted)

    def rows_for(self, track: str) -> tuple[ScoreboardRow, ...]:
        """Return the real rows of ``track`` in ranked order."""
        key = _text(track, "track").lower()
        return tuple(row for row in self.rows if row.track == key)

    def is_ranked(self, row: ScoreboardRow) -> bool:
        """True when ``row`` meets the board's ``min_attempts`` threshold."""
        return row.attempts >= self.min_attempts

    def total_for(self, track: str) -> ScoreboardRow:
        """Return the synthetic total row of ``track``; raise ``KeyError`` if unknown."""
        key = _text(track, "track").lower()
        for total in self.totals:
            if total.track == key:
                return total
        raise KeyError(track)

    def entries(self) -> tuple[ScoreboardRow, ...]:
        """Return every row, with each track's total row placed after its real rows."""
        out: list[ScoreboardRow] = []
        for track in self.tracks:
            out.extend(self.rows_for(track))
            out.append(self.total_for(track))
        return tuple(out)


def _sort_key(row: ScoreboardRow) -> tuple:
    """Order rows within a track: pass rate desc, CPAO asc, latency asc, subject asc."""
    pass_rate = row.pass_rate
    cpao = row.cost_per_accepted_outcome
    return (
        0 if pass_rate is not None else 1,
        -(pass_rate if pass_rate is not None else Decimal(0)),
        0 if cpao is not None else 1,
        cpao if cpao is not None else Decimal(0),
        row.median_latency_ms,
        row.subject,
    )


def _total_row(track: str, rows: list[ScoreboardRow]) -> ScoreboardRow:
    """Build the synthetic total row for one track."""
    measured = [row.median_latency_ms for row in rows if row.attempts >= 1]
    latency = max(measured) if measured else Decimal(0)
    return ScoreboardRow(
        track=track,
        subject=TOTAL_LABEL,
        attempts=sum(row.attempts for row in rows),
        accepted=sum(row.accepted for row in rows),
        median_latency_ms=latency,
        total_cost_usd=sum((row.total_cost_usd for row in rows), Decimal(0)),
    )


def build_scoreboard(
    rows: Iterable[ScoreboardRow],
    *,
    min_attempts: int = DEFAULT_MIN_ATTEMPTS,
    max_fraction_digits: int | None = None,
) -> Scoreboard:
    """Validate ``rows`` and return the ranked :class:`Scoreboard`.

    Raises ``ValueError`` on non-``ScoreboardRow`` items, duplicate
    ``(track, subject)`` pairs, a row with the reserved subject ``"total"``,
    ``min_attempts`` < 1, or ``max_fraction_digits`` < 1. Tracks keep
    first-seen order; within a track, measured rows are ordered by the ranking
    keys and rows with fewer than ``min_attempts`` trials are appended last,
    sorted by subject.
    """
    threshold = _int(min_attempts, "min_attempts", 1)
    if max_fraction_digits is not None:
        max_fraction_digits = _int(max_fraction_digits, "max_fraction_digits", _MIN_FRACTION_DIGITS)
    collected: list[ScoreboardRow] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, ScoreboardRow):
            raise ValueError(f"expected ScoreboardRow, got {type(row).__name__}")
        if row.subject == TOTAL_LABEL:
            raise ValueError("subject 'total' is reserved for track totals")
        key = (row.track, row.subject)
        if key in seen:
            raise ValueError(f"duplicate row for track {row.track!r} and subject {row.subject!r}")
        seen.add(key)
        collected.append(row)
    if not collected:
        return Scoreboard(
            totals=(),
            tracks=(),
            rows=(),
            min_attempts=threshold,
            max_fraction_digits=max_fraction_digits,
        )

    track_order = list(dict.fromkeys(row.track for row in collected))
    ranked: list[ScoreboardRow] = []
    totals: list[ScoreboardRow] = []
    for track in track_order:
        in_track = [row for row in collected if row.track == track]
        active = sorted((row for row in in_track if row.attempts >= threshold), key=_sort_key)
        excluded = sorted(
            (row for row in in_track if row.attempts < threshold), key=lambda r: r.subject
        )
        ranked.extend(active)
        ranked.extend(excluded)
        totals.append(_total_row(track, in_track))
    return Scoreboard(
        rows=tuple(ranked),
        tracks=tuple(track_order),
        totals=tuple(totals),
        min_attempts=threshold,
        max_fraction_digits=max_fraction_digits,
    )


def _row_cells(rank: str, row: ScoreboardRow, digits: int | None) -> tuple[str, ...]:
    """Return the nine table cells for ``row``."""
    cpao = row.cost_per_accepted_outcome
    latency = "-" if (row.is_total and row.attempts == 0) else _trim(row.median_latency_ms)
    return (
        rank,
        _md_cell(row.track),
        _md_cell(row.subject),
        str(row.attempts),
        str(row.accepted),
        _ratio_text(row.pass_rate, digits, percent=True),
        latency,
        _money(row.total_cost_usd),
        _ratio_text(cpao, digits, percent=False),
    )


def _table_row(cells: tuple[str, ...]) -> str:
    return "| " + " | ".join(cells) + " |"


def _header_lines() -> list[str]:
    return [_table_row(_HEADER), "| " + " | ".join(_ALIGN) + " |"]


def _rank_labels(board: Scoreboard) -> dict[tuple[str, str], str]:
    """Map ``(track, subject)`` to the rank cell shown in the table."""
    labels: dict[tuple[str, str], str] = {}
    for track in board.tracks:
        position = 0
        for row in board.rows_for(track):
            if row.attempts < board.min_attempts:
                if row.attempts == 0:
                    labels[(track, row.subject)] = "unranked (no attempts)"
                else:
                    labels[(track, row.subject)] = f"unranked (<{board.min_attempts} attempts)"
                continue
            position += 1
            labels[(track, row.subject)] = str(position)
        labels[(track, TOTAL_LABEL)] = TOTAL_RANK_TEXT
    return labels


def _summary_line(board: Scoreboard) -> str:
    digits = board.max_fraction_digits
    return (
        f"**Tracks:** {board.total_tracks} | **Rows:** {board.total_rows} | "
        f"**Attempts:** {board.total_attempts} | **Accepted:** {board.total_accepted} | "
        f"**Pass rate:** {_ratio_text(board.overall_pass_rate, digits, percent=True)} | "
        f"**CPAO:** {_ratio_text(board.overall_cpao, digits, percent=False)}"
    )


def render_scoreboard_md(board: Scoreboard) -> str:
    """Render ``board`` as deterministic Markdown ending with a newline.

    Raises ``ValueError`` if ``board`` is not a :class:`Scoreboard` or if the
    rendered document would contain a model brand term or personal identifier.
    """
    if not isinstance(board, Scoreboard):
        raise ValueError(f"expected Scoreboard, got {type(board).__name__}")
    digits = board.max_fraction_digits
    labels = _rank_labels(board)
    lines = [f"# {SCOREBOARD_TITLE}", "", _summary_line(board), ""]
    if not board.tracks:
        lines.extend(_header_lines())
        lines.extend(["", EMPTY_BOARD_LINE, "", QA_NOTE, ""])
        document = "\n".join(lines)
        _assert_neutral(document)
        return document
    for track in board.tracks:
        total = board.total_for(track)
        lines.extend(
            [
                f"## {_md_cell(track)}",
                "",
                f"Attempts: {total.attempts} | Accepted: {total.accepted} | "
                f"Pass rate: {_ratio_text(total.pass_rate, digits, percent=True)} | "
                f"CPAO: {_ratio_text(total.cost_per_accepted_outcome, digits, percent=False)}",
                "",
            ]
        )
        lines.extend(_header_lines())
        for row in board.rows_for(track):
            lines.append(_table_row(_row_cells(labels[(row.track, row.subject)], row, digits)))
        lines.append(_table_row(_row_cells(labels[(row.track, TOTAL_LABEL)], total, digits)))
        lines.append("")
    note = QA_NOTE
    if digits is not None:
        note = note.replace(
            f"{NON_TERMINATING_TEXT} = repeating fraction left unrounded",
            f"repeating fractions rounded half-up to at most {digits} decimal places",
        )
    lines.extend([note, ""])
    document = "\n".join(lines)
    _assert_neutral(document)
    return document


def _assert_neutral(document: str) -> None:
    folded = document.casefold()
    for term in BANNED_BRAND_TERMS:
        if term in folded:
            raise ValueError(f"rendered scoreboard would leak model brand term {term!r}")
    leak = _find_personal_identifier(document)
    if leak is not None:
        raise ValueError(f"rendered scoreboard would leak {leak}")
