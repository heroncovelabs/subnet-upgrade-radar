"""Validate subnet category tags against a controlled taxonomy (stdlib only).

The taxonomy is fixed by the caller and has this shape::

    {
        "categories": {              # every allowed tag -> its parent tag (or None)
            "ai": None,
            "ai/inference": "ai",
            "ai/inference/llm": "ai/inference",
            "storage": None,
        },
        "deprecated": {              # retired tag -> replacement tag (or None)
            "llm": "ai/inference/llm",
            "misc": None,
        },
    }

Each entry is ``{"netuid": <int>, "categories": [<tag>, ...]}``. A child tag may only
be used together with its parent tag, so a subnet tagged ``ai/inference`` must also be
tagged ``ai``. Validation collects every problem instead of stopping at the first one;
problems are ordered by entry position, then tag, then code, so output is deterministic.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

INVALID_ENTRY = "invalid_entry"
INVALID_TAG = "invalid_tag"
UNKNOWN_CATEGORY = "unknown_category"
DEPRECATED_CATEGORY = "deprecated_category"
DUPLICATE_CATEGORY = "duplicate_category"
MISSING_PARENT = "missing_parent"


@dataclass(frozen=True)
class CategoryProblem:
    """One taxonomy violation found in the entry at position ``index``."""

    index: int
    netuid: int | None
    category: str
    code: str
    detail: str

    def render(self) -> str:
        subnet = f"netuid {self.netuid}" if self.netuid is not None else f"entry #{self.index}"
        return f"{subnet}: [{self.code}] {self.detail}"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_taxonomy(taxonomy: Mapping[str, Any]) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """Return ``(categories, deprecated)`` or raise ``ValueError`` if inconsistent."""
    if not isinstance(taxonomy, Mapping):
        raise ValueError("taxonomy must be a mapping")
    categories = taxonomy.get("categories", {})
    deprecated = taxonomy.get("deprecated", {})
    if not isinstance(categories, Mapping) or not isinstance(deprecated, Mapping):
        raise ValueError("taxonomy 'categories' and 'deprecated' must be mappings")

    errors: list[str] = []
    for tag, parent in sorted(categories.items(), key=lambda item: str(item[0])):
        if parent is not None and parent not in categories:
            errors.append(f"category {tag!r} has unknown parent {parent!r}")
    for tag in sorted(categories, key=str):
        seen = {tag}
        parent = categories[tag]
        while parent in categories:
            if parent in seen:
                errors.append(f"category {tag!r} is part of a parent cycle")
                break
            seen.add(parent)
            parent = categories[parent]
    for tag, replacement in sorted(deprecated.items(), key=lambda item: str(item[0])):
        if tag in categories:
            errors.append(f"deprecated tag {tag!r} is also an allowed category")
        if replacement is not None and replacement not in categories:
            errors.append(f"deprecated tag {tag!r} has unknown replacement {replacement!r}")
    if errors:
        raise ValueError("invalid taxonomy: " + "; ".join(errors))
    return dict(categories), dict(deprecated)


def _check_entry(
    index: int,
    entry: Any,
    categories: Mapping[str, str | None],
    deprecated: Mapping[str, str | None],
) -> list[CategoryProblem]:
    if not isinstance(entry, Mapping):
        return [CategoryProblem(index, None, "", INVALID_ENTRY, "entry must be a mapping")]
    netuid = entry.get("netuid")
    if not _is_int(netuid) or netuid < 0:
        return [CategoryProblem(index, None, "", INVALID_ENTRY, "netuid must be a non-negative integer")]
    tags = entry.get("categories")
    if not isinstance(tags, (list, tuple)):
        return [CategoryProblem(index, netuid, "", INVALID_ENTRY, "categories must be a list of tags")]

    problems: list[CategoryProblem] = []
    seen: set[str] = set()
    for tag in tags:
        if not isinstance(tag, str) or not tag.strip():
            problems.append(
                CategoryProblem(index, netuid, "", INVALID_TAG, f"tag {tag!r} must be a non-empty string")
            )
            continue
        if tag in seen:
            problems.append(
                CategoryProblem(index, netuid, tag, DUPLICATE_CATEGORY, f"category {tag!r} is listed more than once")
            )
            continue
        seen.add(tag)
        if tag in deprecated:
            replacement = deprecated[tag]
            hint = f"; use {replacement!r} instead" if replacement is not None else ""
            problems.append(
                CategoryProblem(index, netuid, tag, DEPRECATED_CATEGORY, f"category {tag!r} is deprecated{hint}")
            )
        elif tag not in categories:
            problems.append(
                CategoryProblem(index, netuid, tag, UNKNOWN_CATEGORY, f"category {tag!r} is not in the taxonomy")
            )
    for tag in sorted(seen & categories.keys()):
        parent = categories[tag]
        if parent is not None and parent not in seen:
            problems.append(
                CategoryProblem(
                    index, netuid, tag, MISSING_PARENT, f"category {tag!r} requires parent category {parent!r}"
                )
            )
    return problems


def validate_subnet_categories(
    entries: Iterable[Any], *, taxonomy: Mapping[str, Any]
) -> list[CategoryProblem]:
    """Return every taxonomy problem in ``entries``, sorted deterministically.

    Raises ``ValueError`` if the taxonomy itself is inconsistent (unknown parent,
    parent cycle, or a deprecated tag that is still allowed or has an unknown replacement).
    """
    categories, deprecated = _check_taxonomy(taxonomy)
    problems: list[CategoryProblem] = []
    for index, entry in enumerate(entries):
        problems.extend(_check_entry(index, entry, categories, deprecated))
    return sorted(problems, key=lambda problem: (problem.index, problem.category, problem.code, problem.detail))


def render_category_problems(problems: Iterable[CategoryProblem]) -> str:
    """Render problems as one line each, or a single all-clear line when there are none."""
    lines = [problem.render() for problem in problems]
    return "\n".join(lines) if lines else "No category problems found."
