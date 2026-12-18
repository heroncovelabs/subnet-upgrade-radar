"""Deduplicated GitHub Issues for breaking Finney runtime upgrades (stdlib only).

An upgrade event is a mapping with optional ``network`` (default ``finney``),
``from_spec_version``, ``to_spec_version`` and ``changes``. Each change is a
:class:`~subnet_upgrade_radar.diff.MetadataChange` or a mapping with the same
fields. Only ``breaking`` changes are reported.

:func:`sync_advisory_issue` keeps exactly one issue per advisory:

* the issue body carries a hidden marker with a **dedupe key**
  (network + target spec version) and a **fingerprint** of its content;
* existing issues (open or closed) carrying the same dedupe key are found
  through the paginated issues API, so re-runs never open duplicates;
* an issue is created when none exists, updated when the fingerprint
  differs and left alone otherwise; events without breaking changes are
  skipped without any HTTP traffic.

Runs are **dry-run by default**: issues are listed (read-only) but nothing is
created or edited. HTTP is injectable via ``transport`` so the module can be
tested offline; the default transport uses :mod:`urllib.request`. Issue text is
scrubbed with :func:`~subnet_upgrade_radar.bundle_redactor.redact_support_payload`
and the API token never appears in results or error messages.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import quote, urlencode

from .bundle_redactor import redact_support_payload
from .diff import MetadataChange

DEFAULT_NETWORK = "finney"
DEFAULT_API_URL = "https://api.github.com"
DEFAULT_LABELS = ("runtime-upgrade", "breaking")
TITLE_PREFIX = "[subnet-upgrade-radar]"
TITLE_LIMIT = 256
BODY_LIMIT = 65536
PER_PAGE = 100
DEFAULT_MAX_PAGES = 10
DEFAULT_TIMEOUT_S = 10.0

ACTIONS = ("create", "update", "noop", "skip")

_MARKER_RE = re.compile(
    r"<!-- subnet-upgrade-radar:advisory key=(?P<key>[a-z0-9_.:-]+) "
    r"fingerprint=(?P<fingerprint>[0-9a-f]{16}) -->"
)
_REPO_PART_RE = re.compile(r"(?!\.{1,2}\Z)[A-Za-z0-9_.-]+")
_ELLIPSIS = "…"


@dataclass(frozen=True)
class HttpResponse:
    status: int
    data: Any  # decoded JSON body, or None when the body is empty


# (method, url, headers, json_payload) -> HttpResponse
Transport = Callable[[str, str, Mapping[str, str], Any], HttpResponse]


class GitHubSyncError(RuntimeError):
    """Raised when the GitHub API returns an unexpected response."""


@dataclass(frozen=True)
class IssueDraft:
    dedupe_key: str
    fingerprint: str
    title: str
    body: str
    change_count: int


@dataclass(frozen=True)
class SyncResult:
    action: str  # one of ACTIONS
    dry_run: bool
    dedupe_key: str
    fingerprint: str
    title: str
    body: str
    issue_number: int | None = None
    issue_url: str | None = None


def urllib_transport(timeout_s: float = DEFAULT_TIMEOUT_S) -> Transport:
    """Return a JSON-over-HTTPS transport backed by :mod:`urllib.request`."""

    def send(method: str, url: str, headers: Mapping[str, str], payload: Any) -> HttpResponse:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status, raw = exc.code, exc.read()
        try:
            decoded = json.loads(raw) if raw else None
        except ValueError:
            decoded = None
        return HttpResponse(status=status, data=decoded)

    return send


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _scrub(text: str) -> str:
    redacted, _ = redact_support_payload(text)
    return redacted


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + _ELLIPSIS


def _spec_version(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _breaking_changes(raw_changes: Any) -> list[dict[str, str]]:
    """Return the de-duplicated, sorted, scrubbed breaking changes of an event."""
    if raw_changes is None:
        return []
    if isinstance(raw_changes, (str, bytes, Mapping)) or not isinstance(raw_changes, Iterable):
        raise TypeError("event['changes'] must be a sequence of changes")
    unique: set[tuple[str, str, str, str]] = set()
    for change in raw_changes:
        if isinstance(change, MetadataChange):
            fields: Mapping[str, Any] = asdict(change)
        elif isinstance(change, Mapping):
            fields = change
        else:
            raise TypeError("each change must be a MetadataChange or a mapping")
        if _text(fields.get("severity")).lower() != "breaking":
            continue
        unique.add((
            _scrub(_text(fields.get("pallet")) or "?"),
            _scrub(_text(fields.get("item"))),
            _scrub(_text(fields.get("kind")) or "change"),
            _scrub(_text(fields.get("detail"))),
        ))
    return [
        {"pallet": pallet, "item": item, "kind": kind, "detail": detail}
        for pallet, item, kind, detail in sorted(unique)
    ]


def _network(event: Mapping[str, Any]) -> str:
    network = _text(event.get("network")).lower() or DEFAULT_NETWORK
    return re.sub(r"[^a-z0-9_.-]", "-", network)


def advisory_key(event: Mapping[str, Any]) -> str:
    """Return the dedupe key of an event: one issue per network and target spec."""
    target = _spec_version(event.get("to_spec_version"))
    return f"{_network(event)}:spec-{'unknown' if target is None else target}"


def advisory_fingerprint(title: str, changes: list[dict[str, str]]) -> str:
    """Return a short, stable hash of the rendered advisory content."""
    canonical = json.dumps({"title": title, "changes": changes}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def render_issue(event: Mapping[str, Any]) -> IssueDraft:
    """Render the issue title and body (with its hidden marker) for an upgrade event.

    Raises:
        TypeError: if ``event`` or its changes have the wrong shape.
    """
    if not isinstance(event, Mapping):
        raise TypeError("event must be a mapping")
    changes = _breaking_changes(event.get("changes"))
    before = _spec_version(event.get("from_spec_version"))
    after = _spec_version(event.get("to_spec_version"))
    network = _network(event)
    versions = f"spec {'?' if before is None else before} → {'?' if after is None else after}"
    title = _truncate(f"{TITLE_PREFIX} Breaking {network} runtime upgrade: {versions}", TITLE_LIMIT)
    key = advisory_key(event)
    fingerprint = advisory_fingerprint(title, changes)

    marker = f"<!-- subnet-upgrade-radar:advisory key={key} fingerprint={fingerprint} -->"
    count = len(changes)
    header = [
        marker,
        f"## Breaking runtime upgrade on `{network}` ({versions})",
        "",
        f"{count} breaking change{'s' if count != 1 else ''} detected:",
        "",
    ]
    footer = ["", "_Generated by subnet-upgrade-radar; edits to this issue body are overwritten._"]
    budget = BODY_LIMIT - sum(len(line) + 1 for line in header + footer) - 64
    lines: list[str] = []
    for change in changes:
        target = f"{change['pallet']}.{change['item']}" if change["item"] else change["pallet"]
        line = f"- **{change['kind']}** `{target}`"
        if change["detail"]:
            line += f": {change['detail']}"
        if len(line) + 1 > budget:
            omitted = count - len(lines)
            lines.append(f"- …and {omitted} more breaking change{'s' if omitted != 1 else ''} not shown.")
            break
        lines.append(line)
        budget -= len(line) + 1
    return IssueDraft(key, fingerprint, title, "\n".join(header + lines + footer), count)


def _parse_marker(body: Any) -> tuple[str, str] | None:
    match = _MARKER_RE.search(body) if isinstance(body, str) else None
    return (match["key"], match["fingerprint"]) if match else None


class _GitHubClient:
    def __init__(self, repo: str, token: str | None, api_url: str, transport: Transport) -> None:
        owner, _, name = repo.partition("/")
        if not (_REPO_PART_RE.fullmatch(owner) and _REPO_PART_RE.fullmatch(name)):
            raise ValueError(f"repo must look like 'owner/name', got {repo!r}")
        self._base = f"{api_url.rstrip('/')}/repos/{quote(owner)}/{quote(name)}/issues"
        self._headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "subnet-upgrade-radar",
        }
        if token:
            self._headers["Authorization"] = f"Bearer {token}"
        self._transport = transport

    def _request(self, method: str, url: str, payload: Any = None, expected: int = 200) -> Any:
        response = self._transport(method, url, dict(self._headers), payload)
        if response.status != expected:
            message = response.data.get("message") if isinstance(response.data, Mapping) else None
            detail = f": {_scrub(str(message))}" if message else ""
            path = url.split("?", 1)[0]
            raise GitHubSyncError(f"GitHub API {method} {path} returned HTTP {response.status}{detail}")
        return response.data

    def find(self, key: str, labels: tuple[str, ...], max_pages: int) -> Mapping[str, Any] | None:
        """Return the lowest-numbered issue whose marker carries ``key``."""
        matches: list[Mapping[str, Any]] = []
        for page in range(1, max_pages + 1):
            query = {"state": "all", "per_page": PER_PAGE, "page": page}
            if labels:
                query["labels"] = ",".join(labels)
            items = self._request("GET", f"{self._base}?{urlencode(query)}")
            if not isinstance(items, list):
                raise GitHubSyncError("GitHub API returned a non-list issue page")
            for item in items:
                if not isinstance(item, Mapping) or "pull_request" in item:
                    continue
                marker = _parse_marker(item.get("body"))
                if marker and marker[0] == key:
                    matches.append(item)
            if len(items) < PER_PAGE:
                break
        return min(matches, key=lambda item: item.get("number", 0)) if matches else None

    def create(self, payload: Mapping[str, Any]) -> Any:
        return self._request("POST", self._base, dict(payload), expected=201)

    def update(self, number: int, payload: Mapping[str, Any]) -> Any:
        return self._request("PATCH", f"{self._base}/{number}", dict(payload))


def sync_advisory_issue(
    event: Mapping[str, Any],
    repo: str,
    *,
    token: str | None = None,
    dry_run: bool = True,
    labels: Iterable[str] = DEFAULT_LABELS,
    transport: Transport | None = None,
    api_url: str = DEFAULT_API_URL,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> SyncResult:
    """Create or update the single GitHub issue tracking a breaking upgrade event.

    With ``dry_run`` (the default) existing issues are looked up but nothing is
    written; the returned :class:`SyncResult` describes the planned action.

    Raises:
        TypeError: if ``event`` or its changes have the wrong shape.
        ValueError: if ``repo`` or ``max_pages`` is invalid, or a write is
            requested without a ``token``.
        GitHubSyncError: if the GitHub API answers with an unexpected status.
    """
    draft = render_issue(event)
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
        raise ValueError("max_pages must be a positive integer")
    if not dry_run and not token:
        raise ValueError("a GitHub token is required when dry_run is False")
    label_list = tuple(sorted({_text(label) for label in labels} - {""}))
    client = _GitHubClient(repo, token, api_url, transport or urllib_transport())

    plan = SyncResult(action="skip", dry_run=dry_run, dedupe_key=draft.dedupe_key,
                      fingerprint=draft.fingerprint, title=draft.title, body=draft.body)
    if draft.change_count == 0:
        return plan

    existing = client.find(draft.dedupe_key, label_list, max_pages)
    if existing is None:
        plan = replace(plan, action="create")
        if dry_run:
            return plan
        created = client.create({"title": draft.title, "body": draft.body, "labels": list(label_list)})
        return _with_issue(plan, created)

    plan = _with_issue(plan, existing)
    current = _parse_marker(existing.get("body"))
    if current and current[1] == draft.fingerprint and existing.get("title") == draft.title:
        return replace(plan, action="noop")
    plan = replace(plan, action="update")
    if dry_run:
        return plan
    updated = client.update(plan.issue_number, {"title": draft.title, "body": draft.body})
    return _with_issue(plan, updated)


def _with_issue(result: SyncResult, issue: Any) -> SyncResult:
    if not isinstance(issue, Mapping) or not isinstance(issue.get("number"), int):
        raise GitHubSyncError("GitHub API returned an issue without a number")
    url = issue.get("html_url")
    return replace(result, issue_number=issue["number"], issue_url=url if isinstance(url, str) else None)
