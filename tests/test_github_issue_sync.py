import json
from urllib.parse import parse_qs, urlsplit

import pytest

from subnet_upgrade_radar import MetadataChange
from subnet_upgrade_radar.github_issue_sync import (
    BODY_LIMIT,
    DEFAULT_LABELS,
    PER_PAGE,
    TITLE_LIMIT,
    GitHubSyncError,
    HttpResponse,
    advisory_key,
    render_issue,
    sync_advisory_issue,
    urllib_transport,
)

REPO = "opentensor/radar-alerts"
TOKEN = "hunter2"
GHP = "ghp_" + "A1b2C3d4" * 4 + "E5f6"
ISSUES_PATH = "/repos/opentensor/radar-alerts/issues"

CALL_REMOVED = MetadataChange(
    kind="call_removed",
    pallet="SubtensorModule",
    item="sudo_set_subnet_emission_weights",
    severity="breaking",
    detail="Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
)
STORAGE_CHANGED = {
    "kind": "storage_type_changed",
    "pallet": "SubtensorModule",
    "item": "SubnetEmissionWeights",
    "severity": "breaking",
    "detail": "Storage SubtensorModule.SubnetEmissionWeights changed from Vec<u16> to Vec<u64>.",
}
INFO_CHANGE = {"kind": "call_added", "pallet": "Balances", "item": "x", "severity": "info", "detail": "added"}


def event(changes=(CALL_REMOVED, STORAGE_CHANGED), **overrides):
    base = {"network": "finney", "from_spec_version": 505, "to_spec_version": 506, "changes": list(changes)}
    base.update(overrides)
    return base


class FakeGitHub:
    """In-memory GitHub issues API recording every request."""

    def __init__(self, issues=(), fail=None):
        self.issues = [dict(issue) for issue in issues]
        self.calls = []
        self.fail = fail or {}

    def __call__(self, method, url, headers, payload):
        self.calls.append((method, url, dict(headers), payload))
        if method in self.fail:
            return HttpResponse(self.fail[method], {"message": "Bad credentials"})
        parts = urlsplit(url)
        assert ISSUES_PATH in parts.path
        if method == "GET":
            query = parse_qs(parts.query)
            page, per_page = int(query["page"][0]), int(query["per_page"][0])
            return HttpResponse(200, self.issues[(page - 1) * per_page: page * per_page])
        if method == "POST":
            number = max((issue["number"] for issue in self.issues), default=0) + 1
            issue = {"number": number, "html_url": f"https://github.com/{REPO}/issues/{number}", **payload}
            self.issues.append(issue)
            return HttpResponse(201, issue)
        if method == "PATCH":
            number = int(parts.path.rsplit("/", 1)[1])
            issue = next(issue for issue in self.issues if issue["number"] == number)
            issue.update(payload)
            return HttpResponse(200, issue)
        raise AssertionError(f"unexpected method {method}")

    def methods(self):
        return [call[0] for call in self.calls]


def existing_issue(number, ev, **overrides):
    draft = render_issue(ev)
    issue = {"number": number, "html_url": f"https://github.com/{REPO}/issues/{number}",
             "title": draft.title, "body": draft.body, "state": "open"}
    issue.update(overrides)
    return issue


# --- rendering -------------------------------------------------------------


def test_render_issue_title_body_and_marker():
    draft = render_issue(event())
    assert draft.title == "[subnet-upgrade-radar] Breaking finney runtime upgrade: spec 505 → 506"
    assert draft.dedupe_key == "finney:spec-506"
    assert draft.change_count == 2
    assert draft.body.startswith(
        f"<!-- subnet-upgrade-radar:advisory key=finney:spec-506 fingerprint={draft.fingerprint} -->"
    )
    assert "2 breaking changes detected:" in draft.body
    assert "- **call_removed** `SubtensorModule.sudo_set_subnet_emission_weights`" in draft.body
    assert "Vec<u16> to Vec<u64>" in draft.body


def test_render_is_deterministic_and_deduplicates_changes():
    a = render_issue(event([STORAGE_CHANGED, CALL_REMOVED, CALL_REMOVED]))
    b = render_issue(event([CALL_REMOVED, STORAGE_CHANGED]))
    assert a == b


def test_render_ignores_non_breaking_changes():
    draft = render_issue(event([INFO_CHANGE, CALL_REMOVED]))
    assert draft.change_count == 1
    assert "Balances" not in draft.body
    assert "1 breaking change detected:" in draft.body


def test_fingerprint_changes_with_content():
    assert render_issue(event([CALL_REMOVED])).fingerprint != render_issue(event()).fingerprint


def test_render_defaults_and_invalid_spec_versions():
    draft = render_issue({"changes": [CALL_REMOVED], "from_spec_version": True, "to_spec_version": -1})
    assert draft.title.endswith("Breaking finney runtime upgrade: spec ? → ?")
    assert draft.dedupe_key == "finney:spec-unknown"


def test_advisory_key_normalizes_network():
    assert advisory_key({"network": " Finney Test ", "to_spec_version": 7}) == "finney-test:spec-7"


def test_render_scrubs_secrets():
    leaky = dict(STORAGE_CHANGED, detail=f"token {GHP} leaked")
    draft = render_issue(event([leaky]))
    assert GHP not in draft.body
    assert "[REDACTED" in draft.body


def test_render_bounds_title_and_body():
    many = [
        {"kind": "call_removed", "pallet": "P", "item": f"call_{i:05d}", "severity": "breaking", "detail": "x" * 500}
        for i in range(400)
    ]
    draft = render_issue(event(many, network="n" * 400))
    assert len(draft.title) <= TITLE_LIMIT
    assert len(draft.body) <= BODY_LIMIT
    assert "more breaking changes not shown." in draft.body
    assert draft.change_count == 400


@pytest.mark.parametrize("bad", [None, "event", ["changes"]])
def test_render_rejects_non_mapping_event(bad):
    with pytest.raises(TypeError):
        render_issue(bad)


@pytest.mark.parametrize("changes", ["call_removed", {"kind": "x"}, [42]])
def test_render_rejects_malformed_changes(changes):
    with pytest.raises(TypeError):
        render_issue({"changes": changes})


# --- sync: happy paths -----------------------------------------------------


def test_dry_run_is_default_and_never_writes():
    fake = FakeGitHub()
    result = sync_advisory_issue(event(), REPO, transport=fake)
    assert result.action == "create"
    assert result.dry_run is True
    assert result.issue_number is None
    assert fake.methods() == ["GET"]
    assert fake.issues == []


def test_dry_run_without_token_sends_no_authorization():
    fake = FakeGitHub()
    sync_advisory_issue(event(), REPO, transport=fake)
    assert "Authorization" not in fake.calls[0][2]


def test_create_when_no_existing_issue():
    fake = FakeGitHub()
    result = sync_advisory_issue(event(), REPO, token=TOKEN, dry_run=False, transport=fake)
    assert result.action == "create"
    assert result.issue_number == 1
    assert result.issue_url == f"https://github.com/{REPO}/issues/1"
    assert fake.methods() == ["GET", "POST"]
    method, url, headers, payload = fake.calls[1]
    assert url == f"https://api.github.com{ISSUES_PATH}"
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert headers["Accept"] == "application/vnd.github+json"
    assert payload == {"title": result.title, "body": result.body, "labels": sorted(DEFAULT_LABELS)}


def test_list_query_filters_by_labels_and_includes_closed():
    fake = FakeGitHub()
    sync_advisory_issue(event(), REPO, labels=["zeta", " alpha ", "", "alpha"], transport=fake)
    query = parse_qs(urlsplit(fake.calls[0][1]).query)
    assert query["labels"] == ["alpha,zeta"]
    assert query["state"] == ["all"]


def test_rerun_is_idempotent_noop():
    fake = FakeGitHub()
    sync_advisory_issue(event(), REPO, token=TOKEN, dry_run=False, transport=fake)
    second = sync_advisory_issue(event(), REPO, token=TOKEN, dry_run=False, transport=fake)
    assert second.action == "noop"
    assert second.issue_number == 1
    assert fake.methods() == ["GET", "POST", "GET"]
    assert len(fake.issues) == 1


def test_update_when_content_changed():
    fake = FakeGitHub([existing_issue(7, event([CALL_REMOVED]))])
    result = sync_advisory_issue(event(), REPO, token=TOKEN, dry_run=False, transport=fake)
    assert result.action == "update"
    assert result.issue_number == 7
    assert fake.methods() == ["GET", "PATCH"]
    assert fake.calls[1][1].endswith(f"{ISSUES_PATH}/7")
    assert fake.calls[1][3] == {"title": result.title, "body": result.body}
    assert fake.issues[0]["body"] == result.body


def test_update_when_title_was_edited_by_hand():
    fake = FakeGitHub([existing_issue(3, event(), title="renamed")])
    result = sync_advisory_issue(event(), REPO, token=TOKEN, dry_run=False, transport=fake)
    assert result.action == "update"


def test_dry_run_reports_planned_update_without_patch():
    fake = FakeGitHub([existing_issue(7, event([CALL_REMOVED]))])
    result = sync_advisory_issue(event(), REPO, transport=fake)
    assert result.action == "update"
    assert result.issue_number == 7
    assert fake.methods() == ["GET"]


def test_closed_issue_is_reused_not_duplicated():
    fake = FakeGitHub([existing_issue(4, event(), state="closed")])
    result = sync_advisory_issue(event(), REPO, token=TOKEN, dry_run=False, transport=fake)
    assert result.action == "noop"
    assert result.issue_number == 4


def test_other_advisories_and_pull_requests_are_ignored():
    other_spec = existing_issue(1, event(to_spec_version=999))
    pull = dict(existing_issue(2, event()), pull_request={"url": "x"})
    unrelated = {"number": 3, "title": "bug", "body": None}
    fake = FakeGitHub([other_spec, pull, unrelated])
    result = sync_advisory_issue(event(), REPO, token=TOKEN, dry_run=False, transport=fake)
    assert result.action == "create"
    assert result.issue_number == 4


def test_lowest_numbered_duplicate_wins():
    fake = FakeGitHub([existing_issue(9, event()), existing_issue(5, event([CALL_REMOVED]))])
    result = sync_advisory_issue(event(), REPO, transport=fake)
    assert result.issue_number == 5
    assert result.action == "update"


def test_paginates_to_find_existing_issue():
    filler = [{"number": n, "title": "noise", "body": "noise"} for n in range(1, PER_PAGE + 1)]
    fake = FakeGitHub(filler + [existing_issue(PER_PAGE + 1, event())])
    result = sync_advisory_issue(event(), REPO, transport=fake)
    assert result.action == "noop"
    assert result.issue_number == PER_PAGE + 1
    pages = [parse_qs(urlsplit(call[1]).query)["page"] for call in fake.calls]
    assert pages == [["1"], ["2"]]


def test_max_pages_caps_listing():
    filler = [{"number": n, "title": "noise", "body": "noise"} for n in range(1, 3 * PER_PAGE + 1)]
    fake = FakeGitHub(filler)
    sync_advisory_issue(event(), REPO, transport=fake, max_pages=2)
    assert fake.methods() == ["GET", "GET"]


def test_no_breaking_changes_skips_without_http():
    fake = FakeGitHub()
    result = sync_advisory_issue(event([INFO_CHANGE]), REPO, token=TOKEN, dry_run=False, transport=fake)
    assert result.action == "skip"
    assert fake.calls == []


def test_custom_api_url():
    fake = FakeGitHub()
    sync_advisory_issue(event(), REPO, transport=fake, api_url="https://ghe.example.com/api/v3/")
    assert fake.calls[0][1].startswith(f"https://ghe.example.com/api/v3{ISSUES_PATH}?")


# --- sync: errors ----------------------------------------------------------


def test_write_requires_token():
    fake = FakeGitHub()
    with pytest.raises(ValueError, match="token"):
        sync_advisory_issue(event(), REPO, dry_run=False, transport=fake)
    assert fake.calls == []


@pytest.mark.parametrize("repo", ["", "owner", "owner/", "/name", "a/b/c", "own er/name", "../x/y", "../.."])
def test_invalid_repo_rejected(repo):
    with pytest.raises(ValueError, match="repo"):
        sync_advisory_issue(event(), repo, transport=FakeGitHub())


@pytest.mark.parametrize("max_pages", [0, -1, True, 1.5])
def test_invalid_max_pages_rejected(max_pages):
    with pytest.raises(ValueError, match="max_pages"):
        sync_advisory_issue(event(), REPO, transport=FakeGitHub(), max_pages=max_pages)


def test_http_error_raises_without_leaking_token():
    fake = FakeGitHub(fail={"POST": 401})
    with pytest.raises(GitHubSyncError) as excinfo:
        sync_advisory_issue(event(), REPO, token=TOKEN, dry_run=False, transport=fake)
    message = str(excinfo.value)
    assert "HTTP 401" in message and "Bad credentials" in message
    assert TOKEN not in message


def test_list_error_raises():
    with pytest.raises(GitHubSyncError, match="GET .* returned HTTP 500"):
        sync_advisory_issue(event(), REPO, transport=FakeGitHub(fail={"GET": 500}))


def test_non_list_issue_page_raises():
    def transport(method, url, headers, payload):
        return HttpResponse(200, {"message": "oops"})

    with pytest.raises(GitHubSyncError, match="non-list"):
        sync_advisory_issue(event(), REPO, transport=transport)


def test_created_issue_without_number_raises():
    def transport(method, url, headers, payload):
        return HttpResponse(200, []) if method == "GET" else HttpResponse(201, {})

    with pytest.raises(GitHubSyncError, match="without a number"):
        sync_advisory_issue(event(), REPO, token=TOKEN, dry_run=False, transport=transport)


# --- default transport -----------------------------------------------------


class _FakeResponse:
    def __init__(self, status, raw):
        self.status, self._raw = status, raw

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_urllib_transport_encodes_and_decodes_json(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen.update(method=request.get_method(), url=request.full_url, data=request.data, timeout=timeout,
                    auth=request.get_header("Authorization"))
        return _FakeResponse(201, b'{"number": 1}')

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    response = urllib_transport(timeout_s=3)("POST", "https://api.example/x", {"Authorization": "Bearer t"}, {"a": 1})
    assert response == HttpResponse(201, {"number": 1})
    assert seen == {"method": "POST", "url": "https://api.example/x", "data": json.dumps({"a": 1}).encode(),
                    "timeout": 3, "auth": "Bearer t"}


def test_urllib_transport_returns_http_errors_and_tolerates_bad_json(monkeypatch):
    import io
    import urllib.error

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"not json"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert urllib_transport()("GET", "https://api.example/x", {}, None) == HttpResponse(404, None)
