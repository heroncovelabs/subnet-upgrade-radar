import json
from datetime import datetime, timezone
from xml.etree import ElementTree

import pytest

from subnet_upgrade_radar import MetadataChange
from subnet_upgrade_radar.e2e_alert_pipeline import (
    ATOM_FILE,
    PATCH_FILE,
    RSS_FILE,
    SITE_FILE,
    finding_to_change,
    run_alert_pipeline,
)
from subnet_upgrade_radar.finney_runtime_poller import FinneyRuntimePoller, PollerError, RuntimeSnapshot
from subnet_upgrade_radar.github_issue_sync import GitHubSyncError, HttpResponse
from subnet_upgrade_radar.rss_atom_feed import UpgradeAdvisory, advisory_guid
from subnet_upgrade_radar.sdk_scan import SdkFinding

URL = "https://node.example/rpc"
METADATA_HEX = "0x6d657461" + "0e" + "ab" * 16
PUBLISHED = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
CALL_REMOVED = MetadataChange(
    kind="call_removed",
    pallet="SubtensorModule",
    item="sudo_set_subnet_emission_weights",
    severity="breaking",
    detail="Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
)
INFO_CHANGE = {"kind": "call_added", "pallet": "Balances", "item": "x", "severity": "info", "detail": "added"}
LEGACY_SOURCE = (
    "def emit(subtensor, weights):\n"
    "    return subtensor.sudo_set_subnet_emission_weights(netuid=1, weights=weights)\n"
)


def node(spec_version):
    """Transport for a JSON-RPC node serving a fixed runtime."""

    def send(url, body, timeout):
        request = json.loads(body)
        if request["method"] == "state_getRuntimeVersion":
            result = {"specName": "node-subtensor", "specVersion": spec_version,
                      "implVersion": 1, "transactionVersion": 1}
        else:
            result = METADATA_HEX
        return json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()

    return send


def poller(spec_version=506):
    return FinneyRuntimePoller(URL, transport=node(spec_version))


def previous(spec_version=505):
    return poller(spec_version).poll()


class FakeGitHub:
    def __init__(self, issues=()):
        self.issues = list(issues)
        self.calls = []

    def __call__(self, method, url, headers, payload):
        self.calls.append((method, url, payload))
        if method == "GET":
            return HttpResponse(200, self.issues)
        if method == "POST":
            return HttpResponse(201, {"number": 7, "html_url": "https://github.example/issues/7"})
        return HttpResponse(500, {"message": "boom"})


@pytest.fixture
def sdk_root(tmp_path):
    root = tmp_path / "sdk"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "emit.py").write_text(LEGACY_SOURCE, encoding="utf-8")
    (root / "pkg" / "clean.py").write_text("x = 1\n", encoding="utf-8")
    return root


def test_first_poll_does_not_alert():
    result = run_alert_pipeline(poller(), None, published=PUBLISHED)
    assert result.alerted is False
    assert result.change is None
    assert result.snapshot.spec_version == 506
    assert result.status_html is None and result.discord_payload is None and result.written == ()


def test_unchanged_runtime_does_not_alert(tmp_path):
    out = tmp_path / "site"
    result = run_alert_pipeline(poller(505), previous(505), published=PUBLISHED, output_dir=out)
    assert result.alerted is False
    assert result.change.kind == "unchanged"
    assert not out.exists()


def test_upgrade_runs_full_pipeline(sdk_root, tmp_path):
    out = tmp_path / "site"
    github = FakeGitHub()
    result = run_alert_pipeline(
        poller(),
        previous(),
        published=PUBLISHED,
        changes=[CALL_REMOVED, INFO_CHANGE],
        sdk_root=sdk_root,
        subnets=[{"netuid": 1, "name": "apex", "status": "incompatible"}],
        site_url="https://status.example/",
        output_dir=out,
        github_repo="opentensor/radar-alerts",
        github_token="hunter2",
        github_dry_run=False,
        github_transport=github,
    )

    assert result.alerted is True
    assert result.change.kind == "upgrade"
    assert [(f.rule_id, f.relpath) for f in result.findings] == [("SDK001", "pkg/emit.py")]
    assert [p.relpath for p in result.patches] == ["pkg/emit.py"]
    assert "+    return subtensor.sudo_set_subnet_emission_weights_v2(" in result.patches[0].diff

    assert result.event["from_spec_version"] == 505
    assert result.event["to_spec_version"] == 506
    assert [c["kind"] for c in result.event["changes"]] == ["call_removed", "call_added", "SDK001"]

    assert "Action required" in result.status_html
    assert "pkg/emit.py:2" in result.status_html
    assert "1 informational change not listed." in result.status_html

    (advisory,) = result.advisories
    assert advisory.spec_version == 506
    assert advisory.severity == "breaking"
    assert advisory.summary == "2 breaking changes detected; 1 migration patch suggested."
    assert advisory.title == "finney runtime upgrade: spec 505 → 506"
    rss = ElementTree.fromstring(result.rss)
    assert rss.findtext("channel/item/title") == "[BREAKING] finney runtime upgrade: spec 505 → 506"
    atom = ElementTree.fromstring(result.atom)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    assert atom.findtext("a:entry/a:id", namespaces=ns) == advisory_guid(advisory)
    assert atom.findtext("a:updated", namespaces=ns) == "2026-12-01T12:00:00Z"

    fields = result.discord_payload["embeds"][0]["fields"]
    assert len(fields) == 2
    assert result.discord_payload["allowed_mentions"] == {"parse": []}

    assert result.github.action == "create"
    assert result.github.issue_number == 7
    assert [method for method, _, _ in github.calls] == ["GET", "POST"]
    assert "pkg/emit.py:2" in github.calls[1][2]["body"]

    assert result.written == tuple(out / name for name in (SITE_FILE, RSS_FILE, ATOM_FILE, PATCH_FILE))
    assert (out / SITE_FILE).read_text(encoding="utf-8") == result.status_html
    assert (out / PATCH_FILE).read_text(encoding="utf-8") == result.patches[0].diff


def test_pipeline_is_deterministic(sdk_root, tmp_path):
    def run(out):
        return run_alert_pipeline(
            poller(), previous(), published=PUBLISHED, changes=[CALL_REMOVED],
            sdk_root=sdk_root, output_dir=out,
        )

    first, second = run(tmp_path / "a"), run(tmp_path / "b")
    assert first.status_html == second.status_html
    assert first.rss == second.rss and first.atom == second.atom
    assert first.discord_payload == second.discord_payload
    for a, b in zip(first.written, second.written):
        assert a.read_bytes() == b.read_bytes()


def test_upgrade_without_breaking_changes_is_informational():
    result = run_alert_pipeline(poller(), previous(), published=PUBLISHED, changes=[INFO_CHANGE])
    (advisory,) = result.advisories
    assert advisory.severity == "info"
    assert advisory.summary == "0 breaking changes detected."
    assert result.findings == () and result.patches == ()
    assert "No breaking advisories." in result.status_html
    assert result.discord_payload["embeds"][0]["description"] == "No breaking changes detected."
    assert result.github is None
    assert result.written == ()


def test_downgrade_alerts():
    result = run_alert_pipeline(poller(504), previous(505), published=PUBLISHED)
    assert result.alerted is True
    assert result.change.kind == "downgrade"
    assert result.advisories[0].title == "finney runtime downgrade: spec 505 → 504"


def test_github_breaking_event_defaults_to_dry_run(sdk_root):
    github = FakeGitHub()
    result = run_alert_pipeline(
        poller(), previous(), published=PUBLISHED, sdk_root=sdk_root,
        github_repo="opentensor/radar-alerts", github_transport=github,
    )
    assert result.github.action == "create"
    assert result.github.dry_run is True
    assert [method for method, _, _ in github.calls] == ["GET"]


def test_github_skips_event_without_breaking_changes():
    github = FakeGitHub()
    result = run_alert_pipeline(
        poller(), previous(), published=PUBLISHED, changes=[INFO_CHANGE],
        github_repo="opentensor/radar-alerts", github_transport=github,
    )
    assert result.github.action == "skip"
    assert github.calls == []


def test_github_error_propagates_before_files_are_written(tmp_path):
    def failing(method, url, headers, payload):
        return HttpResponse(502, {"message": "bad gateway"})

    out = tmp_path / "site"
    with pytest.raises(GitHubSyncError):
        run_alert_pipeline(
            poller(), previous(), published=PUBLISHED, changes=[CALL_REMOVED], output_dir=out,
            github_repo="opentensor/radar-alerts", github_transport=failing,
        )
    assert not out.exists()


def test_history_is_kept_and_same_spec_is_replaced():
    older = UpgradeAdvisory(
        spec_version=505, title="finney runtime upgrade: spec 504 → 505",
        published=datetime(2026, 11, 1, tzinfo=timezone.utc),
    )
    stale = UpgradeAdvisory(spec_version=506, title="draft", published=PUBLISHED)
    result = run_alert_pipeline(
        poller(), previous(), published=PUBLISHED, changes=[CALL_REMOVED], history=[older, stale],
    )
    assert [a.spec_version for a in result.advisories] == [505, 506]
    assert result.advisories[1].title != "draft"
    assert result.rss.count("<item>") == 2
    assert result.atom.count("<entry>") == 2


def test_network_name_is_used_everywhere():
    result = run_alert_pipeline(
        poller(), previous(), published=PUBLISHED, changes=[CALL_REMOVED], network="testnet",
    )
    assert result.event["network"] == "testnet"
    assert result.advisories[0].network == "testnet"
    assert "Network: testnet" in result.status_html
    assert "urn:subnet-upgrade-radar:feed:testnet" in result.atom
    assert "testnet" in result.discord_payload["embeds"][0]["title"]


def test_text_discord_mode():
    result = run_alert_pipeline(
        poller(), previous(), published=PUBLISHED, changes=[CALL_REMOVED], discord_mode="text",
    )
    assert "sudo_set_subnet_emission_weights" in result.discord_payload["content"]


def test_invalid_discord_mode_fails_before_side_effects(tmp_path):
    out = tmp_path / "site"
    github = FakeGitHub()
    with pytest.raises(ValueError):
        run_alert_pipeline(
            poller(), previous(), published=PUBLISHED, discord_mode="carrier-pigeon", output_dir=out,
            github_repo="opentensor/radar-alerts", github_transport=github,
        )
    assert not out.exists()
    assert github.calls == []


def test_clean_sdk_tree_has_no_findings_or_patch_file(tmp_path):
    root = tmp_path / "sdk"
    root.mkdir()
    (root / "ok.py").write_text("print('hi')\n", encoding="utf-8")
    (root / "broken.py").write_text("def (:\n", encoding="utf-8")
    out = tmp_path / "site"
    result = run_alert_pipeline(poller(), previous(), published=PUBLISHED, sdk_root=root, output_dir=out)
    assert result.findings == () and result.patches == ()
    assert not (out / PATCH_FILE).exists()
    assert sorted(p.name for p in out.iterdir()) == sorted([SITE_FILE, RSS_FILE, ATOM_FILE])


def test_invalid_change_type_raises():
    with pytest.raises(TypeError):
        run_alert_pipeline(poller(), previous(), published=PUBLISHED, changes=["call_removed"])


def test_blank_network_rejected():
    with pytest.raises(ValueError):
        run_alert_pipeline(poller(), None, published=PUBLISHED, network="  ")


def test_poller_errors_propagate():
    def broken(url, body, timeout):
        raise ConnectionError("down")

    with pytest.raises(PollerError):
        run_alert_pipeline(FinneyRuntimePoller(URL, transport=broken), None, published=PUBLISHED)


def test_duplicate_subnets_rejected():
    subnets = [{"netuid": 1, "status": "compatible"}, {"netuid": 1, "status": "degraded"}]
    with pytest.raises(ValueError):
        run_alert_pipeline(poller(), previous(), published=PUBLISHED, subnets=subnets)


def test_finding_to_change_shape():
    finding = SdkFinding("SDK003", "warning", "a/b.py", 4, "Legacy scaling.", "Use u64.")
    assert finding_to_change(finding) == {
        "kind": "SDK003",
        "pallet": "SDK",
        "item": "a/b.py:4",
        "severity": "warning",
        "detail": "Legacy scaling. Use u64.",
    }


def test_snapshot_round_trips_for_next_run():
    first = run_alert_pipeline(poller(505), None, published=PUBLISHED)
    stored = RuntimeSnapshot.from_dict(json.loads(json.dumps(first.snapshot.to_dict())))
    second = run_alert_pipeline(poller(506), stored, published=PUBLISHED)
    assert second.alerted is True
    assert second.change.from_spec_version == 505
