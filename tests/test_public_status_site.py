import pytest

from subnet_upgrade_radar import MetadataChange
from subnet_upgrade_radar.public_status_site import (
    render_public_status_html,
    write_public_status_site,
)


def _status(**overrides):
    status = {
        "network": "finney",
        "generated_at": "2026-12-18T12:00:00Z",
        "runtimes": [
            {"label": "current", "spec_version": 505, "transaction_version": 1,
             "enacted_at": "block 4,200,000"},
            {"label": "scheduled", "spec_version": 506},
        ],
        "advisories": [
            MetadataChange(
                kind="call_removed",
                pallet="SubtensorModule",
                item="sudo_set_subnet_emission_weights",
                severity="breaking",
                detail="Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
            ),
            {"kind": "call_added", "pallet": "SubtensorModule", "item": "x",
             "severity": "info", "detail": "added"},
        ],
        "subnets": [
            {"netuid": 18, "name": "Cortex", "status": "incompatible", "note": "uses v1 call"},
            {"netuid": 1, "name": "Apex", "status": "compatible"},
            {"netuid": 9, "name": "Pretrain", "status": "degraded"},
        ],
    }
    status.update(overrides)
    return status


def test_renders_complete_self_contained_page():
    html = render_public_status_html(_status())
    assert html.startswith("<!DOCTYPE html>\n")
    assert html.endswith("</html>\n")
    assert "<title>Bittensor Finney Upgrade Status</title>" in html
    assert "Network: finney &middot; Updated: 2026-12-18T12:00:00Z" in html
    for heading in ("Runtime versions", "Breaking advisories", "Subnet compatibility"):
        assert f"<h2>{heading}</h2>" in html


def test_has_no_external_resources_or_scripts():
    html = render_public_status_html(_status()).lower()
    for forbidden in ("<script", "<link", "http://", "https://", "src=", "@import"):
        assert forbidden not in html


def test_is_deterministic():
    assert render_public_status_html(_status()) == render_public_status_html(_status())


def test_lists_runtime_versions():
    html = render_public_status_html(_status())
    assert "<tr><td>current</td><td>505</td><td>1</td><td>block 4,200,000</td></tr>" in html
    assert "<tr><td>scheduled</td><td>506</td><td>-</td><td>-</td></tr>" in html


def test_lists_only_breaking_advisories_and_counts_informational():
    html = render_public_status_html(_status())
    assert "<td>sudo_set_subnet_emission_weights</td><td>call_removed</td>" in html
    assert "<td>call_added</td>" not in html
    assert "<p>1 informational change not listed.</p>" in html


def test_subnet_badges_sorted_by_netuid():
    html = render_public_status_html(_status())
    assert '<span class="badge badge-compatible">Compatible</span>' in html
    assert '<span class="badge badge-degraded">Degraded</span>' in html
    assert '<span class="badge badge-incompatible">Incompatible</span>' in html
    assert html.index("Apex") < html.index("Pretrain") < html.index("Cortex")
    assert "<td>uses v1 call</td>" in html


def test_unrecognised_subnet_status_renders_unknown_badge():
    html = render_public_status_html(
        _status(advisories=[], subnets=[{"netuid": 3, "status": "Weird"}, {"netuid": 4}])
    )
    assert html.count('<span class="badge badge-unknown">Unknown</span>') == 2
    assert '<p class="banner status-degraded">Partially degraded</p>' in html


def test_banner_action_required_on_breaking_advisory_or_incompatible_subnet():
    html = render_public_status_html(_status())
    assert '<p class="banner status-action">Action required</p>' in html
    only_incompatible = _status(advisories=[], subnets=[{"netuid": 1, "status": "incompatible"}])
    assert "Action required" in render_public_status_html(only_incompatible)


def test_banner_all_clear():
    html = render_public_status_html(
        _status(advisories=[], subnets=[{"netuid": 1, "status": "COMPATIBLE"}])
    )
    assert '<p class="banner status-ok">All monitored subnets compatible</p>' in html


def test_empty_status_renders_placeholders():
    html = render_public_status_html({})
    assert "Network: finney &middot; Updated: -" in html
    assert "<p>No runtime versions published.</p>" in html
    assert "<p>No breaking advisories.</p>" in html
    assert "<p>No subnets monitored.</p>" in html
    assert "status-ok" in html


def test_plural_informational_count_without_breaking():
    info = {"severity": "info", "kind": "call_added"}
    html = render_public_status_html(_status(advisories=[info, info]))
    assert "<p>No breaking advisories.</p>" in html
    assert "<p>2 informational changes not listed.</p>" in html


def test_escapes_all_values():
    html = render_public_status_html(
        _status(
            network="<b>net</b>",
            subnets=[{"netuid": 1, "name": "<script>x</script>", "note": '"&'}],
            advisories=[{"severity": "breaking", "detail": "<img onerror=1>"}],
        ),
        title="A & B",
    )
    assert "<script>" not in html
    assert "&lt;script&gt;x&lt;/script&gt;" in html
    assert "&lt;img onerror=1&gt;" in html
    assert "&lt;b&gt;net&lt;/b&gt;" in html
    assert "&quot;&amp;" in html
    assert "<title>A &amp; B</title>" in html


@pytest.mark.parametrize(
    "status, message",
    [
        ([], "status must be a mapping"),
        ({"runtimes": "505"}, r"status\['runtimes'\] must be a list"),
        ({"subnets": {"netuid": 1}}, r"status\['subnets'\] must be a list"),
        ({"advisories": ["breaking"]}, r"advisories\[0\] must be a mapping"),
        ({"runtimes": [{"label": "x"}]}, r"runtimes\[0\].spec_version"),
        ({"runtimes": [{"spec_version": -1}]}, r"runtimes\[0\].spec_version"),
        ({"runtimes": [{"spec_version": True}]}, r"runtimes\[0\].spec_version"),
        ({"subnets": [{"netuid": "1"}]}, r"subnets\[0\].netuid"),
        ({"subnets": [{"netuid": 1}, {"netuid": 1}]}, "duplicate subnet netuid 1"),
    ],
)
def test_rejects_malformed_input(status, message):
    with pytest.raises(ValueError, match=message):
        render_public_status_html(status)


def test_write_public_status_site(tmp_path):
    out = tmp_path / "site" / "public"
    index = write_public_status_site(_status(), out, title="Status")
    assert index == out / "index.html"
    assert index.read_text(encoding="utf-8") == render_public_status_html(
        _status(), title="Status"
    )
