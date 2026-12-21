import pytest

from subnet_upgrade_radar.catalog_digest_rollout_tracker import (
    CatalogRolloutReport,
    ProfileRollout,
    render_rollout_markdown,
    track_catalog_digest_rollout,
)

CATALOG = {
    "text-v2": {"current": "sha256:bb", "legacy": ["sha256:aa"]},
    "image-v1": {"current": "sha256:dd", "legacy": ("sha256:cc", "sha256:c0")},
}

MINERS = [
    {"hotkey": "hk-c", "active": True, "qualifications": {"text-v2": "sha256:aa"}},
    {
        "hotkey": "hk-a",
        "active": True,
        "qualifications": {"text-v2": "sha256:bb", "image-v1": "sha256:dd"},
    },
    {
        "hotkey": "hk-b",
        "active": True,
        "qualifications": {"text-v2": "SHA256:BB ", "image-v1": "sha256:ff"},
    },
    {
        "hotkey": "hk-idle",
        "active": False,
        "qualifications": {"text-v2": "sha256:aa", "image-v1": "sha256:cc"},
    },
]


def test_reports_current_legacy_unknown_and_missing_per_profile():
    report = track_catalog_digest_rollout(CATALOG, MINERS)
    assert report == CatalogRolloutReport(
        active_miners=3,
        profiles=(
            ProfileRollout(
                profile="image-v1",
                current_digest="sha256:dd",
                current=("hk-a",),
                legacy=(),
                unknown=("hk-b",),
                missing=("hk-c",),
                adoption=0.333333,
            ),
            ProfileRollout(
                profile="text-v2",
                current_digest="sha256:bb",
                current=("hk-a", "hk-b"),
                legacy=("hk-c",),
                unknown=(),
                missing=(),
                adoption=0.666667,
            ),
        ),
        fully_current=("hk-a",),
        lagging=("hk-b", "hk-c"),
    )


def test_inactive_miners_are_excluded():
    report = track_catalog_digest_rollout(CATALOG, MINERS)
    tracked = set(report.fully_current) | set(report.lagging)
    assert "hk-idle" not in tracked
    for rollout in report.profiles:
        buckets = rollout.current + rollout.legacy + rollout.unknown + rollout.missing
        assert "hk-idle" not in buckets
        assert sorted(buckets) == ["hk-a", "hk-b", "hk-c"]


def test_legacy_bucket_counts_any_accepted_legacy_digest():
    miners = [
        {"hotkey": "hk-1", "qualifications": {"image-v1": "sha256:cc"}},
        {"hotkey": "hk-2", "qualifications": {"image-v1": "sha256:c0"}},
    ]
    report = track_catalog_digest_rollout({"image-v1": CATALOG["image-v1"]}, miners)
    assert report.profiles[0].legacy == ("hk-1", "hk-2")
    assert report.profiles[0].adoption == 0.0
    assert report.lagging == ("hk-1", "hk-2")


def test_active_defaults_to_true_and_legacy_defaults_to_empty():
    report = track_catalog_digest_rollout(
        {"text-v2": {"current": "sha256:bb"}},
        [{"hotkey": "hk-1", "qualifications": {"text-v2": "sha256:aa"}}, {"hotkey": "hk-2"}],
    )
    rollout = report.profiles[0]
    assert rollout.unknown == ("hk-1",)
    assert rollout.missing == ("hk-2",)
    assert report.active_miners == 2


def test_result_is_independent_of_input_order():
    forward = track_catalog_digest_rollout(CATALOG, MINERS)
    reverse = track_catalog_digest_rollout(dict(reversed(list(CATALOG.items()))), reversed(MINERS))
    assert forward == reverse


def test_no_active_miners_gives_zero_adoption():
    report = track_catalog_digest_rollout(CATALOG, [MINERS[3]])
    assert report.active_miners == 0
    assert report.fully_current == ()
    assert report.lagging == ()
    assert all(rollout.adoption == 0.0 for rollout in report.profiles)


def test_full_rollout_is_fully_current():
    miners = [
        {"hotkey": f"hk-{n}", "qualifications": {"text-v2": "sha256:bb", "image-v1": "sha256:dd"}}
        for n in range(3)
    ]
    report = track_catalog_digest_rollout(CATALOG, miners)
    assert report.fully_current == ("hk-0", "hk-1", "hk-2")
    assert report.lagging == ()
    assert all(rollout.adoption == 1.0 for rollout in report.profiles)


def test_markdown_is_signed_and_uses_public_repo_terminology():
    text = render_rollout_markdown(track_catalog_digest_rollout(CATALOG, MINERS))
    assert text == (
        "## Verification catalog digest rollout\n"
        "\n"
        "Active miners: 3 (fully current: 1, lagging: 2)\n"
        "\n"
        "| Profile | Current digest | Current | Legacy | Unknown | Missing | Adoption |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| image-v1 | `sha256:dd` | 1 | 0 | 1 | 1 | 33.3% |\n"
        "| text-v2 | `sha256:bb` | 2 | 1 | 0 | 0 | 66.7% |\n"
        "\n"
        "Digests are taken from the public repo verification catalog.\n"
        "\n"
        "-- The Ormas team\n"
    )


@pytest.mark.parametrize(
    "catalog, error",
    [
        ([("text-v2", {"current": "sha256:bb"})], TypeError),
        ({}, ValueError),
        ({"": {"current": "sha256:bb"}}, ValueError),
        ({"text-v2": "sha256:bb"}, TypeError),
        ({"text-v2": {"legacy": []}}, ValueError),
        ({"text-v2": {"current": "  "}}, ValueError),
        ({"text-v2": {"current": 7}}, ValueError),
        ({"text-v2": {"current": "sha256:bb", "legacy": "sha256:aa"}}, TypeError),
        ({"text-v2": {"current": "sha256:bb", "legacy": [None]}}, ValueError),
        ({"text-v2": {"current": "sha256:bb", "legacy": ["SHA256:BB"]}}, ValueError),
        ({"text-v2": {"current": "a"}, " text-v2 ": {"current": "b"}}, ValueError),
    ],
)
def test_rejects_invalid_catalog(catalog, error):
    with pytest.raises(error):
        track_catalog_digest_rollout(catalog, [])


@pytest.mark.parametrize(
    "miners, error",
    [
        ("hk-1", TypeError),
        ({"hotkey": "hk-1"}, TypeError),
        (42, TypeError),
        (["hk-1"], TypeError),
        ([{"active": True}], ValueError),
        ([{"hotkey": " "}], ValueError),
        ([{"hotkey": "hk-1"}, {"hotkey": "hk-1 "}], ValueError),
        ([{"hotkey": "hk-1", "active": "yes"}], TypeError),
        ([{"hotkey": "hk-1", "qualifications": ["text-v2"]}], TypeError),
        ([{"hotkey": "hk-1", "qualifications": {"audio-v1": "sha256:bb"}}], ValueError),
        ([{"hotkey": "hk-1", "qualifications": {"text-v2": ""}}], ValueError),
        ([{"hotkey": "hk-1", "active": False, "qualifications": {"text-v2": None}}], ValueError),
    ],
)
def test_rejects_invalid_miners(miners, error):
    with pytest.raises(error):
        track_catalog_digest_rollout(CATALOG, miners)
