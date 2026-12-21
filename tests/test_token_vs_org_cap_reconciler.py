import pytest

from subnet_upgrade_radar.token_vs_org_cap_reconciler import (
    SIGNATURE,
    CapFinding,
    OrgCap,
    RunnerTokenCap,
    parse_org_caps,
    parse_runner_tokens,
    reconcile_caps,
    render_reconcile_markdown,
)


def org(miner_id, cap, approved=True):
    return {"miner_id": miner_id, "approved": approved, "daily_claim_cap": cap}


def token(token_id, miner_id, cap):
    return {"token_id": token_id, "miner_id": miner_id, "daily_claim_cap": cap}


def test_consistent_caps_produce_no_findings():
    report = reconcile_caps(
        [org("m-1", 10), org("m-2", 6)],
        [token("t-1", "m-1", 10), token("t-2", "m-2", 4), token("t-3", "m-2", 2)],
    )
    assert report.findings == ()
    assert report.ok
    assert report.miners_checked == 2
    assert report.tokens_checked == 3
    assert report.throttled_miners == ()


def test_token_cap_below_org_cap_is_silent_throttle():
    report = reconcile_caps([org("m-1", 20)], [token("t-1", "m-1", 5)])
    assert report.findings == (
        CapFinding(
            miner_id="m-1",
            kind="silent_throttle",
            severity="error",
            org_cap=20,
            token_cap=5,
            token_ids=("t-1",),
            detail="Approved miner m-1 is throttled: runner token cap 5 is below "
            "org cap 20 (15 daily claims lost).",
        ),
    )
    assert not report.ok
    assert report.throttled_miners == ("m-1",)


def test_token_caps_are_summed_per_miner():
    report = reconcile_caps(
        [org("m-1", 10)], [token("t-b", "m-1", 3), token("t-a", "m-1", 4)]
    )
    (finding,) = report.findings
    assert finding.kind == "silent_throttle"
    assert finding.token_cap == 7
    assert finding.token_ids == ("t-a", "t-b")


def test_approved_miner_without_token_is_missing_token():
    report = reconcile_caps([org("m-1", 8)], [])
    (finding,) = report.findings
    assert finding.kind == "missing_token"
    assert finding.severity == "error"
    assert finding.token_cap == 0
    assert finding.token_ids == ()
    assert report.throttled_miners == ("m-1",)


def test_approved_miner_with_zero_org_cap_and_no_token_is_fine():
    assert reconcile_caps([org("m-1", 0)], []).findings == ()


def test_token_cap_above_org_cap_is_warning_only():
    report = reconcile_caps([org("m-1", 5)], [token("t-1", "m-1", 9)])
    (finding,) = report.findings
    assert finding.kind == "token_exceeds_org"
    assert finding.severity == "warning"
    assert report.ok
    assert report.throttled_miners == ()


def test_unapproved_miner_with_token_is_flagged():
    report = reconcile_caps([org("m-1", 5, approved=False)], [token("t-1", "m-1", 1)])
    (finding,) = report.findings
    assert finding.kind == "unapproved_token"
    assert finding.severity == "warning"
    assert report.ok


def test_unapproved_miner_without_token_is_not_throttled():
    assert reconcile_caps([org("m-1", 5, approved=False)], []).findings == ()


def test_orphan_token_has_no_org_cap():
    report = reconcile_caps([], [token("t-1", "ghost", 3)])
    (finding,) = report.findings
    assert finding.kind == "orphan_token"
    assert finding.org_cap is None
    assert finding.token_cap == 3
    assert report.ok


def test_findings_are_sorted_and_deterministic():
    orgs = [org("m-3", 10), org("m-1", 10), org("m-2", 1)]
    tokens = [token("t-9", "m-2", 4), token("t-1", "m-1", 2), token("t-5", "m-0", 1)]
    first = reconcile_caps(orgs, tokens)
    second = reconcile_caps(list(reversed(orgs)), list(reversed(tokens)))
    assert first == second
    assert [(f.miner_id, f.kind) for f in first.findings] == [
        ("m-0", "orphan_token"),
        ("m-1", "silent_throttle"),
        ("m-2", "token_exceeds_org"),
        ("m-3", "missing_token"),
    ]
    assert first.throttled_miners == ("m-1", "m-3")


def test_ids_are_stripped():
    report = reconcile_caps([org(" m-1 ", 3)], [token(" t-1", "m-1 ", 3)])
    assert report.findings == ()


def test_parse_helpers_return_typed_records():
    assert parse_org_caps([org("m-1", 2)]) == {"m-1": OrgCap("m-1", True, 2)}
    assert parse_runner_tokens([token("t-1", "m-1", 2)]) == [RunnerTokenCap("t-1", "m-1", 2)]


@pytest.mark.parametrize(
    "record, message",
    [
        ({"approved": True, "daily_claim_cap": 1}, "miner_id must be a non-blank string"),
        (org("  ", 1), "miner_id must be a non-blank string"),
        (org(7, 1), "miner_id must be a non-blank string"),
        ({"miner_id": "m-1", "daily_claim_cap": 1}, "approved must be a bool"),
        (org("m-1", 1, approved="yes"), "approved must be a bool"),
        (org("m-1", -1), "daily_claim_cap must be >= 0"),
        (org("m-1", 1.5), "daily_claim_cap must be an int"),
        (org("m-1", True), "daily_claim_cap must be an int"),
        (org("m-1", None), "daily_claim_cap must be an int"),
        ("m-1", "expected a mapping"),
    ],
)
def test_invalid_org_caps_raise(record, message):
    with pytest.raises(ValueError, match=message):
        reconcile_caps([record], [])


@pytest.mark.parametrize(
    "record, message",
    [
        ({"miner_id": "m-1", "daily_claim_cap": 1}, "token_id must be a non-blank string"),
        (token("t-1", "", 1), "miner_id must be a non-blank string"),
        (token("t-1", "m-1", -3), "daily_claim_cap must be >= 0"),
        (token("t-1", "m-1", "5"), "daily_claim_cap must be an int"),
        (None, "expected a mapping"),
    ],
)
def test_invalid_runner_tokens_raise(record, message):
    with pytest.raises(ValueError, match=message):
        reconcile_caps([org("m-1", 1)], [record])


def test_duplicate_ids_raise():
    with pytest.raises(ValueError, match="duplicate miner_id 'm-1'"):
        reconcile_caps([org("m-1", 1), org("m-1", 2)], [])
    with pytest.raises(ValueError, match="duplicate token_id 't-1'"):
        reconcile_caps([org("m-1", 2)], [token("t-1", "m-1", 1), token("t-1", "m-1", 1)])


def test_render_markdown_with_findings():
    report = reconcile_caps(
        [org("m-1", 10), org("m-2", 4)],
        [token("t-1", "m-1", 6), token("t-2", "ghost", 2)],
    )
    assert render_reconcile_markdown(report) == (
        "# Org cap vs runner token cap reconciliation\n"
        "\n"
        "Status: **FAIL** (2 miners, 2 runner tokens, 3 findings)\n"
        "\n"
        "| Miner | Kind | Severity | Org cap | Token cap | Tokens |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| ghost | orphan_token | warning | - | 2 | t-2 |\n"
        "| m-1 | silent_throttle | error | 10 | 6 | t-1 |\n"
        "| m-2 | missing_token | error | 4 | 0 | - |\n"
        "\n"
        "-- The Ormas team\n"
    )


def test_render_markdown_clean_report():
    text = render_reconcile_markdown(reconcile_caps([org("m-1", 1)], [token("t-1", "m-1", 1)]))
    assert "Status: **PASS**" in text
    assert "No cap mismatches found." in text
    assert text.endswith(f"-- {SIGNATURE}\n")
    assert SIGNATURE == "The Ormas team"
