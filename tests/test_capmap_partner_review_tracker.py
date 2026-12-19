import dataclasses

import pytest

from subnet_upgrade_radar.capability_map.partner_review_tracker import (
    STATUSES,
    CorrectionTicket,
    PartnerReviewRecord,
    ReviewStatusRow,
    compute_review_status,
    render_review_board_md,
)

NOW = "2026-12-19T12:00:00Z"


def _ticket(ticket_id="T-1", resolved_at=None, opened_at="2026-12-01T00:00:00Z"):
    return CorrectionTicket(ticket_id, "capabilities", opened_at, resolved_at)


def test_stages_pass_through_when_current():
    records = [
        PartnerReviewRecord("chutes", "Rayon Labs", 64, "draft"),
        PartnerReviewRecord("targon", "Manifold Labs", 4, "invited"),
        PartnerReviewRecord("apex", "Macrocosmos", 1, "reviewed", "2026-12-09T12:00:00Z"),
        PartnerReviewRecord("dojo", "Tensorplex", 52, "disputed", corrections=(_ticket(),)),
        PartnerReviewRecord("gradients", "Rayon Labs", 56, "verified", "2026-11-19T12:00:00Z"),
    ]
    summary = compute_review_status(records, now_iso=NOW)
    assert [(row.subnet_uid, row.status) for row in summary.rows] == [
        (1, "reviewed"),
        (4, "invited"),
        (52, "disputed"),
        (56, "verified"),
        (64, "draft"),
    ]
    assert summary.generated_at == NOW
    assert summary.rows[0] == ReviewStatusRow(
        listing_id="apex",
        organization="Macrocosmos",
        subnet_uid=1,
        stage="reviewed",
        status="reviewed",
        open_ticket_ids=(),
        signed_off_at="2026-12-09T12:00:00Z",
        age_days=10,
    )
    assert summary.counts() == {
        "draft": 1,
        "invited": 1,
        "reviewed": 1,
        "disputed": 1,
        "verified": 1,
        "expired": 0,
    }


def test_stale_sign_off_expires_after_threshold():
    on_limit = PartnerReviewRecord("a", "Org A", 1, "verified", "2026-09-20T12:00:00Z")
    past_limit = PartnerReviewRecord("b", "Org B", 2, "verified", "2026-09-20T11:59:59Z")
    reviewed = PartnerReviewRecord("c", "Org C", 3, "reviewed", "2025-01-01T00:00:00Z")
    summary = compute_review_status([on_limit, past_limit, reviewed], now_iso=NOW)
    assert [row.status for row in summary.rows] == ["verified", "expired", "expired"]
    assert summary.rows[0].age_days == 90
    assert [row.listing_id for row in summary.with_status("expired")] == ["b", "c"]


def test_custom_stale_threshold():
    record = PartnerReviewRecord("a", "Org A", 1, "verified", "2026-12-17T12:00:00Z")
    assert compute_review_status([record], now_iso=NOW, stale_after_days=1).rows[0].status == "expired"
    assert compute_review_status([record], now_iso=NOW, stale_after_days=2).rows[0].status == "verified"


def test_draft_and_invited_never_expire():
    records = [
        PartnerReviewRecord("a", "Org A", 1, "draft"),
        PartnerReviewRecord("b", "Org B", 2, "invited", "2020-01-01T00:00:00Z"),
    ]
    summary = compute_review_status(records, now_iso=NOW, stale_after_days=0)
    assert [row.status for row in summary.rows] == ["draft", "invited"]


def test_open_correction_disputes_sign_off_even_when_expired():
    record = PartnerReviewRecord(
        "a",
        "Org A",
        7,
        "verified",
        "2025-01-01T00:00:00Z",
        corrections=(_ticket("T-2"), _ticket("T-1"), _ticket("T-0", resolved_at="2026-12-02T00:00:00Z")),
    )
    row = compute_review_status([record], now_iso=NOW).rows[0]
    assert row.status == "disputed"
    assert row.stage == "verified"
    assert row.open_ticket_ids == ("T-1", "T-2")


def test_resolved_corrections_do_not_dispute():
    record = PartnerReviewRecord(
        "a", "Org A", 7, "reviewed", "2026-12-10T00:00:00Z",
        corrections=[_ticket(resolved_at="2026-12-05T00:00:00Z")],
    )
    assert isinstance(record.corrections, tuple)
    row = compute_review_status([record], now_iso=NOW).rows[0]
    assert row.status == "reviewed"
    assert row.open_ticket_ids == ()


def test_rows_sorted_deterministically_regardless_of_input_order():
    records = [
        PartnerReviewRecord("z", "Org B", 3, "draft"),
        PartnerReviewRecord("y", "Org A", 3, "draft"),
        PartnerReviewRecord("x", "Org A", 3, "invited"),
        PartnerReviewRecord("w", "Org C", 0, "draft"),
    ]
    forward = compute_review_status(records, now_iso=NOW)
    backward = compute_review_status(list(reversed(records)), now_iso=NOW)
    assert forward == backward
    assert [row.listing_id for row in forward.rows] == ["w", "x", "y", "z"]
    assert render_review_board_md(forward) == render_review_board_md(backward)


def test_timestamps_normalised_to_utc():
    record = PartnerReviewRecord("a", "Org A", 1, "verified", "2026-12-19T14:00:00+02:00")
    summary = compute_review_status([record], now_iso="2026-12-19T12:00:00")
    assert summary.generated_at == NOW
    assert summary.rows[0].signed_off_at == NOW
    assert summary.rows[0].age_days == 0


def test_empty_records():
    summary = compute_review_status([], now_iso=NOW)
    assert summary.rows == ()
    assert summary.counts() == dict.fromkeys(STATUSES, 0)
    board = render_review_board_md(summary)
    assert board.endswith("_No listings tracked._\n")
    assert "| Subnet |" not in board


def test_render_board_matrix():
    records = [
        PartnerReviewRecord("apex", "Macrocosmos", 1, "verified", "2026-12-09T12:00:00Z"),
        PartnerReviewRecord("dojo", "Tensor|plex", 52, "reviewed", "2026-12-09T12:00:00Z",
                            corrections=(_ticket("T-9"),)),
        PartnerReviewRecord("chutes", "Rayon Labs", 64, "draft"),
    ]
    board = render_review_board_md(compute_review_status(records, now_iso=NOW))
    assert board == (
        "# Capability Map partner review board\n"
        "\n"
        "Generated: 2026-12-19T12:00:00Z · sign-offs expire after 90 day(s)\n"
        "\n"
        "| Status | Listings |\n"
        "| --- | ---: |\n"
        "| draft | 1 |\n"
        "| invited | 0 |\n"
        "| reviewed | 0 |\n"
        "| disputed | 1 |\n"
        "| verified | 1 |\n"
        "| expired | 0 |\n"
        "\n"
        "| Subnet | Organization | Listing | Stage | Status | Open corrections | Signed off | Age (days) |\n"
        "| ---: | --- | --- | --- | --- | --- | --- | ---: |\n"
        "| SN1 | Macrocosmos | apex | verified | verified | - | 2026-12-09T12:00:00Z | 10 |\n"
        "| SN52 | Tensor\\|plex | dojo | reviewed | disputed | T-9 | 2026-12-09T12:00:00Z | 10 |\n"
        "| SN64 | Rayon Labs | chutes | draft | draft | - | - | - |\n"
    )


def test_records_have_no_personal_name_fields():
    fields = {field.name for field in dataclasses.fields(PartnerReviewRecord)}
    fields |= {field.name for field in dataclasses.fields(CorrectionTicket)}
    fields |= {field.name for field in dataclasses.fields(ReviewStatusRow)}
    assert not any(token in name for name in fields for token in ("name", "person", "reviewer", "author"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"listing_id": ""},
        {"organization": "  "},
        {"subnet_uid": -1},
        {"subnet_uid": True},
        {"subnet_uid": "1"},
        {"stage": "approved"},
        {"stage": "verified"},
        {"stage": "reviewed"},
        {"signed_off_at": "yesterday"},
        {"corrections": (_ticket("T-1"), _ticket("T-1"))},
    ],
)
def test_invalid_records_rejected(kwargs):
    base = {"listing_id": "a", "organization": "Org A", "subnet_uid": 1}
    with pytest.raises(ValueError):
        PartnerReviewRecord(**{**base, **kwargs})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ticket_id": ""},
        {"field": ""},
        {"opened_at": "not-a-date"},
        {"resolved_at": "2026-11-30T00:00:00Z"},
    ],
)
def test_invalid_tickets_rejected(kwargs):
    base = {"ticket_id": "T-1", "field": "capabilities", "opened_at": "2026-12-01T00:00:00Z"}
    with pytest.raises(ValueError):
        CorrectionTicket(**{**base, **kwargs})


def test_duplicate_listing_ids_rejected():
    records = [PartnerReviewRecord("a", "Org A", 1), PartnerReviewRecord("a", "Org B", 2)]
    with pytest.raises(ValueError, match="duplicate listing id"):
        compute_review_status(records, now_iso=NOW)


def test_future_timestamps_rejected():
    future_sign_off = PartnerReviewRecord("a", "Org A", 1, "verified", "2026-12-20T00:00:00Z")
    with pytest.raises(ValueError, match="signed off after"):
        compute_review_status([future_sign_off], now_iso=NOW)
    future_ticket = PartnerReviewRecord(
        "b", "Org B", 2, "disputed", corrections=(_ticket(opened_at="2027-01-01T00:00:00Z"),)
    )
    with pytest.raises(ValueError, match="opened after"):
        compute_review_status([future_ticket], now_iso=NOW)


@pytest.mark.parametrize("days", [-1, 1.5, True])
def test_invalid_stale_threshold_rejected(days):
    with pytest.raises(ValueError):
        compute_review_status([], now_iso=NOW, stale_after_days=days)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        compute_review_status([], now_iso="soon")
    with pytest.raises(TypeError):
        compute_review_status([{"listing_id": "a"}], now_iso=NOW)
