import dataclasses
import json
from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.secret_rotation_lead_time_check import (
    MAX_HISTORY,
    MAX_LEAD_SECONDS,
    STATUSES,
    STATUS_EXPIRED,
    STATUS_OK,
    STATUS_RENEWAL_DUE,
    STATUS_RENEWAL_WINDOW,
    SUMMARY_STATUSES,
    CredentialKind,
    CredentialRecord,
    RotationSummary,
    SecretRotationStatus,
    check_secret_rotation_lead_time,
    check_secret_rotation_lead_time_many,
    summarize_rotation_statuses,
)

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
DAY = 24 * 60 * 60
API_TOKEN_LEAD = 7 * DAY
CREDENTIAL_LEAD = 14 * DAY


def make_record(name="public-repo-ci-token", kind="api_token", delta=timedelta(days=3), **extra):
    return CredentialRecord(name=name, kind=kind, expires_at=NOW + delta, **extra)


def check_one(record, **kwargs):
    kwargs.setdefault("now", NOW)
    [status] = check_secret_rotation_lead_time([record], **kwargs)
    return status


# --- CredentialKind ---------------------------------------------------------

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("api_token", CredentialKind.API_TOKEN),
        (CredentialKind.API_TOKEN, CredentialKind.API_TOKEN),
        ("API-KEY", CredentialKind.API_TOKEN),
        ("access token", CredentialKind.API_TOKEN),
        ("  Bearer_Token ", CredentialKind.API_TOKEN),
        ("PAT", CredentialKind.API_TOKEN),
        ("credential", CredentialKind.CREDENTIAL),
        (CredentialKind.CREDENTIAL, CredentialKind.CREDENTIAL),
        ("Signing-Key", CredentialKind.CREDENTIAL),
        ("private key", CredentialKind.CREDENTIAL),
        ("PASSPHRASE", CredentialKind.CREDENTIAL),
    ],
)
def test_kind_spellings_normalise_to_canonical_values(raw, expected):
    assert CredentialKind.from_value(raw) is expected


def test_kind_is_a_string_enum():
    assert CredentialKind.API_TOKEN == "api_token"
    assert CredentialKind.CREDENTIAL == "credential"
    assert [k.value for k in CredentialKind] == ["api_token", "credential"]


@pytest.mark.parametrize("raw", ["widget", "", "   ", "api token-ish"])
def test_unknown_kind_is_rejected_without_echoing_the_value(raw):
    with pytest.raises(ValueError) as excinfo:
        CredentialKind.from_value(raw)
    assert "not a recognised credential kind" in str(excinfo.value)
    if raw.strip():
        assert raw not in str(excinfo.value)


@pytest.mark.parametrize("raw", [None, 5, ["token"]])
def test_non_string_kind_reports_type_name(raw):
    with pytest.raises(ValueError, match="got " + type(raw).__name__):
        CredentialKind.from_value(raw)


# --- CredentialRecord parsing -------------------------------------------------

def test_record_normalises_kind_and_expiry_to_aware_utc():
    record = CredentialRecord(
        name=" public-repo-deploy-key ",
        kind="Signing-Key",
        expires_at="2026-12-24T12:00:00Z",
    )
    assert record.name == "public-repo-deploy-key"
    assert record.kind is CredentialKind.CREDENTIAL
    assert record.expires_at == datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    assert record.expires_at.tzinfo is not None
    assert record.renewal_lead_seconds is None
    assert record.last_rotated_at is None
    assert record.notes is None


def test_naive_datetime_is_read_as_utc():
    naive = datetime(2026, 12, 24, 12, 0)
    record = CredentialRecord("private-repo-token", "token", naive)
    assert record.expires_at == datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


def test_offset_datetime_is_converted_to_utc():
    plus_two = timezone(timedelta(hours=2))
    record = CredentialRecord("private-repo-token", "token", datetime(2026, 12, 24, 14, 0, tzinfo=plus_two))
    assert record.expires_at == datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    assert record.expires_at.utcoffset() == timedelta(0)


def test_iso_strings_accept_z_suffix_and_offsets():
    z = CredentialRecord("a", "token", "2026-12-24T12:00:00Z")
    lower = CredentialRecord("b", "token", "2026-12-24t12:00:00z")
    offset = CredentialRecord("c", "token", "2026-12-24T14:00:00+02:00")
    for record in (z, lower, offset):
        assert record.expires_at == datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


def test_epoch_seconds_milliseconds_and_microseconds_agree():
    target = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    seconds = int(target.timestamp())
    by_seconds = CredentialRecord("s", "token", seconds)
    by_millis = CredentialRecord("m", "token", seconds * 1000)
    by_micros = CredentialRecord("u", "token", seconds * 1_000_000)
    assert by_seconds.expires_at == target
    assert by_millis.expires_at == target
    assert by_micros.expires_at == target


def test_float_epoch_keeps_sub_second_precision_as_utc():
    target = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    record = CredentialRecord("f", "token", target.timestamp() + 0.25)
    assert record.expires_at == target + timedelta(milliseconds=250)


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_timestamp_strings_are_rejected(value):
    with pytest.raises(ValueError, match="expires_at must be a non-empty ISO 8601 timestamp"):
        CredentialRecord("a", "token", value)


@pytest.mark.parametrize("value", ["not-a-time", "2026-13-40T99:00:00Z", "2026/12/24 12:00"])
def test_malformed_timestamp_strings_are_rejected(value):
    with pytest.raises(ValueError, match="expires_at is not a valid ISO 8601 timestamp"):
        CredentialRecord("a", "token", value)


def test_date_only_iso_string_is_midnight_utc():
    record = CredentialRecord("a", "token", "2026-12-24")
    assert record.expires_at == datetime(2026, 12, 24, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("value", [True, False, None, [], {"at": 1}])
def test_non_datetime_like_expiry_is_rejected(value):
    with pytest.raises(ValueError, match="expires_at must be an ISO 8601 string, datetime or epoch"):
        CredentialRecord("a", "token", value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_epoch_is_rejected(value):
    with pytest.raises(ValueError, match="expires_at epoch must be finite"):
        CredentialRecord("a", "token", value)


@pytest.mark.parametrize("value", [1e30, 10**25])
def test_out_of_range_epoch_is_rejected(value):
    with pytest.raises(ValueError, match="expires_at epoch is out of range"):
        CredentialRecord("a", "token", value)


@pytest.mark.parametrize("name", ["", "   ", "multi\nline", "carriage\rreturn", "x" * 129])
def test_invalid_names_are_rejected(name):
    with pytest.raises(ValueError, match="name must be"):
        CredentialRecord(name, "token", NOW)


def test_non_string_name_is_rejected():
    with pytest.raises(ValueError, match="name must be a non-empty string, got int"):
        CredentialRecord(42, "token", NOW)


def test_name_at_the_128_character_limit_is_accepted():
    record = CredentialRecord("x" * 128, "token", NOW)
    assert len(record.name) == 128


@pytest.mark.parametrize("lead", [-1, MAX_LEAD_SECONDS + 1, 1.5, "60", True])
def test_invalid_renewal_lead_is_rejected(lead):
    with pytest.raises(ValueError, match="renewal_lead_seconds must be"):
        make_record(renewal_lead_seconds=lead)


def test_zero_renewal_lead_is_accepted_and_disables_the_window():
    status = check_one(make_record(delta=timedelta(seconds=1), renewal_lead_seconds=0))
    assert status.status == STATUS_OK
    assert status.renewal_lead_seconds == 0
    assert status.in_renewal_window is False


def test_last_rotated_at_after_expiry_is_rejected():
    with pytest.raises(ValueError, match="last_rotated_at must not be after expires_at"):
        make_record(last_rotated_at=NOW + timedelta(days=10))


def test_last_rotated_at_equal_to_expiry_is_accepted():
    record = make_record(delta=timedelta(days=3), last_rotated_at=NOW + timedelta(days=3))
    assert record.last_rotated_at == record.expires_at


def test_last_rotated_at_is_normalised_to_utc():
    record = make_record(delta=timedelta(days=3), last_rotated_at="2026-12-20T13:00:00+01:00")
    assert record.last_rotated_at == datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("notes", ["line\nbreak", "line\rbreak", "x" * 201])
def test_invalid_notes_are_rejected(notes):
    with pytest.raises(ValueError, match="notes must be"):
        make_record(notes=notes)


def test_non_string_notes_are_rejected():
    with pytest.raises(ValueError, match="notes must be a string, got int"):
        make_record(notes=7)


def test_notes_at_the_200_character_limit_are_accepted():
    record = make_record(notes="n" * 200)
    assert len(record.notes) == 200


def test_record_is_frozen():
    record = make_record()
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.name = "renamed"


# --- Status classification ----------------------------------------------------

def test_status_constants_are_ordered_and_complete():
    assert STATUSES == (
        STATUS_EXPIRED,
        STATUS_RENEWAL_DUE,
        STATUS_RENEWAL_WINDOW,
        STATUS_OK,
    )
    assert SUMMARY_STATUSES == (STATUS_EXPIRED, STATUS_RENEWAL_DUE, STATUS_RENEWAL_WINDOW)


def test_expired_credential_is_flagged():
    status = check_one(make_record(delta=timedelta(hours=-1)))
    assert isinstance(status, SecretRotationStatus)
    assert status.status == STATUS_EXPIRED
    assert status.expired is True
    assert status.in_renewal_window is False
    assert status.requires_action is True
    assert status.seconds_remaining == 0
    assert status.expires_in == "expired"
    assert status.severity == 0


@pytest.mark.parametrize("delta", [timedelta(0), timedelta(seconds=-1), timedelta(days=-365)])
def test_expiry_at_or_before_now_counts_as_expired(delta):
    status = check_one(make_record(kind="credential", delta=delta))
    assert status.status == STATUS_EXPIRED
    assert status.seconds_remaining == 0


def test_api_token_inside_urgent_half_of_window_is_renewal_due():
    status = check_one(make_record(kind="api_token", delta=timedelta(days=2)))
    assert status.status == STATUS_RENEWAL_DUE
    assert status.expired is False
    assert status.in_renewal_window is True
    assert status.requires_action is True
    assert status.seconds_remaining == 2 * DAY
    assert status.expires_in == "2d"
    assert status.renewal_lead_seconds == API_TOKEN_LEAD
    assert status.severity == 1


def test_credential_inside_urgent_half_of_window_is_renewal_due():
    status = check_one(make_record(kind="credential", delta=timedelta(days=5)))
    assert status.status == STATUS_RENEWAL_DUE
    assert status.renewal_lead_seconds == CREDENTIAL_LEAD


def test_status_boundaries_for_a_default_credential_window():
    lead = CREDENTIAL_LEAD
    due_threshold = lead // 2
    cases = [
        (timedelta(seconds=lead + 1), STATUS_OK, False),
        (timedelta(seconds=lead), STATUS_RENEWAL_WINDOW, True),
        (timedelta(seconds=due_threshold), STATUS_RENEWAL_WINDOW, True),
        (timedelta(seconds=due_threshold - 1), STATUS_RENEWAL_DUE, True),
        (timedelta(seconds=1), STATUS_RENEWAL_DUE, True),
        (timedelta(0), STATUS_EXPIRED, False),
    ]
    for delta, expected_status, in_window in cases:
        status = check_one(make_record(kind="credential", delta=delta))
        assert status.status == expected_status, delta
        assert status.in_renewal_window is in_window, delta


def test_credential_just_outside_window_is_ok():
    status = check_one(make_record(kind="credential", delta=timedelta(seconds=CREDENTIAL_LEAD + 1)))
    assert status.status == STATUS_OK
    assert status.expired is False
    assert status.in_renewal_window is False
    assert status.requires_action is False
    assert status.severity == 3


def test_per_credential_lead_overrides_the_kind_default():
    record = make_record(
        kind="credential",
        delta=timedelta(days=3),
        renewal_lead_seconds=2 * DAY,
    )
    status = check_one(record)
    assert status.renewal_lead_seconds == 2 * DAY
    assert status.status == STATUS_OK
    assert status.in_renewal_window is False


def test_per_credential_lead_can_widen_the_window():
    record = make_record(
        kind="api_token",
        delta=timedelta(days=20),
        renewal_lead_seconds=30 * DAY,
    )
    status = check_one(record)
    assert status.renewal_lead_seconds == 30 * DAY
    assert status.status == STATUS_RENEWAL_WINDOW
    assert status.in_renewal_window is True


@pytest.mark.parametrize(
    ("fraction", "expected"),
    [
        (0.5, STATUS_RENEWAL_WINDOW),  # urgent slice < 500s; 900s remains
        (0.95, STATUS_RENEWAL_DUE),  # urgent slice < 950s; 900s remains
        (0.901, STATUS_RENEWAL_DUE),  # urgent slice < 901s; 900s remains
        (0.9, STATUS_RENEWAL_WINDOW),  # urgent slice < 900s; 900s is not below
        (1.0, STATUS_RENEWAL_WINDOW),  # no urgent slice at all
    ],
)
def test_due_soon_fraction_moves_the_urgent_threshold(fraction, expected):
    # 900 seconds remaining inside a 1000-second window.
    record = make_record(delta=timedelta(seconds=900), renewal_lead_seconds=1000)
    status = check_one(record, due_soon_fraction=fraction)
    assert status.status == expected


def test_remaining_seconds_are_truncated_to_whole_seconds():
    record = make_record(delta=timedelta(seconds=90, milliseconds=900))
    status = check_one(record)
    assert status.seconds_remaining == 90
    assert status.expires_in == "1m 30s"


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (timedelta(days=3), "3d"),
        (timedelta(days=3, hours=4, minutes=5, seconds=6), "3d 4h 5m 6s"),
        (timedelta(hours=2), "2h"),
        (timedelta(minutes=45), "45m"),
        (timedelta(seconds=59), "59s"),
        (timedelta(milliseconds=500), "0s"),
    ],
)
def test_expires_in_formats_compact_durations(delta, expected):
    status = check_one(make_record(delta=delta), now="2026-12-21T12:00:00Z")
    assert status.expires_in == expected


# --- Recommendation text and rotation history ---------------------------------

def test_expired_recommendation_with_unknown_rotation_time():
    status = check_one(make_record(delta=timedelta(minutes=-5)))
    assert status.recommendation == (
        "expired; rotate now (rotation time unknown; record it once rotated)"
    )
    assert status.history_entries == 0
    assert status.last_rotated_at is None


def test_renewal_due_recommendation_with_unknown_rotation_time():
    status = check_one(make_record(kind="api_token", delta=timedelta(days=2)))
    assert status.recommendation == (
        "inside renewal window (7d); rotate within 2d "
        "(rotation time unknown; record it once rotated)"
    )


def test_renewal_window_recommendation_with_unknown_rotation_time():
    status = check_one(make_record(kind="api_token", delta=timedelta(days=6)))
    assert status.status == STATUS_RENEWAL_WINDOW
    assert status.recommendation == (
        "inside renewal window (7d); 6d left "
        "(rotation time unknown; record it once rotated)"
    )


def test_ok_recommendation_counts_down_to_the_next_window():
    status = check_one(make_record(kind="api_token", delta=timedelta(days=30)))
    assert status.status == STATUS_OK
    assert status.recommendation == (
        "outside renewal window; next rotation due in 23d "
        "(rotation time unknown; record it once rotated)"
    )


def test_history_entries_are_capped_and_reported_in_the_recommendation():
    status = check_one(
        make_record(
            kind="api_token",
            delta=timedelta(days=2),
            last_rotated_at=NOW - timedelta(days=20),  # 22-day rotation span
        )
    )
    assert status.history_entries == MAX_HISTORY
    assert status.last_rotated_at == "2026-12-01T12:00:00Z"
    assert status.recommendation == (
        "inside renewal window (7d); rotate within 2d "
        "(keep the last 8 rotation entries in your rotation log)"
    )


def test_history_entries_count_whole_days_of_a_short_rotation_span():
    status = check_one(
        make_record(
            kind="api_token",
            delta=timedelta(days=2),
            last_rotated_at=NOW - timedelta(days=1),  # 3-day rotation span
        )
    )
    assert status.history_entries == 3
    assert status.recommendation == (
        "inside renewal window (7d); rotate within 2d "
        "(keep the last 3 rotation entries in your rotation log)"
    )


def test_single_history_entry_uses_singular_wording():
    # Rotated 26 hours before expiry: one whole day of rotation span.
    status = check_one(
        make_record(
            delta=timedelta(days=3),
            last_rotated_at=NOW + timedelta(days=3) - timedelta(hours=26),
        )
    )
    assert status.history_entries == 1
    assert "(keep the last 1 rotation entry in your rotation log)" in status.recommendation


def test_history_entries_scale_with_whole_days_of_rotation_span():
    expiry = NOW + timedelta(days=30)
    cases = [
        (expiry - timedelta(hours=1), 1),  # under a day still asks for one entry
        (expiry - timedelta(days=2), 2),
        (expiry - timedelta(days=5, hours=23), 5),  # partial days are truncated
        (expiry - timedelta(days=MAX_HISTORY + 10), MAX_HISTORY),
        (expiry, 1),  # zero-length span
    ]
    for rotated_at, expected in cases:
        record = CredentialRecord(
            "private-repo-deploy-key",
            "credential",
            expires_at=expiry,
            last_rotated_at=rotated_at,
        )
        status = check_one(record)
        assert status.history_entries == expected, rotated_at


# --- Ordering and determinism -------------------------------------------------

def mixed_records():
    return [
        make_record("gamma-ok", "credential", timedelta(days=90)),
        make_record("beta-due", "api_token", timedelta(days=2)),
        make_record("alpha-due", "api_token", timedelta(days=1)),
        make_record("epsilon-window", "credential", timedelta(days=10)),
        make_record("delta-window", "credential", timedelta(days=10)),
        make_record("zeta-expired", "secret", timedelta(hours=-2)),
        make_record("eta-expired", "secret", timedelta(hours=-1)),
    ]


def test_results_are_sorted_by_urgency_then_remaining_time_then_name():
    statuses = check_secret_rotation_lead_time(mixed_records(), now=NOW)
    assert [s.name for s in statuses] == [
        "eta-expired",  # expired, fewer seconds past (seconds_remaining is 0 for both, so name breaks the tie)
        "zeta-expired",
        "alpha-due",
        "beta-due",
        "delta-window",
        "epsilon-window",
        "gamma-ok",
    ]
    assert [s.status for s in statuses] == [
        STATUS_EXPIRED,
        STATUS_EXPIRED,
        STATUS_RENEWAL_DUE,
        STATUS_RENEWAL_DUE,
        STATUS_RENEWAL_WINDOW,
        STATUS_RENEWAL_WINDOW,
        STATUS_OK,
    ]


def test_input_order_does_not_change_the_result():
    records = mixed_records()
    forward = check_secret_rotation_lead_time(records, now=NOW)
    reverse = check_secret_rotation_lead_time(list(reversed(records)), now=NOW)
    assert forward == reverse


def test_repeated_calls_are_deterministic():
    records = mixed_records()
    first = check_secret_rotation_lead_time(records, now=NOW)
    second = check_secret_rotation_lead_time(records, now=NOW)
    assert first == second
    assert [s.to_dict() for s in first] == [s.to_dict() for s in second]


def test_now_accepts_iso_string_naive_datetime_and_epoch():
    record = make_record(delta=timedelta(days=2))
    by_datetime = check_secret_rotation_lead_time([record], now=NOW)
    by_string = check_secret_rotation_lead_time([record], now="2026-12-21T12:00:00Z")
    by_naive = check_secret_rotation_lead_time([record], now=datetime(2026, 12, 21, 12, 0))
    by_epoch = check_secret_rotation_lead_time([record], now=int(NOW.timestamp()))
    assert by_datetime == by_string == by_naive == by_epoch


def test_now_offset_is_converted_to_utc():
    record = make_record(delta=timedelta(days=2))
    by_offset = check_secret_rotation_lead_time([record], now="2026-12-21T14:00:00+02:00")
    assert by_offset == check_secret_rotation_lead_time([record], now=NOW)


def test_bool_now_is_rejected():
    with pytest.raises(ValueError, match="now must be an ISO 8601 string, datetime or epoch"):
        check_secret_rotation_lead_time([], now=True)


def test_malformed_now_is_rejected_without_echoing_it():
    with pytest.raises(ValueError, match="now is not a valid ISO 8601 timestamp"):
        check_secret_rotation_lead_time([], now="hidden-value")


def test_empty_input_returns_empty_list():
    assert check_secret_rotation_lead_time([], now=NOW) == []
    assert check_secret_rotation_lead_time(iter(()), now=NOW) == []


# --- Input validation in the checkers -----------------------------------------

def test_mapping_items_are_accepted_like_records():
    items = [
        {"name": "public-repo-ci-token", "kind": "API_TOKEN", "expires_at": "2026-12-23T12:00:00Z"},
        {
            "name": "private-repo-deploy-key",
            "kind": "signing-key",
            "expires_at": NOW + timedelta(days=20),
            "renewal_lead_seconds": 15 * DAY,
            "last_rotated_at": "2026-12-01T12:00:00Z",
            "notes": "rotated by the release checklist",
        },
    ]
    statuses = check_secret_rotation_lead_time(items, now=NOW)
    assert [s.to_dict() for s in statuses] == [
        s.to_dict()
        for s in check_secret_rotation_lead_time(
            [CredentialRecord(**item) for item in items], now=NOW
        )
    ]


def test_mapping_with_unknown_key_names_the_key():
    item = {"name": "a", "kind": "token", "expires_at": NOW, "expires": NOW}
    with pytest.raises(ValueError, match="unexpected keys: expires"):
        check_secret_rotation_lead_time([item], now=NOW)


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({"kind": "token", "expires_at": NOW}, "missing keys: name"),
        ({"name": "a", "expires_at": NOW}, "missing keys: kind"),
        ({"name": "a", "kind": "token"}, "missing keys: expires_at"),
    ],
)
def test_mapping_with_missing_key_names_the_key(item, message):
    with pytest.raises(ValueError, match=message):
        check_secret_rotation_lead_time([item], now=NOW)


def test_invalid_item_is_reported_with_its_index():
    records = [make_record("a"), "not-a-record"]
    with pytest.raises(ValueError, match="credential #1: credential must be a CredentialRecord or mapping"):
        check_secret_rotation_lead_time(records, now=NOW)


def test_invalid_record_field_is_reported_with_its_index():
    records = [make_record("a"), {"name": "b", "kind": "widget", "expires_at": NOW}]
    with pytest.raises(ValueError) as excinfo:
        check_secret_rotation_lead_time(records, now=NOW)
    assert str(excinfo.value).startswith("credential #1: kind is not a recognised credential kind")
    assert "widget" not in str(excinfo.value)


def test_duplicate_names_are_rejected():
    records = [make_record("same-name"), make_record(" same-name ")]
    with pytest.raises(ValueError, match="duplicate credential name: same-name"):
        check_secret_rotation_lead_time(records, now=NOW)


@pytest.mark.parametrize("bad", [None, "name=value", b"raw", {"name": "a", "kind": "token", "expires_at": NOW}])
def test_non_iterable_credentials_are_rejected(bad):
    with pytest.raises(ValueError, match="credentials must be an iterable"):
        check_secret_rotation_lead_time(bad, now=NOW)


def test_non_iterable_object_is_rejected():
    with pytest.raises(ValueError, match="credentials must be an iterable"):
        check_secret_rotation_lead_time(42, now=NOW)


@pytest.mark.parametrize("fraction", [0, 0.0, -0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_due_soon_fraction_is_rejected(fraction):
    with pytest.raises(ValueError, match="due_soon_fraction must be"):
        check_secret_rotation_lead_time([], now=NOW, due_soon_fraction=fraction)


# --- Configured default leads --------------------------------------------------

def test_many_with_no_override_matches_the_plain_checker():
    records = mixed_records()
    assert check_secret_rotation_lead_time_many(records, now=NOW) == (
        check_secret_rotation_lead_time(records, now=NOW)
    )


def test_scalar_default_renewal_lead_applies_to_every_kind():
    records = [
        make_record("token", "api_token", timedelta(days=10)),
        make_record("secret", "credential", timedelta(days=10)),
    ]
    statuses = check_secret_rotation_lead_time_many(records, now=NOW, default_renewal_lead=4 * DAY)
    assert [s.status for s in statuses] == [STATUS_OK, STATUS_OK]
    assert {s.renewal_lead_seconds for s in statuses} == {4 * DAY}


def test_mapping_default_renewal_lead_only_changes_named_kinds():
    records = [
        make_record("token", "api_token", timedelta(days=10)),
        make_record("secret", "credential", timedelta(days=10)),
    ]
    statuses = check_secret_rotation_lead_time_many(
        records, now=NOW, default_renewal_lead={"api_token": 12 * DAY}
    )
    by_name = {s.name: s for s in statuses}
    assert by_name["token"].renewal_lead_seconds == 12 * DAY
    assert by_name["token"].status == STATUS_RENEWAL_WINDOW
    assert by_name["secret"].renewal_lead_seconds == CREDENTIAL_LEAD
    assert by_name["secret"].status == STATUS_RENEWAL_WINDOW


def test_mapping_default_accepts_kind_aliases_and_enum_keys():
    records = [make_record("secret", "credential", timedelta(days=1))]
    by_alias = check_secret_rotation_lead_time_many(
        records, now=NOW, default_renewal_lead={"private-key": 2 * DAY}
    )
    by_enum = check_secret_rotation_lead_time_many(
        records, now=NOW, default_renewal_lead={CredentialKind.CREDENTIAL: 2 * DAY}
    )
    assert by_alias == by_enum
    assert by_alias[0].renewal_lead_seconds == 2 * DAY


def test_mapping_default_rejects_two_keys_that_alias_the_same_kind():
    with pytest.raises(ValueError, match="default_renewal_lead repeats kind api_token"):
        check_secret_rotation_lead_time_many(
            [], now=NOW, default_renewal_lead={"token": DAY, "api-token": 2 * DAY}
        )


@pytest.mark.parametrize("value", [-1, MAX_LEAD_SECONDS + 1, 2.5, "3600", True])
def test_invalid_default_renewal_lead_is_rejected(value):
    with pytest.raises(ValueError, match="default_renewal_lead must be"):
        check_secret_rotation_lead_time_many([], now=NOW, default_renewal_lead=value)


def test_per_credential_lead_wins_over_many_defaults():
    record = make_record("secret", "credential", timedelta(days=1), renewal_lead_seconds=30)
    status = check_secret_rotation_lead_time_many(
        [record], now=NOW, default_renewal_lead=10 * DAY
    )[0]
    assert status.renewal_lead_seconds == 30
    assert status.status == STATUS_OK


# --- Summaries -----------------------------------------------------------------

def test_summary_counts_and_action_lists():
    statuses = check_secret_rotation_lead_time(mixed_records(), now=NOW)
    summary = summarize_rotation_statuses(statuses)
    assert isinstance(summary, RotationSummary)
    assert summary.total == 7
    assert dict(summary.status_counts) == {
        STATUS_EXPIRED: 2,
        STATUS_RENEWAL_DUE: 2,
        STATUS_RENEWAL_WINDOW: 2,
        STATUS_OK: 1,
    }
    assert list(summary.status_counts) == list(STATUSES)
    assert summary.action_required == (
        "eta-expired",
        "zeta-expired",
        "alpha-due",
        "beta-due",
        "delta-window",
        "epsilon-window",
    )
    assert summary.due_soon == ("alpha-due", "beta-due")


def test_summary_is_independent_of_status_order():
    statuses = check_secret_rotation_lead_time(mixed_records(), now=NOW)
    assert summarize_rotation_statuses(statuses) == summarize_rotation_statuses(reversed(statuses))


def test_empty_summary_has_all_statuses_at_zero():
    summary = summarize_rotation_statuses([])
    assert summary.total == 0
    assert list(summary.status_counts) == list(STATUSES)
    assert all(count == 0 for count in summary.status_counts.values())
    assert summary.action_required == ()
    assert summary.due_soon == ()


def test_summary_to_dict_is_json_serialisable_and_uses_lists():
    statuses = check_secret_rotation_lead_time(mixed_records(), now=NOW)
    data = summarize_rotation_statuses(statuses).to_dict()
    assert data == {
        "total": 7,
        "status_counts": {
            STATUS_EXPIRED: 2,
            STATUS_RENEWAL_DUE: 2,
            STATUS_RENEWAL_WINDOW: 2,
            STATUS_OK: 1,
        },
        "action_required": [
            "eta-expired",
            "zeta-expired",
            "alpha-due",
            "beta-due",
            "delta-window",
            "epsilon-window",
        ],
        "due_soon": ["alpha-due", "beta-due"],
    }
    assert json.loads(json.dumps(data)) == data


@pytest.mark.parametrize("bad", [None, "expired", b"", {"status": "ok"}])
def test_summary_rejects_non_iterable_input(bad):
    with pytest.raises(ValueError, match="statuses must be an iterable"):
        summarize_rotation_statuses(bad)


def test_summary_rejects_non_status_items():
    with pytest.raises(ValueError, match="status #0 must be a SecretRotationStatus, got str"):
        summarize_rotation_statuses(["expired"])


def test_summary_rejects_unknown_status_labels():
    forged = dataclasses.replace(
        check_one(make_record()), status="forgotten"
    )
    with pytest.raises(ValueError, match="status #0 status must be one of"):
        summarize_rotation_statuses([forged])


# --- Status objects ------------------------------------------------------------

def test_status_to_dict_round_trips_through_json():
    status = check_one(
        make_record(
            "private-repo-deploy-key",
            "signing-key",
            timedelta(days=3),
            last_rotated_at="2026-12-01T00:00:00Z",
        )
    )
    data = status.to_dict()
    assert data == {
        "name": "private-repo-deploy-key",
        "kind": "credential",
        "status": STATUS_RENEWAL_DUE,
        "expired": False,
        "in_renewal_window": True,
        "seconds_remaining": 3 * DAY,
        "expires_in": "3d",
        "renewal_lead_seconds": CREDENTIAL_LEAD,
        "history_entries": MAX_HISTORY,
        "last_rotated_at": "2026-12-01T00:00:00Z",
        "recommendation": (
            "inside renewal window (14d); rotate within 3d "
            "(keep the last 8 rotation entries in your rotation log)"
        ),
        "severity": 1,
    }
    assert json.loads(json.dumps(data)) == data


def test_status_is_frozen():
    status = check_one(make_record())
    with pytest.raises(dataclasses.FrozenInstanceError):
        status.status = STATUS_OK


def test_status_requires_action_matches_status():
    statuses = check_secret_rotation_lead_time(mixed_records(), now=NOW)
    for status in statuses:
        expected = status.status != STATUS_OK
        assert status.requires_action is expected


# --- Secret material never leaks ------------------------------------------------

def test_expiry_timestamps_are_not_echoed_in_status_dictionaries():
    stamp = int((NOW + timedelta(days=2)).timestamp())
    record = CredentialRecord("public-repo-ci-token", "api_token", stamp)
    status = check_one(record)
    serialised = json.dumps(status.to_dict())
    assert str(stamp) not in serialised
    assert str(int(NOW.timestamp())) not in serialised
    assert "2026-12-23" not in serialised  # the expiry date itself stays out of the result
    assert "expires_at" not in serialised
    assert set(status.to_dict()) == {
        "name",
        "kind",
        "status",
        "expired",
        "in_renewal_window",
        "seconds_remaining",
        "expires_in",
        "renewal_lead_seconds",
        "history_entries",
        "last_rotated_at",
        "recommendation",
        "severity",
    }


def test_last_rotated_at_is_reported_but_the_expiry_moment_is_not():
    status = check_one(
        make_record(
            "private-repo-deploy-key",
            "signing-key",
            timedelta(days=20),
            last_rotated_at="2026-12-01T12:00:00Z",
        )
    )
    assert status.last_rotated_at == "2026-12-01T12:00:00Z"
    assert "2027-01-10" not in json.dumps(status.to_dict())


def test_notes_are_never_emitted_in_results_or_recommendations():
    record = make_record(notes="renew after the public-repo release; ticket OPS-1234")
    status = check_one(record)
    assert "OPS-1234" not in repr(status)
    assert "OPS-1234" not in json.dumps(status.to_dict())
    assert "OPS-1234" not in status.recommendation


def test_validation_errors_do_not_echo_suspicious_inputs():
    suspicious = "ghp_EXAMPLEvalue1234567890"
    with pytest.raises(ValueError) as excinfo:
        CredentialRecord("public-repo-ci-token", "token", suspicious)
    assert suspicious not in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        CredentialKind.from_value(suspicious)
    assert suspicious not in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        check_secret_rotation_lead_time([make_record()], now=suspicious)
    assert suspicious not in str(excinfo.value)


def test_recommendation_is_always_a_single_line():
    statuses = check_secret_rotation_lead_time(mixed_records(), now=NOW)
    for status in statuses:
        assert "\n" not in status.recommendation
        assert "\r" not in status.recommendation
        assert status.recommendation.startswith(("expired;", "inside renewal window", "outside renewal window"))


def test_kind_values_use_public_terminology():
    for kind in CredentialKind:
        assert kind.value in {"api_token", "credential"}
        assert "repo" not in kind.value
