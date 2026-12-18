from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.calendar_ics import (
    escape_text,
    fold_line,
    make_uid,
    render_upgrade_ics,
)

T0 = datetime(2025, 3, 1, 12, 0, 0, tzinfo=timezone.utc)


def _unfold(text: str) -> str:
    return text.replace("\r\n ", "")


def test_basic_structure_and_crlf():
    out = render_upgrade_ics([{"start": T0, "subnet_id": 1}])
    assert out.startswith("BEGIN:VCALENDAR\r\nVERSION:2.0\r\n")
    assert out.endswith("END:VCALENDAR\r\n")
    assert "\n" not in out.replace("\r\n", "")
    assert "BEGIN:VEVENT\r\n" in out and "END:VEVENT\r\n" in out
    assert "DTSTART:20250301T120000Z\r\n" in out
    assert "SUMMARY:Subnet 1 upgrade\r\n" in out
    assert "X-WR-CALNAME:Bittensor Upgrade Radar\r\n" in out


def test_custom_calendar_name_is_escaped():
    out = render_upgrade_ics([], calendar_name="Radar, v2; beta")
    assert "X-WR-CALNAME:Radar\\, v2\\; beta\r\n" in out


def test_empty_events_produces_valid_empty_calendar():
    out = render_upgrade_ics([])
    assert "BEGIN:VEVENT" not in out
    assert out.startswith("BEGIN:VCALENDAR") and out.endswith("END:VCALENDAR\r\n")


def test_end_and_optional_fields_rendered():
    ev = {
        "start": T0,
        "end": T0 + timedelta(hours=2),
        "subnet_id": 7,
        "kind": "tempo",
        "description": "window, opens",
        "location": "Finney",
    }
    out = render_upgrade_ics([ev])
    assert "DTEND:20250301T140000Z\r\n" in out
    assert "DESCRIPTION:window\\, opens\r\n" in out
    assert "LOCATION:Finney\r\n" in out
    assert "SUMMARY:Subnet 7 tempo\r\n" in out


def test_naive_datetime_treated_as_utc():
    naive = datetime(2025, 3, 1, 12, 0, 0)
    out = render_upgrade_ics([{"start": naive}])
    assert "DTSTART:20250301T120000Z\r\n" in out


def test_non_utc_aware_datetime_converted_to_utc():
    tz = timezone(timedelta(hours=2))
    ev = {"start": datetime(2025, 3, 1, 14, 0, tzinfo=tz)}
    out = render_upgrade_ics([ev])
    assert "DTSTART:20250301T120000Z\r\n" in out


def test_end_before_start_rejected():
    with pytest.raises(ValueError):
        render_upgrade_ics([{"start": T0, "end": T0 - timedelta(minutes=1)}])


def test_non_datetime_start_rejected():
    with pytest.raises(TypeError):
        render_upgrade_ics([{"start": "2025-03-01"}])


def test_uid_is_deterministic_and_stable_across_renders():
    ev = {"start": T0, "subnet_id": 3, "kind": "upgrade"}
    a = render_upgrade_ics([ev])
    b = render_upgrade_ics([dict(ev)])
    assert a == b
    uid_line = [l for l in a.split("\r\n") if l.startswith("UID:")][0]
    assert uid_line == "UID:" + make_uid("upgrade", 3, T0, "Subnet 3 upgrade")


def test_uid_differs_for_different_events():
    a = make_uid("upgrade", 1, T0, "x")
    b = make_uid("upgrade", 2, T0, "x")
    c = make_uid("tempo", 1, T0, "x")
    assert len({a, b, c}) == 3
    assert a.endswith("@subnet-upgrade-radar")


def test_explicit_uid_overrides_derived():
    out = render_upgrade_ics([{"start": T0, "uid": "custom-1"}])
    assert "UID:custom-1\r\n" in out


def test_events_sorted_by_start_then_uid():
    late = {"start": T0 + timedelta(days=1), "subnet_id": 1}
    early = {"start": T0, "subnet_id": 2}
    out = render_upgrade_ics([late, early])
    assert out.index("Subnet 2 upgrade") < out.index("Subnet 1 upgrade")


def test_order_of_input_does_not_change_output():
    evs = [
        {"start": T0, "subnet_id": 1},
        {"start": T0, "subnet_id": 2},
        {"start": T0 + timedelta(hours=1), "subnet_id": 3},
    ]
    assert render_upgrade_ics(evs) == render_upgrade_ics(list(reversed(evs)))


def test_escape_text_specials():
    assert escape_text("a\\b;c,d") == "a\\\\b\\;c\\,d"
    assert escape_text("line1\nline2") == "line1\\nline2"
    assert escape_text("x\r\ny") == "x\\ny"


def test_newline_in_description_is_escaped_not_raw():
    out = render_upgrade_ics([{"start": T0, "description": "a\nb"}])
    assert "DESCRIPTION:a\\nb\r\n" in out


def test_long_line_folded_at_75_octets():
    long_text = "x" * 200
    out = render_upgrade_ics([{"start": T0, "description": long_text}])
    for line in out.split("\r\n"):
        assert len(line.encode("utf-8")) <= 75
    assert _unfold(out).count("x" * 200) == 1


def test_fold_does_not_split_multibyte_characters():
    line = "é" * 80  # 2 octets each
    folded = fold_line("DESCRIPTION:" + line)
    for physical in folded.split("\r\n"):
        physical = physical.lstrip(" ") if physical.startswith(" ") else physical
        assert len(physical.encode("utf-8")) <= 75
    assert _unfold(folded) == "DESCRIPTION:" + line


def test_short_line_not_folded():
    assert fold_line("SUMMARY:hi") == "SUMMARY:hi"


def test_missing_start_raises():
    with pytest.raises(TypeError):
        render_upgrade_ics([{"subnet_id": 1}])


def test_object_style_events_supported():
    class Ev:
        start = T0
        end = None
        subnet_id = 9
        kind = "upgrade"
        summary = None
        description = None
        location = None
        uid = None

    out = render_upgrade_ics([Ev()])
    assert "SUMMARY:Subnet 9 upgrade\r\n" in out
