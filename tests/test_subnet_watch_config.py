import pytest

from subnet_upgrade_radar.subnet_watch_config import (
    DEFAULT_LEAD_TIME_HOURS,
    parse_watch_config,
    validate_watch_config,
)

SIGNING_SECRET = "hunter2" * 3
DISCORD_URL = "https://discord.com/api/webhooks/123/" + "tok" * 6
SLACK_URL = "https://hooks.slack.com/services/T000/B000/" + "xyz" * 6


def _raw(**overrides):
    raw = {
        "netuids": [1, 18],
        "lead_time_hours": [72, 24, 1],
        "channels": [
            {"name": "ops", "kind": "discord", "url": DISCORD_URL},
            {"name": "team", "kind": "slack", "url": SLACK_URL},
            {
                "name": "pager",
                "kind": "generic",
                "url": "https://alerts.example.org/hook",
                "secret": SIGNING_SECRET,
            },
        ],
        "quiet_hours": {"start": "22:00", "end": "06:00"},
    }
    raw.update(overrides)
    return raw


def _errors(**overrides):
    return validate_watch_config(parse_watch_config(_raw(**overrides)))


def _channel_errors(channel):
    return _errors(channels=[channel])


# --- parse_watch_config ---------------------------------------------------


def test_valid_config_parses_and_validates_cleanly():
    cfg = parse_watch_config(_raw())
    assert cfg["netuids"] == [1, 18]
    assert cfg["lead_time_hours"] == [72, 24, 1]
    assert len(cfg["channels"]) == 3
    assert validate_watch_config(cfg) == []


def test_parse_applies_defaults():
    cfg = parse_watch_config({})
    assert cfg == {
        "netuids": [],
        "lead_time_hours": list(DEFAULT_LEAD_TIME_HOURS),
        "channels": [],
        "quiet_hours": None,
    }


def test_parse_normalizes_tuples_strings_and_kind_case():
    cfg = parse_watch_config({
        "netuids": (3, 4),
        "lead_time_hours": (12,),
        "channels": ({"name": " ops ", "kind": " Discord ", "url": f" {DISCORD_URL} "},),
        "quiet_hours": {"start": " 23:30 ", "end": "05:00 "},
    })
    assert cfg["netuids"] == [3, 4]
    assert cfg["lead_time_hours"] == [12]
    assert cfg["channels"] == [{"name": "ops", "kind": "discord", "url": DISCORD_URL}]
    assert cfg["quiet_hours"] == {"start": "23:30", "end": "05:00"}
    assert validate_watch_config(cfg) == []


def test_parse_does_not_mutate_input():
    raw = _raw(channels=[{"name": " ops ", "kind": "DISCORD", "url": DISCORD_URL}])
    parse_watch_config(raw)
    assert raw["channels"][0] == {"name": " ops ", "kind": "DISCORD", "url": DISCORD_URL}


def test_parse_keeps_invalid_values_and_unknown_keys_for_validation():
    cfg = parse_watch_config({"netuids": "1,2", "channels": ["nope"], "extra": 1})
    assert cfg["netuids"] == "1,2"
    assert cfg["channels"] == ["nope"]
    assert cfg["extra"] == 1


def test_parse_rejects_non_mapping():
    with pytest.raises(TypeError):
        parse_watch_config([("netuids", [1])])


def test_parse_is_deterministic():
    assert parse_watch_config(_raw()) == parse_watch_config(_raw())


# --- top level ------------------------------------------------------------


def test_validate_rejects_non_mapping():
    assert validate_watch_config(None) == ["config: must be a mapping"]


def test_empty_config_reports_required_sections():
    assert validate_watch_config(parse_watch_config({})) == [
        "netuids: at least one netuid is required",
        "channels: at least one channel is required",
    ]


def test_unknown_top_level_keys_are_reported_sorted():
    assert _errors(zeta=1, alpha=2) == ["alpha: unknown field", "zeta: unknown field"]


# --- netuids --------------------------------------------------------------


def test_netuid_boundaries_are_accepted():
    assert _errors(netuids=[0, 65535]) == []


@pytest.mark.parametrize(
    "netuids, expected",
    [
        ("1", ["netuids: must be a list of integers"]),
        ([1, "2"], ["netuids[1]: must be an integer"]),
        ([True], ["netuids[0]: must be an integer"]),
        ([1.0], ["netuids[0]: must be an integer"]),
        ([-1], ["netuids[0]: -1 is outside the valid range 0..65535"]),
        ([65536], ["netuids[0]: 65536 is outside the valid range 0..65535"]),
        ([18, 1, 18], ["netuids[2]: duplicate netuid 18"]),
    ],
)
def test_invalid_netuids(netuids, expected):
    assert _errors(netuids=netuids) == expected


# --- lead times -----------------------------------------------------------


def test_lead_time_accepts_fractions_and_max():
    assert _errors(lead_time_hours=[0.5, 720]) == []


@pytest.mark.parametrize(
    "lead_times, expected",
    [
        (24, ["lead_time_hours: must be a list of numbers"]),
        ([], ["lead_time_hours: at least one threshold is required"]),
        (["24"], ["lead_time_hours[0]: must be a number"]),
        ([False], ["lead_time_hours[0]: must be a number"]),
        ([float("nan")], ["lead_time_hours[0]: must be a number"]),
        ([0], ["lead_time_hours[0]: 0 is outside the valid range (0, 720]"]),
        ([-2], ["lead_time_hours[0]: -2 is outside the valid range (0, 720]"]),
        ([721], ["lead_time_hours[0]: 721 is outside the valid range (0, 720]"]),
        ([24, 24.0], ["lead_time_hours[1]: duplicate threshold 24.0"]),
    ],
)
def test_invalid_lead_times(lead_times, expected):
    assert _errors(lead_time_hours=lead_times) == expected


# --- channels -------------------------------------------------------------


def test_discordapp_host_is_accepted():
    url = "https://discordapp.com/api/webhooks/1/abc"
    assert _channel_errors({"name": "ops", "kind": "discord", "url": url}) == []


def test_generic_channel_without_secret_is_valid():
    channel = {"name": "hook", "kind": "generic", "url": "https://hooks.example.org:8443/x"}
    assert _channel_errors(channel) == []


def test_channels_must_be_a_list_of_mappings():
    assert _errors(channels={"name": "ops"}) == ["channels: must be a list of channel mappings"]
    assert _errors(channels=["ops"]) == ["channels[0]: must be a mapping"]


def test_channel_missing_fields():
    assert _channel_errors({}) == [
        "channels[0].name: must be a non-empty string",
        "channels[0].kind: must be one of discord, generic, slack",
        "channels[0].url: must be a non-empty string",
    ]


def test_channel_unknown_kind_and_field():
    channel = {"name": "ops", "kind": "pagerduty", "url": "https://x.example/h", "token": "t"}
    assert _channel_errors(channel) == [
        "channels[0].token: unknown field",
        "channels[0].kind: must be one of discord, generic, slack",
    ]


@pytest.mark.parametrize(
    "kind, url, expected",
    [
        ("generic", "http://alerts.example.org/hook", "channels[0].url: must be an https URL"),
        ("generic", "alerts.example.org/hook", "channels[0].url: must be an https URL"),
        ("generic", "https://alerts.example.org:99999/h", "channels[0].url: is not a valid URL"),
        ("discord", SLACK_URL, "channels[0].url: host is not a discord webhook host"),
        ("slack", DISCORD_URL, "channels[0].url: host is not a slack webhook host"),
        ("slack", "https://hooks.slack.com.evil.example/x", "channels[0].url: host is not a slack webhook host"),
    ],
)
def test_invalid_channel_urls(kind, url, expected):
    assert _channel_errors({"name": "c", "kind": kind, "url": url}) == [expected]


def test_duplicate_channel_names():
    channels = [
        {"name": "ops", "kind": "discord", "url": DISCORD_URL},
        {"name": "ops", "kind": "slack", "url": SLACK_URL},
    ]
    assert _errors(channels=channels) == ["channels[1].name: duplicate channel name 'ops'"]


def test_short_secret_is_rejected():
    channel = {"name": "p", "kind": "generic", "url": "https://a.example/h", "secret": "hunter2"}
    assert _channel_errors(channel) == [
        "channels[0].secret: must be a string of at least 16 characters"
    ]


def test_secret_only_allowed_on_generic_channels():
    channel = {"name": "ops", "kind": "discord", "url": DISCORD_URL, "secret": SIGNING_SECRET}
    assert _channel_errors(channel) == [
        "channels[0].secret: only generic channels support a signing secret"
    ]


def test_errors_never_echo_webhook_urls_or_secrets():
    short_secret = "hunter2"
    channels = [
        {"name": "a", "kind": "slack", "url": DISCORD_URL},
        {"name": "b", "kind": "discord", "url": "http://discord.com/api/webhooks/9/" + "zz" * 8},
        {"name": "c", "kind": "generic", "url": "https://a.example/h", "secret": short_secret},
        {"name": "d", "kind": "slack", "url": SLACK_URL, "secret": SIGNING_SECRET},
        {"name": "e", "kind": "generic", "url": "https://a.example:bad/" + "qq" * 8},
    ]
    errors = _errors(channels=channels)
    assert len(errors) == 5
    joined = "\n".join(errors)
    for leaked in (DISCORD_URL, SLACK_URL, short_secret, SIGNING_SECRET, "zz" * 8, "qq" * 8):
        assert leaked not in joined


# --- quiet hours ----------------------------------------------------------


def test_quiet_hours_are_optional():
    assert _errors(quiet_hours=None) == []


def test_quiet_hours_may_be_same_day_window():
    assert _errors(quiet_hours={"start": "00:00", "end": "23:59"}) == []


@pytest.mark.parametrize(
    "quiet_hours, expected",
    [
        ("22:00-06:00", ["quiet_hours: must be a mapping with start and end"]),
        ({"start": "22:00"}, ["quiet_hours.end: must be a 24-hour HH:MM string"]),
        ({"start": "24:00", "end": "06:00"}, ["quiet_hours.start: must be a 24-hour HH:MM string"]),
        ({"start": "22:60", "end": "06:00"}, ["quiet_hours.start: must be a 24-hour HH:MM string"]),
        ({"start": "7:00", "end": "06:00"}, ["quiet_hours.start: must be a 24-hour HH:MM string"]),
        ({"start": 2200, "end": "06:00"}, ["quiet_hours.start: must be a 24-hour HH:MM string"]),
        ({"start": "22:00", "end": "22:00"}, ["quiet_hours: start and end must differ"]),
        (
            {"start": "22:00", "end": "06:00", "tz": "UTC"},
            ["quiet_hours.tz: unknown field"],
        ),
    ],
)
def test_invalid_quiet_hours(quiet_hours, expected):
    assert _errors(quiet_hours=quiet_hours) == expected


def test_unparsed_quiet_hours_reject_trailing_newline():
    cfg = _raw(quiet_hours={"start": "22:00\n", "end": "06:00"})
    assert validate_watch_config(cfg) == ["quiet_hours.start: must be a 24-hour HH:MM string"]
