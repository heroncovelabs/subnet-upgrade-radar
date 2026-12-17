import copy

import pytest

from subnet_upgrade_radar.bundle_redactor import CATEGORIES, RedactionReport, redact_support_payload

MNEMONIC_12 = " ".join(["abandon"] * 11 + ["about"])
MNEMONIC_24 = " ".join(["legal", "winner", "thank", "year", "wave", "sausage"] * 4)
HEX_KEY = "e5be9a5092b81bca64be81d212e7f2f9eba183bb7a90954f7b76361f6edb5c0a"
ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
BOB = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
GHP = "ghp_" + "A1b2C3d4" * 4 + "E5f6"


def counts(**overrides):
    expected = dict.fromkeys(CATEGORIES, 0)
    expected.update(overrides)
    return expected


def test_redacts_every_category_with_exact_counts():
    bundle = (
        f"export HOTKEY_MNEMONIC=\"{MNEMONIC_24}\"\n"
        f"recovered: {MNEMONIC_12}\n"
        "Authorization: Bearer eyJhbGciOi.payload.sig\n"
        f"tokens sk-proj-ABCDEFGH1234 {GHP} ormr_live12345678 ormas_job_956dd6275e24\n"
        f"coldkey secret 0x{HEX_KEY}\n"
        f"miner {ALICE} validator {BOB}\n"
    )
    redacted, report = redact_support_payload(bundle)

    assert redacted == (
        "export HOTKEY_MNEMONIC=[REDACTED:env_secret]\n"
        "recovered: [REDACTED:mnemonic]\n"
        "Authorization: Bearer [REDACTED:api_token]\n"
        "tokens [REDACTED:api_token] [REDACTED:api_token] [REDACTED:api_token] [REDACTED:api_token]\n"
        "coldkey secret [REDACTED:private_key]\n"
        "miner 5Grwva...utQY validator 5FHneW...94ty\n"
    )
    assert report.counts == counts(env_secret=1, api_token=5, private_key=1, mnemonic=1, ss58_address=2)
    assert report.total == 10
    for secret in (MNEMONIC_12, "abandon", "legal winner", "eyJhbGciOi", GHP, HEX_KEY, ALICE, BOB):
        assert secret not in redacted


@pytest.mark.parametrize(
    "line, expected",
    [
        ("API_KEY=abc123", "API_KEY=[REDACTED:env_secret]"),
        ("db_password = 'hunter 2'", "db_password = [REDACTED:env_secret]"),
        ("  export GITHUB_TOKEN=\"x y\" # note", "  export GITHUB_TOKEN=[REDACTED:env_secret] # note"),
        ("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG", "AWS_SECRET_ACCESS_KEY=[REDACTED:env_secret]"),
    ],
)
def test_env_secret_assignments_keep_name_and_drop_value(line, expected):
    redacted, report = redact_support_payload(line)
    assert redacted == expected
    assert report.counts == counts(env_secret=1)


@pytest.mark.parametrize(
    "line",
    ["SORT_KEY=name", "API_KEY=", "API_KEY:\nnext=1", "Bearer", "sk-learn", "ghp_short", "token count is high"],
)
def test_non_secrets_are_left_alone(line):
    assert redact_support_payload(line) == (line, RedactionReport())


def test_empty_env_value_does_not_swallow_next_line():
    redacted, report = redact_support_payload("PASSWORD=\nUSER=alice")
    assert redacted == "PASSWORD=\nUSER=alice"
    assert report.total == 0


def test_bearer_scheme_is_case_insensitive_and_counted_once():
    redacted, report = redact_support_payload("authorization: bearer sk-abcdefghijkl")
    assert redacted == "authorization: bearer [REDACTED:api_token]"
    assert report.counts == counts(api_token=1)


def test_hex_keys_require_exact_32_or_64_bytes():
    sr25519_secret = HEX_KEY * 2
    redacted, report = redact_support_payload(f"{HEX_KEY} {sr25519_secret} {HEX_KEY[:-1]} {HEX_KEY}ff")
    assert redacted == f"[REDACTED:private_key] [REDACTED:private_key] {HEX_KEY[:-1]} {HEX_KEY}ff"
    assert report.counts == counts(private_key=2)


@pytest.mark.parametrize("word_count", [11, 13, 23, 25])
def test_mnemonics_must_be_exactly_12_or_24_words(word_count):
    phrase = " ".join(["abandon"] * word_count)
    assert redact_support_payload(phrase) == (phrase, RedactionReport())


def test_mnemonic_may_span_lines_and_ignores_prose():
    wrapped = MNEMONIC_12.replace(" ", "\n", 3)
    prose = "The quick brown fox jumps over the lazy dog, as it does in every font sample."
    redacted, report = redact_support_payload(f"{wrapped}\n{prose}")
    assert redacted == f"[REDACTED:mnemonic]\n{prose}"
    assert report.counts == counts(mnemonic=1)


def test_ss58_requires_valid_checksum():
    tampered = ALICE[:-1] + "Z"
    redacted, report = redact_support_payload(f"{tampered} {ALICE}")
    assert redacted == f"{tampered} 5Grwva...utQY"
    assert report.counts == counts(ss58_address=1)


def test_nested_objects_are_redacted_without_mutating_input():
    payload = {
        "wallet": {"coldkey": ALICE, "mnemonic": "anything at all", "seed": ""},
        "headers": [f"Authorization: Bearer {GHP}"],
        "keys": (HEX_KEY, 7, None, True, 1.5),
        "raw": b"API_TOKEN=abc\n\xff",
        "api_key": {"nested": "plain"},
        42: "untouched",
    }
    original = copy.deepcopy(payload)
    redacted, report = redact_support_payload(payload)

    assert payload == original
    assert redacted == {
        "wallet": {"coldkey": "5Grwva...utQY", "mnemonic": "[REDACTED:env_secret]", "seed": ""},
        "headers": ["Authorization: Bearer [REDACTED:api_token]"],
        "keys": ("[REDACTED:private_key]", 7, None, True, 1.5),
        "raw": b"API_TOKEN=[REDACTED:env_secret]\n\xff",
        "api_key": {"nested": "plain"},
        42: "untouched",
    }
    assert report.counts == counts(env_secret=2, api_token=1, private_key=1, ss58_address=1)


@pytest.mark.parametrize("payload", ["", b"", [], {}, (), None, 0, 3.5, False])
def test_empty_and_scalar_payloads(payload):
    redacted, report = redact_support_payload(payload)
    assert redacted == payload
    assert type(redacted) is type(payload)
    assert report.counts == counts()
    assert report.total == 0


def test_bytearray_type_is_preserved():
    redacted, report = redact_support_payload(bytearray(b"key=" + HEX_KEY.encode()))
    assert redacted == bytearray(b"key=[REDACTED:private_key]")
    assert isinstance(redacted, bytearray)
    assert report.total == 1


def test_self_referencing_payload_raises_value_error():
    payload: list = ["ok"]
    payload.append(payload)
    with pytest.raises(ValueError, match="self-referencing"):
        redact_support_payload(payload)


def test_shared_non_cyclic_references_are_allowed():
    shared = [ALICE]
    redacted, report = redact_support_payload({"a": shared, "b": shared})
    assert redacted == {"a": ["5Grwva...utQY"], "b": ["5Grwva...utQY"]}
    assert report.counts == counts(ss58_address=2)


def test_output_is_deterministic_and_idempotent():
    bundle = f"API_KEY=x\n{MNEMONIC_24}\nBearer {GHP}\n{HEX_KEY}\n{BOB}"
    first = redact_support_payload(bundle)
    assert redact_support_payload(bundle) == first
    assert list(first[1].counts) == list(CATEGORIES)

    again, report = redact_support_payload(first[0])
    assert again == first[0]
    assert report == RedactionReport()
