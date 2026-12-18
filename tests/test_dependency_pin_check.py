import pytest

from subnet_upgrade_radar.dependency_pin_check import (
    check_bittensor_sdk_pins,
    normalize_name,
)


def _statuses(result):
    return [(pin["package"], pin["status"]) for pin in result["pins"]]


def _status(requirements, **kwargs):
    kwargs.setdefault("min_version", "9.0.0")
    result = check_bittensor_sdk_pins(requirements, **kwargs)
    (pin,) = result["pins"]
    return pin["status"]


def test_compatible_range_pin_is_ok():
    result = check_bittensor_sdk_pins(
        "numpy==1.26.4\nbittensor>=9.0.0,<9.5\n", min_version="9.0.0", max_version="10.0.0"
    )
    assert result == {
        "ok": True,
        "required": {"bittensor": {"min_version": "9.0.0", "max_version": "10.0.0"}},
        "pins": [
            {
                "package": "bittensor",
                "line": 2,
                "specifier": ">=9.0.0,<9.5",
                "status": "compatible",
                "message": "Pin >=9.0.0,<9.5 satisfies >=9.0.0, <=10.0.0.",
            }
        ],
    }


@pytest.mark.parametrize(
    "requirement, status",
    [
        ("bittensor==9.2.0", "compatible"),
        ("bittensor===9.2.0", "compatible"),
        ("bittensor~=9.1", "compatible"),
        ("bittensor==9.*", "compatible"),
        ("bittensor>=9.0.0,<=9.9.9", "compatible"),
        ("bittensor==8.5.1", "incompatible"),
        ("bittensor<9.0.0", "incompatible"),
        ("bittensor>=10.0.1", "incompatible"),
        ("bittensor==8.*", "incompatible"),
        ("bittensor>=9.5,<9.1", "incompatible"),
        ("bittensor==9.2.0,!=9.2.0", "incompatible"),
        ("bittensor>=8.0", "loose"),
        ("bittensor>9.0,<10", "compatible"),
        ("bittensor>9.0", "loose"),
        ("bittensor~=8.9", "incompatible"),
        ("bittensor>=8.9,<11", "loose"),
        ("bittensor", "unpinned"),
        ("bittensor @ git+https://github.com/opentensor/bittensor@main", "unverifiable"),
        ("bittensor>=nine", "invalid"),
        ("bittensor>=9.*", "invalid"),
        ("bittensor~=9", "invalid"),
        ("bittensor=>9.0", "invalid"),
    ],
)
def test_status_against_window(requirement, status):
    assert _status(requirement, max_version="10.0.0") == status


def test_open_window_accepts_unbounded_lower_pin():
    assert _status("bittensor>=9.1") == "compatible"
    assert _status("bittensor>=8.0") == "loose"
    assert _status("bittensor<=9.0.0") == "loose"
    assert _status("bittensor<9.0.0") == "incompatible"


def test_max_version_is_inclusive_and_bounds_open_pins():
    assert _status("bittensor==10.0", max_version="10.0.0") == "compatible"
    assert _status("bittensor<=10.0.0", min_version="9.0", max_version="10") == "loose"
    assert _status("bittensor>=9.0", max_version="10.0.0") == "loose"
    assert _status("bittensor==10.0.1", max_version="10.0.0") == "incompatible"


def test_trailing_zeros_compare_equal():
    assert _status("bittensor==9", min_version="9.0.0", max_version="9.0") == "compatible"


def test_prerelease_ordering():
    assert _status("bittensor==9.0.0rc1") == "incompatible"
    assert _status("bittensor==9.0.0.post1") == "compatible"
    assert _status("bittensor==9.0.0.dev3") == "incompatible"
    assert _status("bittensor>=9.0.0rc1") == "loose"
    assert _status("bittensor==9.1.0b2", min_version="9.1.0a1") == "compatible"


def test_line_parsing_handles_comments_extras_markers_options_and_continuations():
    text = (
        "# runtime 506 deps\n"
        "-r base.txt\n"
        "--index-url https://example.invalid/simple\n"
        "\n"
        "Bittensor[torch] >= 9.1 ; python_version >= '3.10'  # sdk\n"
        "substrate_interface==1.7.11 \\\n"
        "    --hash=sha256:abc123\n"
        "bittensor-cli==9.0.0\n"
    )
    result = check_bittensor_sdk_pins(
        text, min_version={"bittensor": "9.0.0", "Substrate.Interface": "1.7.9"}
    )
    assert result["ok"] is True
    assert result["required"] == {
        "bittensor": {"min_version": "9.0.0", "max_version": None},
        "substrate-interface": {"min_version": "1.7.9", "max_version": None},
    }
    assert [(p["package"], p["line"], p["specifier"]) for p in result["pins"]] == [
        ("bittensor", 5, ">= 9.1"),
        ("substrate-interface", 6, "==1.7.11"),
    ]


def test_legacy_parenthesised_specifier():
    assert _status("bittensor (>=9.0, <9.4)") == "compatible"


def test_substrate_interface_window_checked_independently():
    result = check_bittensor_sdk_pins(
        "bittensor==9.3.0\nsubstrate-interface==1.7.4\n",
        min_version={"bittensor": "9.0.0", "substrate-interface": "1.7.9"},
        max_version={"substrate-interface": "1.7.11"},
    )
    assert result["ok"] is False
    assert _statuses(result) == [
        ("bittensor", "compatible"),
        ("substrate-interface", "incompatible"),
    ]
    assert result["required"]["substrate-interface"]["max_version"] == "1.7.11"


def test_string_min_version_ignores_substrate_interface():
    result = check_bittensor_sdk_pins(
        "substrate-interface==1.0.0\nbittensor==9.1\n", min_version="9.0"
    )
    assert _statuses(result) == [("bittensor", "compatible")]


def test_missing_package_reported_and_not_ok():
    result = check_bittensor_sdk_pins(
        "numpy\n",
        min_version={"bittensor": "9.0.0", "substrate-interface": "1.7.9"},
        max_version="9.9.9",
    )
    assert result["ok"] is False
    assert result["pins"] == [
        {
            "package": "bittensor",
            "line": None,
            "specifier": "",
            "status": "missing",
            "message": "Not listed; runtime requires >=9.0.0, <=9.9.9.",
        },
        {
            "package": "substrate-interface",
            "line": None,
            "specifier": "",
            "status": "missing",
            "message": "Not listed; runtime requires >=1.7.9.",
        },
    ]


def test_empty_requirements():
    result = check_bittensor_sdk_pins("", min_version="9.0.0")
    assert result["ok"] is False
    assert _statuses(result) == [("bittensor", "missing")]


def test_duplicate_entries_are_each_reported_in_line_order():
    result = check_bittensor_sdk_pins(
        "bittensor==9.2 ; sys_platform == 'linux'\n"
        "bittensor==8.9 ; sys_platform == 'darwin'\n",
        min_version="9.0",
    )
    assert result["ok"] is False
    assert [(p["line"], p["status"]) for p in result["pins"]] == [
        (1, "compatible"),
        (2, "incompatible"),
    ]


def test_unpinned_and_loose_messages_name_required_range():
    result = check_bittensor_sdk_pins("bittensor\n", min_version="9.0.0")
    assert result["pins"][0]["message"] == "No version pin; runtime requires >=9.0.0."
    result = check_bittensor_sdk_pins("bittensor>=8\n", min_version="9.0.0")
    assert result["pins"][0]["message"] == (
        "Pin >=8 also allows versions outside the required range >=9.0.0."
    )


def test_not_equal_alone_does_not_narrow_range():
    assert _status("bittensor>=9.0,!=9.1.0") == "compatible"
    assert _status("bittensor!=8.*,>=9.0") == "compatible"


def test_result_is_deterministic():
    text = "substrate-interface>=1.7\nbittensor~=9.2.0\n"
    kwargs = {"min_version": {"substrate-interface": "1.7", "bittensor": "9.2"}}
    assert check_bittensor_sdk_pins(text, **kwargs) == check_bittensor_sdk_pins(text, **kwargs)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"min_version": "not-a-version"}, ValueError),
        ({"min_version": "9.0", "max_version": "8.9"}, ValueError),
        ({"min_version": {}}, ValueError),
        ({"min_version": {"torch": "2.0"}}, ValueError),
        ({"min_version": {"bittensor": "9.0"}, "max_version": {"substrate-interface": "2"}}, ValueError),
        ({"min_version": 9}, TypeError),
        ({"min_version": {"bittensor": 9}}, TypeError),
    ],
)
def test_invalid_arguments_raise(kwargs, error):
    with pytest.raises(error):
        check_bittensor_sdk_pins("bittensor==9.0\n", **kwargs)


def test_requirements_text_must_be_string():
    with pytest.raises(TypeError):
        check_bittensor_sdk_pins(b"bittensor==9.0", min_version="9.0")


def test_normalize_name():
    assert normalize_name("Substrate__Interface") == "substrate-interface"
    assert normalize_name("bittensor") == "bittensor"
