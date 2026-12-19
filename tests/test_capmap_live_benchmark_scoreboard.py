from decimal import Decimal

import pytest

from subnet_upgrade_radar.capability_map.live_benchmark_scoreboard import (
    BANNED_BRAND_TERMS,
    DEFAULT_MIN_ATTEMPTS,
    NON_TERMINATING_TEXT,
    SCOREBOARD_TITLE,
    TOTAL_LABEL,
    Scoreboard,
    ScoreboardRow,
    build_scoreboard,
    render_scoreboard_md,
)


def _row(subject="subnet-18", **overrides):
    fields = dict(
        track="coding-patch",
        subject=subject,
        attempts=10,
        accepted=6,
        median_latency_ms=Decimal("850.5"),
        total_cost_usd=Decimal("12.00"),
    )
    fields.update(overrides)
    return ScoreboardRow(**fields)


def _cells(markdown, subject):
    marker = f"| {subject} |"
    line = next((line for line in markdown.splitlines() if marker in line), None)
    assert line is not None, f"missing table row for {subject!r}"
    cells = tuple(line[2:-2].split(" | "))
    assert len(cells) == 9
    return cells


# --- ScoreboardRow construction and derived metrics --------------------------


def test_public_constants():
    assert DEFAULT_MIN_ATTEMPTS == 1
    assert NON_TERMINATING_TEXT == "non-terminating"
    assert SCOREBOARD_TITLE == "Bittensor Capability Map benchmark scoreboard"
    assert TOTAL_LABEL == "total"
    assert "gpt-" in BANNED_BRAND_TERMS


def test_row_normalises_track_slug_subject_and_decimal_fields():
    row = _row(
        track="  CODING-Patch  ",
        subject="  subnet-18  ",
        median_latency_ms=" 850.500 ",
        total_cost_usd=12,
    )
    assert row.track == "coding-patch"
    assert row.subject == "subnet-18"
    assert row.median_latency_ms == Decimal("850.500")
    assert isinstance(row.median_latency_ms, Decimal)
    assert row.total_cost_usd == Decimal(12)
    assert isinstance(row.total_cost_usd, Decimal)


@pytest.mark.parametrize("subject", ["subnet-18", "subnet_18", "subnet.18"])
def test_slug_like_subjects_are_lowercase_after_stripping(subject):
    assert _row(f"  {subject}  ").subject == subject.lower()


def test_row_preserves_non_slug_display_label():
    assert _row("  Subnet main  ").subject == "Subnet main"


@pytest.mark.parametrize(
    "track",
    ["", "   ", "Bad Track!", "bad track", "-leading", ".leading", None, 7],
)
def test_row_rejects_invalid_track_slugs(track):
    with pytest.raises(ValueError, match="track"):
        _row(track=track)


@pytest.mark.parametrize("subject", ["", "   ", None, 7])
def test_row_rejects_blank_or_non_string_subjects(subject):
    with pytest.raises(ValueError, match="subject"):
        _row(subject)


@pytest.mark.parametrize("field", ["attempts", "accepted"])
@pytest.mark.parametrize("bad", [True, False, -1, 1.5, "1", None])
def test_row_rejects_invalid_counts(field, bad):
    with pytest.raises(ValueError, match=field):
        _row(**{field: bad})


def test_row_rejects_more_accepted_outcomes_than_attempts():
    with pytest.raises(ValueError, match="accepted must not exceed attempts"):
        _row(attempts=2, accepted=3)


@pytest.mark.parametrize("field", ["median_latency_ms", "total_cost_usd"])
@pytest.mark.parametrize(
    "value, expected",
    [
        (0, Decimal(0)),
        (7, Decimal(7)),
        (850.5, Decimal("850.5")),
        (" 2.345 ", Decimal("2.345")),
        (Decimal("0.500"), Decimal("0.500")),
    ],
)
def test_row_accepts_supported_non_negative_decimal_inputs(field, value, expected):
    row = _row(**{field: value})
    assert getattr(row, field) == expected
    assert isinstance(getattr(row, field), Decimal)


@pytest.mark.parametrize("field", ["median_latency_ms", "total_cost_usd"])
@pytest.mark.parametrize(
    "bad",
    [
        -1,
        "-0.01",
        float("nan"),
        Decimal("NaN"),
        float("inf"),
        Decimal("Infinity"),
        True,
        None,
        "not-a-number",
        "",
        [],
    ],
)
def test_row_rejects_invalid_decimal_inputs(field, bad):
    with pytest.raises(ValueError, match=field):
        _row(**{field: bad})


def test_row_derives_pass_rate_cpao_and_flags():
    row = _row(attempts=4, accepted=3, total_cost_usd="9")
    assert row.pass_rate == Decimal("0.75")
    assert row.cost_per_accepted_outcome == Decimal(3)
    assert row.rankable is True
    assert row.is_total is False


def test_zero_attempt_row_has_undefined_ratios_and_is_not_rankable():
    row = _row(attempts=0, accepted=0, total_cost_usd=5)
    assert row.pass_rate is None
    assert row.cost_per_accepted_outcome is None
    assert row.rankable is False


def test_measured_row_without_acceptances_has_zero_pass_rate_and_undefined_cpao():
    row = _row(attempts=2, accepted=0)
    assert row.pass_rate == Decimal(0)
    assert row.cost_per_accepted_outcome is None


def test_total_subject_can_be_constructed_and_is_identified():
    assert _row(TOTAL_LABEL).is_total is True


# --- Neutral subject labels ---------------------------------------------------


@pytest.mark.parametrize(
    "subject",
    ["GPT-4o", "Claude", "Llama-3", "Gemini", "OpenAI", "subnet-GeMiNi-runner"],
)
def test_subject_rejects_model_brand_terms_case_insensitively(subject):
    with pytest.raises(ValueError, match="model brand term"):
        _row(subject)


@pytest.mark.parametrize(
    "subject, identifier",
    [
        ("@someone", "social handle"),
        ("jane@example.com", "e-mail address"),
        ("Dr Jane", "personal name"),
        ("Prof. Smith", "personal name"),
    ],
)
def test_subject_rejects_personal_identifiers(subject, identifier):
    with pytest.raises(ValueError, match=identifier):
        _row(subject)


# --- Building and ranking a scoreboard ---------------------------------------


def test_empty_input_builds_an_empty_board():
    board = build_scoreboard([])
    assert board == Scoreboard()
    assert board.rows == ()
    assert board.tracks == ()
    assert board.totals == ()
    assert board.total_rows == 0
    assert board.total_tracks == 0
    assert board.total_attempts == 0
    assert board.total_accepted == 0
    assert board.total_cost_usd == Decimal(0)
    assert board.overall_pass_rate is None
    assert board.overall_cpao is None
    assert board.entries() == ()


def test_tracks_keep_first_seen_order_and_rows_are_grouped_by_track():
    board = build_scoreboard(
        [
            _row("vision-b", track="vision"),
            _row("coding-a", track="coding-patch", attempts=1, accepted=1),
            _row("vision-a", track="vision", attempts=1, accepted=1),
        ]
    )
    assert board.tracks == ("vision", "coding-patch")
    assert [row.subject for row in board.rows] == ["vision-a", "vision-b", "coding-a"]
    assert [row.subject for row in board.rows_for(" VISION ")] == ["vision-a", "vision-b"]


def test_ranking_prefers_higher_pass_rate():
    low = _row("low", attempts=10, accepted=8, total_cost_usd=8)
    high = _row("high", attempts=10, accepted=9, total_cost_usd=9)
    board = build_scoreboard([low, high])
    assert [row.subject for row in board.rows] == ["high", "low"]


def test_ranking_breaks_pass_rate_ties_by_lower_cpao():
    expensive = _row("expensive", attempts=2, accepted=1, total_cost_usd=4)
    cheap = _row("cheap", attempts=2, accepted=1, total_cost_usd=2)
    board = build_scoreboard([expensive, cheap])
    assert [row.subject for row in board.rows] == ["cheap", "expensive"]


def test_ranking_breaks_metric_ties_by_lower_median_latency():
    slow = _row(
        "slow",
        attempts=2,
        accepted=1,
        total_cost_usd=2,
        median_latency_ms=20,
    )
    fast = _row(
        "fast",
        attempts=2,
        accepted=1,
        total_cost_usd=2,
        median_latency_ms=10,
    )
    board = build_scoreboard([slow, fast])
    assert [row.subject for row in board.rows] == ["fast", "slow"]


def test_ranking_breaks_complete_ties_by_subject():
    board = build_scoreboard([_row("subject-b"), _row("subject-a")])
    assert [row.subject for row in board.rows] == ["subject-a", "subject-b"]


def test_below_threshold_rows_follow_ranked_rows_sorted_by_subject():
    board = build_scoreboard(
        [
            _row("few-z", attempts=4, accepted=4),
            _row("ranked", attempts=5, accepted=5),
            _row("zero-z", attempts=0, accepted=0),
            _row("few-a", attempts=4, accepted=4),
            _row("zero-a", attempts=0, accepted=0),
        ],
        min_attempts=5,
    )
    assert [row.subject for row in board.rows] == [
        "ranked",
        "few-a",
        "few-z",
        "zero-a",
        "zero-z",
    ]
    assert board.total_rows == 5
    assert board.is_ranked(board.rows[0]) is True
    assert all(not board.is_ranked(row) for row in board.rows[1:])


@pytest.mark.parametrize("bad", [0, -1, True, 1.0, "1", None])
def test_build_rejects_invalid_min_attempts(bad):
    with pytest.raises(ValueError, match="min_attempts"):
        build_scoreboard([], min_attempts=bad)


@pytest.mark.parametrize("bad", [0, -2, True, 1.5, "2"])
def test_build_rejects_invalid_max_fraction_digits(bad):
    with pytest.raises(ValueError, match="max_fraction_digits"):
        build_scoreboard([], max_fraction_digits=bad)


def test_build_rejects_duplicate_track_and_subject_pairs():
    with pytest.raises(ValueError, match="duplicate row"):
        build_scoreboard([_row(track=" CODING-PATCH "), _row()])


@pytest.mark.parametrize("bad", [None, {}, "row", 1])
def test_build_rejects_non_scoreboard_rows(bad):
    with pytest.raises(ValueError, match="expected ScoreboardRow"):
        build_scoreboard([bad])


def test_build_rejects_reserved_total_subject():
    with pytest.raises(ValueError, match="reserved"):
        build_scoreboard([_row(TOTAL_LABEL)])


def test_track_totals_and_overall_totals_are_derived_from_real_rows():
    board = build_scoreboard(
        [
            _row(
                "coding-a",
                attempts=4,
                accepted=3,
                median_latency_ms=100,
                total_cost_usd="1.20",
            ),
            _row(
                "zero-only",
                track="vision",
                attempts=0,
                accepted=0,
                median_latency_ms=25,
                total_cost_usd="1.00",
            ),
            _row(
                "coding-b",
                attempts=6,
                accepted=1,
                median_latency_ms="850.5",
                total_cost_usd="2.30",
            ),
            _row(
                "listed-only",
                attempts=0,
                accepted=0,
                median_latency_ms=999,
                total_cost_usd="0.50",
            ),
        ]
    )
    coding_total = board.total_for("coding-patch")
    assert coding_total.subject == TOTAL_LABEL
    assert coding_total.is_total is True
    assert coding_total.attempts == 10
    assert coding_total.accepted == 4
    assert coding_total.total_cost_usd == Decimal("4.00")
    assert coding_total.pass_rate == Decimal("0.4")
    assert coding_total.cost_per_accepted_outcome == Decimal(1)
    assert coding_total.median_latency_ms == Decimal("850.5")

    vision_total = board.total_for("vision")
    assert vision_total.attempts == 0
    assert vision_total.accepted == 0
    assert vision_total.total_cost_usd == Decimal("1.00")
    assert vision_total.pass_rate is None
    assert vision_total.cost_per_accepted_outcome is None
    assert vision_total.median_latency_ms == Decimal(0)

    assert board.total_attempts == 10
    assert board.total_accepted == 4
    assert board.total_cost_usd == Decimal("5.00")
    assert board.overall_pass_rate == Decimal("0.4")
    assert board.overall_cpao == Decimal("1.25")
    assert board.entries() == (
        board.rows_for("coding-patch")
        + (coding_total,)
        + board.rows_for("vision")
        + (vision_total,)
    )


def test_track_accessors_normalise_names_and_handle_unknown_tracks():
    board = build_scoreboard([_row()])
    assert board.rows_for(" CODING-PATCH ") == board.rows
    assert board.total_for(" CODING-PATCH ") == board.totals[0]
    assert board.rows_for("unknown") == ()
    with pytest.raises(KeyError):
        board.total_for("unknown")


# --- Markdown rendering -------------------------------------------------------


def test_render_has_deterministic_title_sections_and_table_structure():
    rows = [
        _row("subnet-18", track="coding-patch", attempts=2, accepted=1),
        _row("subnet-7", track="vision", attempts=1, accepted=1),
    ]
    board = build_scoreboard(rows)
    markdown = render_scoreboard_md(board)
    assert markdown == render_scoreboard_md(board)
    assert markdown == render_scoreboard_md(build_scoreboard(rows))
    assert markdown.startswith("# Bittensor Capability Map benchmark scoreboard\n")
    assert markdown.endswith("\n")
    assert "## coding-patch" in markdown
    assert "## vision" in markdown
    header = (
        "| Rank | Track | Subject | Attempts | Accepted | Pass rate | "
        "Median latency (ms) | Total cost (USD) | CPAO (USD) |"
    )
    alignment = "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    assert markdown.count(header) == 2
    assert markdown.count(alignment) == 2
    table_lines = [line for line in markdown.splitlines() if line.startswith("|")]
    assert table_lines
    assert all(line.count("|") == 10 for line in table_lines)


def test_render_empty_board_has_headers_and_empty_message():
    markdown = render_scoreboard_md(build_scoreboard([]))
    assert "No benchmark rows." in markdown
    assert "## " not in markdown
    assert "| Rank | Track | Subject |" in markdown
    assert (
        "**Tracks:** 0 | **Rows:** 0 | **Attempts:** 0 | **Accepted:** 0 | "
        "**Pass rate:** n/a | **CPAO:** n/a"
    ) in markdown
    assert markdown.endswith("\n")


def test_render_numbers_ranked_rows_and_labels_unranked_and_total_rows():
    board = build_scoreboard(
        [
            _row("ranked-b", attempts=3, accepted=3, total_cost_usd=0),
            _row("zero", attempts=0, accepted=0, total_cost_usd=0),
            _row("few", attempts=2, accepted=2, total_cost_usd=0),
            _row("ranked-a", attempts=4, accepted=4, total_cost_usd=0),
        ],
        min_attempts=3,
    )
    markdown = render_scoreboard_md(board)
    assert _cells(markdown, "ranked-a")[0] == "1"
    assert _cells(markdown, "ranked-b")[0] == "2"
    assert _cells(markdown, "few")[0] == "unranked (<3 attempts)"
    assert _cells(markdown, "zero")[0] == "unranked (no attempts)"
    assert _cells(markdown, TOTAL_LABEL)[0] == "-"


def test_render_formats_percentages_without_trailing_zeroes():
    board = build_scoreboard(
        [
            _row("half", attempts=2, accepted=1, total_cost_usd=0),
            _row("ninety", attempts=10, accepted=9, total_cost_usd=0),
            _row("zero", attempts=1, accepted=0, total_cost_usd=0),
            _row("hundred", attempts=1, accepted=1, total_cost_usd=0),
        ]
    )
    markdown = render_scoreboard_md(board)
    assert _cells(markdown, "half")[5] == "50%"
    assert _cells(markdown, "ninety")[5] == "90%"
    assert _cells(markdown, "zero")[5] == "0%"
    assert _cells(markdown, "hundred")[5] == "100%"


def test_render_formats_money_half_up_and_trims_latency():
    board = build_scoreboard(
        [
            _row(
                "rounding",
                attempts=1,
                accepted=1,
                median_latency_ms="850.500",
                total_cost_usd=Decimal("2.345"),
            ),
            _row(
                "zero",
                attempts=1,
                accepted=1,
                median_latency_ms="900.000",
                total_cost_usd=0,
            ),
            _row(
                "half",
                attempts=1,
                accepted=1,
                median_latency_ms="0.500",
                total_cost_usd=0,
            ),
        ]
    )
    markdown = render_scoreboard_md(board)
    rounding = _cells(markdown, "rounding")
    assert rounding[6] == "850.5"
    assert rounding[7] == "2.35"
    assert rounding[8] == "2.35"
    zero = _cells(markdown, "zero")
    assert zero[6] == "900"
    assert zero[7] == "0.00"
    assert zero[8] == "0.00"
    assert _cells(markdown, "half")[6] == "0.5"


def test_render_uses_na_for_undefined_pass_rate_and_cpao():
    board = build_scoreboard(
        [
            _row("unmeasured", attempts=0, accepted=0, total_cost_usd=0),
            _row("no-acceptance", attempts=2, accepted=0, total_cost_usd=5),
        ]
    )
    markdown = render_scoreboard_md(board)
    unmeasured = _cells(markdown, "unmeasured")
    assert unmeasured[5] == "n/a"
    assert unmeasured[8] == "n/a"
    no_acceptance = _cells(markdown, "no-acceptance")
    assert no_acceptance[5] == "0%"
    assert no_acceptance[8] == "n/a"

    empty_track = render_scoreboard_md(
        build_scoreboard([_row("unmeasured", attempts=0, accepted=0, total_cost_usd=0)])
    )
    total = _cells(empty_track, TOTAL_LABEL)
    assert total[5] == "n/a"
    assert total[6] == "-"
    assert total[8] == "n/a"


def test_render_marks_repeating_pass_rate_and_cpao_as_non_terminating():
    board = build_scoreboard(
        [
            _row("pass-third", attempts=3, accepted=1, total_cost_usd=0),
            _row("cost-third", attempts=3, accepted=3, total_cost_usd=1),
        ]
    )
    markdown = render_scoreboard_md(board)
    assert _cells(markdown, "pass-third")[5] == NON_TERMINATING_TEXT
    assert _cells(markdown, "cost-third")[8] == NON_TERMINATING_TEXT


def test_render_rounds_repeating_fractions_half_up_when_requested():
    board = build_scoreboard(
        [
            _row("pass-third", attempts=3, accepted=1, total_cost_usd=0),
            _row("cost-third", attempts=3, accepted=3, total_cost_usd=1),
            _row("cost-two-thirds", attempts=3, accepted=3, total_cost_usd=2),
        ],
        max_fraction_digits=2,
    )
    markdown = render_scoreboard_md(board)
    assert _cells(markdown, "pass-third")[5] == "33.33%"
    assert _cells(markdown, "cost-third")[8] == "0.33"
    assert _cells(markdown, "cost-two-thirds")[8] == "0.67"


@pytest.mark.parametrize(
    "raw, escaped",
    [
        ("|", r"\|"),
        ("<b>", r"\<b\>"),
        ("*", r"\*"),
        ("`", r"\`"),
        ("_", r"\_"),
        ("[", r"\["),
        ("]", r"\]"),
        ("#", r"\#"),
        ("\\", r"\\"),
    ],
)
def test_render_escapes_markdown_significant_subject_text(raw, escaped):
    subject = f"node{raw}end"
    markdown = render_scoreboard_md(
        build_scoreboard([_row(subject, attempts=1, accepted=1)])
    )
    assert f"| node{escaped}end |" in markdown
    assert f"| node{raw}end |" not in markdown


def test_render_preserves_display_subject_containing_spaces():
    markdown = render_scoreboard_md(build_scoreboard([_row("Subnet main")]))
    assert "| Subnet main |" in markdown


@pytest.mark.parametrize("board", [None, {}, []])
def test_render_rejects_non_scoreboard_input(board):
    with pytest.raises(ValueError, match="expected Scoreboard"):
        render_scoreboard_md(board)


def test_normal_multi_track_render_contains_no_banned_brand_terms():
    board = build_scoreboard(
        [
            _row("subnet-18", track="coding-patch"),
            _row("validator-7", track="coding-patch", attempts=4, accepted=2),
            _row("subnet-3", track="vision", attempts=5, accepted=4),
            _row("validator-2", track="vision", attempts=2, accepted=1),
        ]
    )
    markdown = render_scoreboard_md(board).casefold()
    assert BANNED_BRAND_TERMS
    for term in BANNED_BRAND_TERMS:
        assert term.casefold() not in markdown
