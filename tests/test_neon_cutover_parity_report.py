import copy

import pytest

from subnet_upgrade_radar.neon_cutover_parity_report import build_parity_report, render_parity_markdown


def _events(*pairs):
    return [{"trigger": trigger, "operation": operation} for trigger, operation in pairs]


HISTORY = _events(("alerts_audit", "INSERT"), ("alerts_audit", "UPDATE"), ("alerts_audit", "DELETE"))

SQLITE = {
    "alerts": {"row_count": 42, "max_rowid": 57, "trigger_events": HISTORY},
    "snapshots": {"row_count": 3, "max_rowid": 3},
}

POSTGRES = {
    "alerts": {"row_count": 42, "sequence_last_value": 57, "trigger_events": HISTORY},
    "snapshots": {"row_count": 3, "sequence_last_value": 3},
}


def _with(snapshot, table, **fields):
    updated = copy.deepcopy(snapshot)
    updated[table].update(fields)
    return updated


def test_matching_snapshots_are_ready():
    report = build_parity_report(SQLITE, POSTGRES)
    assert report["ready"] is True
    assert report["issues"] == []
    assert report["tables_compared"] == 2
    assert report["tables_in_parity"] == 2
    alerts = report["tables"][0]
    assert alerts["table"] == "alerts"
    assert alerts["postgres_next_sequence_value"] == 58
    assert alerts["sequence_headroom"] == 0
    assert alerts["first_trigger_divergence"] is None
    assert alerts["trigger_count_deltas"] == []


def test_tables_are_reported_in_sorted_order():
    sqlite = {"zeta": SQLITE["snapshots"], "alpha": SQLITE["snapshots"]}
    postgres = {"alpha": POSTGRES["snapshots"], "zeta": POSTGRES["snapshots"]}
    report = build_parity_report(sqlite, postgres)
    assert [table["table"] for table in report["tables"]] == ["alpha", "zeta"]


def test_row_count_mismatch_blocks_cutover():
    report = build_parity_report(SQLITE, _with(POSTGRES, "alerts", row_count=40))
    assert report["ready"] is False
    assert report["tables"][0]["row_delta"] == -2
    assert report["issues"] == [{
        "table": "alerts",
        "check": "row_count",
        "detail": "alerts: SQLite has 42 rows, PostgreSQL has 40.",
    }]


def test_sequence_behind_max_rowid_is_flagged():
    report = build_parity_report(SQLITE, _with(POSTGRES, "alerts", sequence_last_value=50))
    alerts = report["tables"][0]
    assert alerts["sequence_headroom"] == -7
    assert [issue["check"] for issue in report["issues"]] == ["sequence_watermark"]
    assert "51 does not exceed SQLite max rowid 57" in report["issues"][0]["detail"]


def test_uncalled_sequence_returns_last_value_next():
    postgres = _with(POSTGRES, "alerts", sequence_last_value=57, sequence_is_called=False)
    report = build_parity_report(SQLITE, postgres)
    assert report["tables"][0]["postgres_next_sequence_value"] == 57
    assert [issue["check"] for issue in report["issues"]] == ["sequence_watermark"]

    fresh = build_parity_report(
        {"t": {"row_count": 0, "max_rowid": 0}},
        {"t": {"row_count": 0, "sequence_last_value": 1, "sequence_is_called": False}},
    )
    assert fresh["ready"] is True
    assert fresh["tables"][0]["sequence_headroom"] == 0


def test_sequence_ahead_of_rowid_is_allowed():
    report = build_parity_report(SQLITE, _with(POSTGRES, "alerts", sequence_last_value=1000))
    assert report["ready"] is True
    assert report["tables"][0]["sequence_headroom"] == 943


def test_trigger_history_missing_event_reports_counts_and_divergence():
    postgres = _with(POSTGRES, "alerts", trigger_events=HISTORY[:2])
    report = build_parity_report(SQLITE, postgres)
    alerts = report["tables"][0]
    assert alerts["first_trigger_divergence"] == 2
    assert alerts["trigger_count_deltas"] == [
        {"trigger": "alerts_audit", "operation": "DELETE", "sqlite": 1, "postgres": 0},
    ]
    assert report["issues"][0]["detail"] == "alerts: trigger event histories diverge at position 2."


def test_trigger_history_reordering_is_detected_without_count_deltas():
    reordered = [HISTORY[1], HISTORY[0], HISTORY[2]]
    report = build_parity_report(SQLITE, _with(POSTGRES, "alerts", trigger_events=reordered))
    alerts = report["tables"][0]
    assert alerts["first_trigger_divergence"] == 0
    assert alerts["trigger_count_deltas"] == []
    assert alerts["in_parity"] is False


def test_operations_are_case_insensitive():
    lower = _events(("alerts_audit", "insert"), ("alerts_audit", "update"), ("alerts_audit", "delete"))
    report = build_parity_report(SQLITE, _with(POSTGRES, "alerts", trigger_events=lower))
    assert report["ready"] is True


def test_missing_tables_on_either_side():
    sqlite = dict(SQLITE, legacy={"row_count": 1, "max_rowid": 1})
    postgres = dict(POSTGRES, extra={"row_count": 0, "sequence_last_value": 1})
    report = build_parity_report(sqlite, postgres)
    assert report["ready"] is False
    assert report["tables_compared"] == 2
    assert report["issues"] == [
        {"table": "extra", "check": "table_missing", "detail": "extra: missing from SQLite."},
        {"table": "legacy", "check": "table_missing", "detail": "legacy: missing from PostgreSQL."},
    ]


def test_empty_snapshots_are_trivially_ready():
    report = build_parity_report({}, {})
    assert report == {"ready": True, "tables_compared": 0, "tables_in_parity": 0, "tables": [], "issues": []}


def test_report_is_deterministic_and_does_not_mutate_inputs():
    sqlite, postgres = copy.deepcopy(SQLITE), copy.deepcopy(POSTGRES)
    first = build_parity_report(sqlite, postgres)
    second = build_parity_report(sqlite, postgres)
    assert first == second
    assert sqlite == SQLITE and postgres == POSTGRES
    assert render_parity_markdown(first) == render_parity_markdown(second)


@pytest.mark.parametrize(
    "sqlite, postgres, error",
    [
        ([], POSTGRES, TypeError),
        (SQLITE, "nope", TypeError),
        ({"": SQLITE["alerts"]}, POSTGRES, ValueError),
        ({"alerts": 5}, POSTGRES, TypeError),
        (_with(SQLITE, "alerts", row_count=-1), POSTGRES, ValueError),
        (_with(SQLITE, "alerts", row_count=True), POSTGRES, TypeError),
        (_with(SQLITE, "alerts", max_rowid=None), POSTGRES, TypeError),
        (SQLITE, _with(POSTGRES, "alerts", sequence_last_value=0), ValueError),
        (SQLITE, _with(POSTGRES, "alerts", sequence_last_value="57"), TypeError),
        (SQLITE, _with(POSTGRES, "alerts", sequence_is_called="yes"), TypeError),
        (_with(SQLITE, "alerts", trigger_events="INSERT"), POSTGRES, TypeError),
        (_with(SQLITE, "alerts", trigger_events=["INSERT"]), POSTGRES, TypeError),
        (_with(SQLITE, "alerts", trigger_events=_events(("", "INSERT"))), POSTGRES, ValueError),
        (SQLITE, _with(POSTGRES, "alerts", trigger_events=_events(("t", "TRUNCATE"))), ValueError),
    ],
)
def test_invalid_inputs_raise(sqlite, postgres, error):
    with pytest.raises(error):
        build_parity_report(sqlite, postgres)


def test_markdown_ready_report():
    text = render_parity_markdown(build_parity_report(SQLITE, POSTGRES))
    assert text.startswith("# Graded cutover parity report: SQLite to PostgreSQL staging\n")
    assert "Verdict: **READY** (2/2 tables in parity)" in text
    assert "| alerts | 42/42 | 57 | 58 | 3/3 | ok |" in text
    assert "## Issues" not in text
    assert "private repo" in text and "public repo" in text
    assert text.endswith("-- The Ormas team\n")


def test_markdown_blocked_report_lists_issues():
    report = build_parity_report(SQLITE, _with(POSTGRES, "snapshots", row_count=2))
    text = render_parity_markdown(report)
    assert "Verdict: **BLOCKED** (1/2 tables in parity)" in text
    assert "| snapshots | 3/2 | 3 | 4 | 0/0 | mismatch |" in text
    assert "- [row_count] snapshots: SQLite has 3 rows, PostgreSQL has 2." in text
