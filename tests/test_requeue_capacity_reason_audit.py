import pytest

from subnet_upgrade_radar.requeue_capacity_reason_audit import (
    BOTH,
    MINER,
    PUBLIC_ACCEPTANCE,
    UNCLASSIFIED,
    CapacityReasonVerdict,
    audit_record,
    audit_requeue_capacity_reasons,
    classify_reason,
    normalize_reason,
    render_markdown,
    summarize,
)


def _record(job_id="job_a", reason="acceptance_capacity", **counts):
    return {"job_id": job_id, "capacity_reason": reason, **counts}


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("acceptance_capacity", PUBLIC_ACCEPTANCE),
        ("Public Acceptance Capacity", PUBLIC_ACCEPTANCE),
        ("  acceptance-queue-full ", PUBLIC_ACCEPTANCE),
        ("miner_capacity", MINER),
        ("Miner concurrency limit", MINER),
        ("MINER-BUSY", MINER),
        ("disk full", UNCLASSIFIED),
        ("", UNCLASSIFIED),
    ],
)
def test_classify_reason(reason, expected):
    assert classify_reason(reason) == expected


def test_normalize_reason_collapses_separators():
    assert normalize_reason("  Miner -  Job\tLimit ") == "miner_job_limit"


def test_classify_reason_rejects_non_string():
    with pytest.raises(ValueError, match="capacity_reason"):
        classify_reason(None)


def test_reason_only_record_uses_declared_class():
    verdict = audit_record(_record(reason="miner_busy"))
    assert verdict == CapacityReasonVerdict(
        job_id="job_a",
        declared=MINER,
        evidence=None,
        classification=MINER,
        consistent=True,
        detail="No capacity counts given; using the stated capacity_reason.",
    )


def test_public_reason_matching_counts_is_consistent():
    verdict = audit_record(_record(acceptance_in_flight=4, acceptance_limit=4,
                                   miner_active_jobs=1, miner_job_limit=3))
    assert verdict.evidence == PUBLIC_ACCEPTANCE
    assert verdict.classification == PUBLIC_ACCEPTANCE
    assert verdict.consistent


def test_public_reason_but_miner_saturated_is_reclassified():
    verdict = audit_record(_record(acceptance_in_flight=1, acceptance_limit=4,
                                   miner_active_jobs=3, miner_job_limit=3))
    assert verdict.declared == PUBLIC_ACCEPTANCE
    assert verdict.classification == MINER
    assert not verdict.consistent
    assert MINER in verdict.detail


def test_miner_reason_but_acceptance_saturated_is_reclassified():
    verdict = audit_record(_record(reason="miner_capacity",
                                   acceptance_in_flight=5, acceptance_limit=4))
    assert verdict.classification == PUBLIC_ACCEPTANCE
    assert not verdict.consistent


def test_both_saturated_keeps_declared_class():
    verdict = audit_record(_record(reason="miner_capacity",
                                   acceptance_in_flight=4, acceptance_limit=4,
                                   miner_active_jobs=2, miner_job_limit=2))
    assert verdict.evidence == BOTH
    assert verdict.classification == MINER
    assert verdict.consistent


def test_known_reason_without_saturation_is_inconsistent():
    verdict = audit_record(_record(miner_active_jobs=0, miner_job_limit=2))
    assert verdict.evidence == UNCLASSIFIED
    assert verdict.classification == UNCLASSIFIED
    assert not verdict.consistent
    assert "no capacity limit was reached" in verdict.detail


def test_unknown_reason_falls_back_to_counts():
    verdict = audit_record(_record(reason="slots", miner_active_jobs=2, miner_job_limit=2))
    assert verdict.declared == UNCLASSIFIED
    assert verdict.classification == MINER
    assert verdict.consistent


def test_unknown_reason_and_no_saturation_is_inconsistent():
    verdict = audit_record(_record(reason="slots", acceptance_in_flight=0, acceptance_limit=1))
    assert verdict.classification == UNCLASSIFIED
    assert not verdict.consistent


def test_job_id_is_stripped():
    assert audit_record(_record(job_id="  job_x ")).job_id == "job_x"


@pytest.mark.parametrize("record", [None, "job_a", ["job_a"]])
def test_rejects_non_mapping_record(record):
    with pytest.raises(ValueError, match="mapping"):
        audit_record(record)


@pytest.mark.parametrize("job_id", [None, "", "   ", 7])
def test_rejects_bad_job_id(job_id):
    with pytest.raises(ValueError, match="job_id"):
        audit_record(_record(job_id=job_id))


def test_rejects_missing_capacity_reason():
    with pytest.raises(ValueError, match="capacity_reason"):
        audit_record({"job_id": "job_a"})


@pytest.mark.parametrize("value", [-1, 1.5, "3", True])
def test_rejects_bad_counts(value):
    with pytest.raises(ValueError, match="miner_active_jobs"):
        audit_record(_record(miner_active_jobs=value, miner_job_limit=3))


def test_rejects_half_given_pair():
    with pytest.raises(ValueError, match="given together"):
        audit_record(_record(acceptance_in_flight=2))


def test_rejects_zero_limit():
    with pytest.raises(ValueError, match="acceptance_limit must be positive"):
        audit_record(_record(acceptance_in_flight=0, acceptance_limit=0))


def test_audit_many_sorts_by_job_id_and_is_deterministic():
    records = [
        _record(job_id="job_c", reason="miner_capacity"),
        _record(job_id="job_a"),
        _record(job_id="job_b", reason="unknown"),
    ]
    first = audit_requeue_capacity_reasons(records)
    second = audit_requeue_capacity_reasons(list(reversed(records)))
    assert [v.job_id for v in first] == ["job_a", "job_b", "job_c"]
    assert first == second


def test_audit_many_accepts_empty_input():
    assert audit_requeue_capacity_reasons([]) == []


def test_audit_many_rejects_duplicate_job_ids():
    with pytest.raises(ValueError, match="duplicate job_id: job_a"):
        audit_requeue_capacity_reasons([_record(), _record(job_id=" job_a")])


@pytest.mark.parametrize("records", ["job_a", b"job_a", {"job_id": "job_a"}])
def test_audit_many_rejects_non_iterable_of_records(records):
    with pytest.raises(ValueError, match="iterable of mappings"):
        audit_requeue_capacity_reasons(records)


def test_summarize_counts_classes_and_inconsistencies():
    verdicts = audit_requeue_capacity_reasons([
        _record(job_id="job_a"),
        _record(job_id="job_b", reason="miner_busy"),
        _record(job_id="job_c", acceptance_in_flight=0, acceptance_limit=2,
                miner_active_jobs=2, miner_job_limit=2),
        _record(job_id="job_d", reason="other"),
    ])
    assert summarize(verdicts) == {
        PUBLIC_ACCEPTANCE: 1,
        MINER: 2,
        BOTH: 0,
        UNCLASSIFIED: 1,
        "inconsistent": 1,
    }


def test_render_markdown_lists_flagged_jobs_and_is_signed():
    verdicts = audit_requeue_capacity_reasons([
        _record(job_id="job_a"),
        _record(job_id="job_b", miner_active_jobs=1, miner_job_limit=1),
    ])
    text = render_markdown(verdicts)
    assert text == (
        "## Provisional requeue capacity reasons\n"
        "\n"
        "- Public acceptance capacity: 1\n"
        "- Miner capacity: 1\n"
        "- Both: 0\n"
        "- Unclassified: 0\n"
        "- Inconsistent capacity_reason: 1\n"
        "\n"
        "| job_id | classification | detail |\n"
        "| --- | --- | --- |\n"
        "| job_b | miner_capacity | capacity_reason says public_acceptance_capacity"
        " but the capacity counts show miner_capacity. |\n"
        "\n"
        "-- The Ormas team\n"
    )


def test_render_markdown_without_flagged_jobs_has_no_table():
    text = render_markdown([])
    assert "| job_id |" not in text
    assert text.endswith("-- The Ormas team\n")
