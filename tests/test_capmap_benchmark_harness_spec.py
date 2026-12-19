import dataclasses
import hashlib
import json
from decimal import Decimal

import pytest

from subnet_upgrade_radar.capability_map.benchmark_harness_spec import (
    REQUIRED_DISCLOSURES,
    REQUIRED_METRIC_FIELDS,
    BenchmarkSpec,
    canonical_spec_digest,
    validate_benchmark_spec,
)

TASK_SET_HASH = "sha256:" + "ab" * 32


def _raw(**overrides):
    raw = {
        "name": "sn-coding-patch",
        "version": "1.2.0",
        "task_set_hash": TASK_SET_HASH,
        "task_count": 100,
        "public_ratio": "0.8",
        "verification_command": ["python", "-m", "harness.verify", "--seed", "7"],
        "metric_fields": list(REQUIRED_METRIC_FIELDS),
        "disclosures": {name: f"{name} disclosed" for name in REQUIRED_DISCLOSURES},
        "submitter": "subnet-team",
        "grader": "independent-lab",
    }
    raw.update(overrides)
    return raw


# --- happy paths -------------------------------------------------------------


def test_validates_mapping_into_normalised_spec():
    spec = validate_benchmark_spec(_raw(name="  sn-coding-patch  ", task_set_hash="SHA256:" + "AB" * 32))
    assert isinstance(spec, BenchmarkSpec)
    assert spec.name == "sn-coding-patch"
    assert spec.task_set_hash == TASK_SET_HASH
    assert spec.public_ratio == Decimal("0.8")
    assert spec.verification_command == ("python", "-m", "harness.verify", "--seed", "7")
    assert spec.metric_fields == tuple(sorted(REQUIRED_METRIC_FIELDS))
    assert spec.disclosures == tuple(sorted((n, f"{n} disclosed") for n in REQUIRED_DISCLOSURES))


def test_split_counts_are_derived_from_ratio():
    spec = validate_benchmark_spec(_raw(task_count=40, public_ratio=0.75))
    assert (spec.public_task_count, spec.heldout_task_count) == (30, 10)


def test_existing_spec_is_returned_unchanged():
    spec = validate_benchmark_spec(_raw())
    assert validate_benchmark_spec(spec) is spec


def test_extra_metric_fields_and_disclosures_are_kept_and_deduplicated():
    spec = validate_benchmark_spec(
        _raw(
            metric_fields=list(REQUIRED_METRIC_FIELDS) + ["latency_p95", "latency_p95"],
            disclosures={**_raw()["disclosures"], "funding": "self-funded"},
        )
    )
    assert spec.metric_fields.count("latency_p95") == 1
    assert ("funding", "self-funded") in spec.disclosures


def test_dataclass_replace_revalidates_normalised_spec():
    spec = validate_benchmark_spec(_raw())
    bumped = dataclasses.replace(spec, version="1.3.0")
    assert bumped.disclosures == spec.disclosures
    with pytest.raises(ValueError, match="self-graded"):
        dataclasses.replace(spec, grader="subnet-team")


def test_to_dict_is_json_serialisable_with_plain_ratio():
    data = validate_benchmark_spec(_raw(public_ratio=Decimal("0.80"))).to_dict()
    assert data["public_ratio"] == "0.8"
    assert data["disclosures"]["data_sources"] == "data_sources disclosed"
    json.dumps(data)


# --- canonical digest --------------------------------------------------------


def test_digest_is_sha256_of_canonical_json():
    spec = validate_benchmark_spec(_raw())
    payload = json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    expected = "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert canonical_spec_digest(spec) == expected
    assert canonical_spec_digest(_raw()) == expected


def test_digest_ignores_formatting_and_ordering_differences():
    reordered = _raw(
        public_ratio=Decimal("0.800"),
        metric_fields=list(reversed(REQUIRED_METRIC_FIELDS)),
        disclosures=dict(reversed(list(_raw()["disclosures"].items()))),
        grader=" independent-lab ",
    )
    assert canonical_spec_digest(reordered) == canonical_spec_digest(_raw())


@pytest.mark.parametrize(
    "override",
    [
        {"version": "1.2.1"},
        {"task_set_hash": "sha256:" + "cd" * 32},
        {"public_ratio": "0.7"},
        {"verification_command": ["python", "-m", "harness.verify", "--seed", "8"]},
        {"grader": "other-lab"},
    ],
)
def test_digest_changes_with_material_fields(override):
    assert canonical_spec_digest(_raw(**override)) != canonical_spec_digest(_raw())


def test_digest_rejects_invalid_spec():
    with pytest.raises(ValueError):
        canonical_spec_digest(_raw(grader="subnet-team"))


# --- rejections --------------------------------------------------------------


@pytest.mark.parametrize("grader", ["subnet-team", "SUBNET-TEAM", "self", "Submitter"])
def test_rejects_self_graded_submissions(grader):
    with pytest.raises(ValueError, match="self-graded"):
        validate_benchmark_spec(_raw(grader=grader))


@pytest.mark.parametrize(
    "task_set_hash",
    ["", "ab" * 32, "sha256:" + "ab" * 31, "sha256:" + "zz" * 32, "md5:" + "ab" * 16, None],
)
def test_rejects_unpinned_task_set_hash(task_set_hash):
    with pytest.raises(ValueError, match="task_set_hash"):
        validate_benchmark_spec(_raw(task_set_hash=task_set_hash))


@pytest.mark.parametrize("ratio", [0, 1, "1.0", "-0.1", "1.5", "nan", "inf", "abc", True, None])
def test_rejects_ratio_outside_open_unit_interval(ratio):
    with pytest.raises(ValueError, match="public_ratio"):
        validate_benchmark_spec(_raw(public_ratio=ratio))


def test_rejects_ratio_that_does_not_split_tasks_evenly():
    with pytest.raises(ValueError, match="whole public and held-out"):
        validate_benchmark_spec(_raw(task_count=10, public_ratio="0.55"))


@pytest.mark.parametrize("task_count", [0, 1, -5, 10.0, True, "100"])
def test_rejects_invalid_task_count(task_count):
    with pytest.raises(ValueError, match="task_count"):
        validate_benchmark_spec(_raw(task_count=task_count))


@pytest.mark.parametrize(
    "command, message",
    [
        ("python -m harness.verify", "argv list"),
        ([], "argv list"),
        (None, "argv list"),
        (["python", ""], "non-empty"),
        (["python", 3], "non-empty"),
        (["bash", "-c", "verify | tee out"], "shell metacharacters"),
        (["verify", "--out", "$HOME/out"], "shell metacharacters"),
        (["verify", "tasks/*.json"], "shell metacharacters"),
        (["docker", "run", "harness:latest"], "latest"),
        (["npx", "verifier@LATEST"], "latest"),
    ],
)
def test_rejects_non_deterministic_verification_command(command, message):
    with pytest.raises(ValueError, match=message):
        validate_benchmark_spec(_raw(verification_command=command))


def test_rejects_missing_cost_per_accepted_outcome_fields():
    fields = [f for f in REQUIRED_METRIC_FIELDS if f != "review_cost"]
    with pytest.raises(ValueError, match="review_cost"):
        validate_benchmark_spec(_raw(metric_fields=fields))


def test_rejects_metric_fields_given_as_string():
    with pytest.raises(ValueError, match="metric_fields"):
        validate_benchmark_spec(_raw(metric_fields="compute_cost"))


def test_rejects_missing_or_blank_disclosures():
    disclosures = dict(_raw()["disclosures"])
    del disclosures["conflicts_of_interest"]
    with pytest.raises(ValueError, match="conflicts_of_interest"):
        validate_benchmark_spec(_raw(disclosures=disclosures))
    with pytest.raises(ValueError, match="disclosure model_provenance"):
        validate_benchmark_spec(_raw(disclosures={**_raw()["disclosures"], "model_provenance": "  "}))


def test_rejects_duplicate_disclosure_after_stripping():
    with pytest.raises(ValueError, match="duplicate disclosure"):
        validate_benchmark_spec(_raw(disclosures={**_raw()["disclosures"], " data_sources ": "again"}))


def test_rejects_non_mapping_disclosures():
    with pytest.raises(ValueError, match="disclosures must be"):
        validate_benchmark_spec(_raw(disclosures=["model_provenance"]))


@pytest.mark.parametrize("name", ["name", "version", "submitter", "grader"])
def test_rejects_blank_identity_fields(name):
    with pytest.raises(ValueError, match=name):
        validate_benchmark_spec(_raw(**{name: "   "}))


def test_rejects_missing_and_unknown_mapping_keys():
    raw = _raw()
    del raw["task_set_hash"]
    with pytest.raises(ValueError, match="missing fields: task_set_hash"):
        validate_benchmark_spec(raw)
    with pytest.raises(ValueError, match="unknown fields: self_score"):
        validate_benchmark_spec(_raw(self_score=1.0))


def test_rejects_non_mapping_spec():
    with pytest.raises(ValueError, match="spec must be"):
        validate_benchmark_spec([("name", "x")])
