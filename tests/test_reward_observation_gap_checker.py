import pytest

from subnet_upgrade_radar.reward_observation_gap_checker import (
    DEFAULT_SN76_TEMPO,
    STATUS_OK,
    STATUS_RECOVERED,
    STATUS_UNRECOVERED,
    EpochGap,
    GapReport,
    check_reward_observation_gaps,
    format_gap_report,
)


def _blocks_for_epochs(epochs, tempo=10, offset=0):
    return [offset + epoch * tempo + 3 for epoch in epochs]


def test_full_coverage_reports_no_gaps():
    report = check_reward_observation_gaps(
        _blocks_for_epochs(range(5)), start_block=0, end_block=49, tempo=10
    )
    assert report.gaps == ()
    assert report.expected_windows == 5
    assert report.missed_windows == 0
    assert report.observed_epochs == (0, 1, 2, 3, 4)
    assert report.continuity_ok is True
    assert report.status == STATUS_OK


def test_outage_gap_with_catchup_is_recovered():
    report = check_reward_observation_gaps(
        _blocks_for_epochs([0, 1, 4, 5, 6]), start_block=0, end_block=69, tempo=10
    )
    assert report.gaps == (
        EpochGap(
            first_epoch=2,
            last_epoch=3,
            first_block=20,
            last_block=39,
            catchup_windows=3,
            recovered=True,
        ),
    )
    assert report.gaps[0].missed_windows == 2
    assert report.missed_windows == 2
    assert report.status == STATUS_RECOVERED


def test_short_catchup_is_not_recovered():
    report = check_reward_observation_gaps(
        _blocks_for_epochs([0, 2, 4, 5]),
        start_block=0,
        end_block=59,
        tempo=10,
        min_catchup_windows=2,
    )
    assert [(g.first_epoch, g.last_epoch) for g in report.gaps] == [(1, 1), (3, 3)]
    assert [g.catchup_windows for g in report.gaps] == [1, 2]
    assert [g.recovered for g in report.gaps] == [False, True]
    assert report.continuity_ok is False
    assert report.status == STATUS_UNRECOVERED


def test_trailing_outage_has_no_catchup():
    report = check_reward_observation_gaps(
        _blocks_for_epochs([0, 1]), start_block=0, end_block=39, tempo=10
    )
    (gap,) = report.gaps
    assert (gap.first_epoch, gap.last_epoch) == (2, 3)
    assert gap.catchup_windows == 0
    assert gap.recovered is False


def test_leading_gap_and_empty_store():
    leading = check_reward_observation_gaps(
        _blocks_for_epochs([1, 2]), start_block=0, end_block=29, tempo=10
    )
    assert [(g.first_epoch, g.catchup_windows) for g in leading.gaps] == [(0, 2)]

    empty = check_reward_observation_gaps([], start_block=0, end_block=29, tempo=10)
    assert empty.missed_windows == 3
    assert len(empty.gaps) == 1
    assert empty.status == STATUS_UNRECOVERED


def test_epoch_offset_partial_windows_and_ignored_observations():
    report = check_reward_observation_gaps(
        [{"block": 105}, {"block": 135}, 99, 160, 135],
        start_block=108,
        end_block=137,
        tempo=10,
        epoch_offset=100,
        min_catchup_windows=1,
    )
    assert (report.first_epoch, report.last_epoch) == (0, 3)
    assert report.observed_epochs == (0, 3)
    assert report.ignored_observations == 2
    (gap,) = report.gaps
    assert (gap.first_block, gap.last_block) == (110, 129)
    assert gap.recovered is True


def test_defaults_use_sn76_tempo_and_are_deterministic():
    observations = [5, 2 * DEFAULT_SN76_TEMPO + 1, 3 * DEFAULT_SN76_TEMPO]
    kwargs = {"start_block": 0, "end_block": 4 * DEFAULT_SN76_TEMPO - 1}
    first = check_reward_observation_gaps(observations, **kwargs)
    second = check_reward_observation_gaps(list(reversed(observations)), **kwargs)
    assert first == second
    assert first.tempo == DEFAULT_SN76_TEMPO
    assert [(g.first_epoch, g.recovered) for g in first.gaps] == [(1, True)]


def test_format_gap_report_is_signed_and_stable():
    report = check_reward_observation_gaps(
        _blocks_for_epochs([0, 3]), start_block=0, end_block=39, tempo=10
    )
    assert format_gap_report(report) == (
        "SN76 reward-observation gap check: unrecovered\n"
        "Epochs 0-3 (tempo 10): 2 of 4 windows missed\n"
        "- epochs 1-2 (blocks 10-29): 2 missed, 1 catch-up windows, not recovered\n"
        "-- The Ormas team"
    )


def test_format_gap_report_rejects_other_types():
    with pytest.raises(TypeError):
        format_gap_report({"status": "ok"})


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"tempo": 0}, ValueError),
        ({"tempo": True}, TypeError),
        ({"tempo": 10.0}, TypeError),
        ({"epoch_offset": -1}, ValueError),
        ({"start_block": -1}, ValueError),
        ({"start_block": 5, "epoch_offset": 10}, ValueError),
        ({"end_block": 0, "start_block": 5}, ValueError),
        ({"min_catchup_windows": 0}, ValueError),
        ({"min_catchup_windows": "2"}, TypeError),
    ],
)
def test_invalid_arguments(kwargs, error):
    params = {"start_block": 0, "end_block": 99, "tempo": 10}
    params.update(kwargs)
    with pytest.raises(error):
        check_reward_observation_gaps([1], **params)


@pytest.mark.parametrize(
    "observations, error",
    [
        (None, TypeError),
        ("123", TypeError),
        ({"block": 1}, TypeError),
        ([1.5], TypeError),
        ([True], TypeError),
        ([-3], ValueError),
        ([{"height": 3}], ValueError),
        ([{"block": "3"}], TypeError),
    ],
)
def test_invalid_observations(observations, error):
    with pytest.raises(error):
        check_reward_observation_gaps(
            observations, start_block=0, end_block=99, tempo=10
        )


def test_report_is_immutable():
    report = check_reward_observation_gaps([1], start_block=0, end_block=9, tempo=10)
    assert isinstance(report, GapReport)
    with pytest.raises(AttributeError):
        report.tempo = 5
