import json
import math

import pytest

from subnet_upgrade_radar.validator_vtrust_drift_detector import (
    DEFAULT_WINDOW,
    VtrustDrift,
    detectValidatorVtrustDrift,
)


def _series(values, start=100):
    return [{"block": start + i, "vtrust": v} for i, v in enumerate(values)]


STEP_UP = [0.5, 0.5, 0.5, 0.5, 0.9, 0.9, 0.9, 0.9]


def test_step_up_yields_single_peak_event():
    events = detectValidatorVtrustDrift(_series(STEP_UP), {"window": 2, "threshold": 0.1})
    assert events == [
        VtrustDrift(
            block=104,
            direction="up",
            magnitude=0.4,
            before_mean=0.5,
            after_mean=0.9,
            window=2,
            detail=(
                "Validator vtrust drifted up by 0.4000 at block 104 "
                "(mean 0.5000 -> 0.9000 over 2-point windows)."
            ),
        )
    ]


def test_step_down_reports_down_direction():
    values = [0.8] * 3 + [0.2] * 3
    [event] = detectValidatorVtrustDrift(_series(values, start=0), {"window": 3, "threshold": 0.05})
    assert event.block == 3
    assert event.direction == "down"
    assert event.magnitude == 0.6
    assert (event.before_mean, event.after_mean) == (0.8, 0.2)


def test_up_then_down_yields_two_events_in_block_order():
    values = [0.3] * 3 + [0.7] * 3 + [0.3] * 3
    events = detectValidatorVtrustDrift(_series(values), {"window": 3, "threshold": 0.1})
    assert [(e.block, e.direction, e.magnitude) for e in events] == [
        (103, "up", 0.4),
        (106, "down", 0.4),
    ]


def test_flat_series_has_no_drift():
    assert detectValidatorVtrustDrift(_series([0.6] * 12)) == []


def test_change_below_threshold_is_ignored():
    values = [0.50] * 4 + [0.53] * 4
    assert detectValidatorVtrustDrift(_series(values), {"window": 4, "threshold": 0.05}) == []


def test_change_equal_to_threshold_counts():
    values = [0.5] * 2 + [0.75] * 2
    [event] = detectValidatorVtrustDrift(_series(values), {"window": 2, "threshold": 0.25})
    assert event.magnitude == 0.25


def test_defaults_apply_when_options_omitted_or_none():
    values = [0.2] * DEFAULT_WINDOW + [0.9] * DEFAULT_WINDOW
    expected = detectValidatorVtrustDrift(_series(values), {"window": 5, "threshold": 0.05})
    assert detectValidatorVtrustDrift(_series(values)) == expected
    assert detectValidatorVtrustDrift(_series(values), None) == expected
    assert detectValidatorVtrustDrift(_series(values), {}) == expected
    assert [e.block for e in expected] == [105]


def test_series_shorter_than_two_windows_is_empty():
    assert detectValidatorVtrustDrift([]) == []
    assert detectValidatorVtrustDrift(_series([0.1, 0.9, 0.1]), {"window": 2}) == []


def test_window_of_one_compares_adjacent_points():
    events = detectValidatorVtrustDrift(_series([0.1, 0.1, 0.6, 0.6]), {"window": 1, "threshold": 0.2})
    assert [(e.block, e.direction, e.magnitude) for e in events] == [(102, "up", 0.5)]


def test_ramp_reports_one_event_at_largest_shift():
    values = [0.0, 0.0, 0.2, 0.4, 0.6, 0.6]
    events = detectValidatorVtrustDrift(_series(values), {"window": 2, "threshold": 0.1})
    assert len(events) == 1
    assert events[0].block == 103
    assert events[0].direction == "up"
    assert events[0].magnitude == 0.4


def test_input_order_and_pair_form_do_not_change_result():
    points = _series(STEP_UP)
    pairs = [(p["block"], p["vtrust"]) for p in points]
    options = {"window": 2, "threshold": 0.1}
    expected = detectValidatorVtrustDrift(points, options)
    assert detectValidatorVtrustDrift(list(reversed(points)), options) == expected
    assert detectValidatorVtrustDrift(pairs[::2] + pairs[1::2], options) == expected
    assert detectValidatorVtrustDrift(iter(points), options) == expected


def test_float_noise_is_rounded_out():
    values = [0.1, 0.2, 0.7, 0.7]
    [event] = detectValidatorVtrustDrift(_series(values), {"window": 2, "threshold": 0.1})
    assert event.before_mean == 0.15
    assert event.after_mean == 0.7
    assert event.magnitude == 0.55


def test_integer_vtrust_and_threshold_are_accepted():
    [event] = detectValidatorVtrustDrift(_series([0, 1]), {"window": 1, "threshold": 1})
    assert event.after_mean == 1.0
    assert isinstance(event.magnitude, float)


def test_to_dict_and_to_json_are_deterministic():
    [event] = detectValidatorVtrustDrift(_series(STEP_UP), {"window": 2, "threshold": 0.1})
    data = event.to_dict()
    assert data["block"] == 104
    assert data["direction"] == "up"
    assert json.loads(event.to_json()) == data
    assert event.to_json() == json.dumps(data, sort_keys=True)


@pytest.mark.parametrize("series", ["abc", b"abc", {"block": 1, "vtrust": 0.5}, 42, None])
def test_rejects_non_iterable_series(series):
    with pytest.raises(TypeError):
        detectValidatorVtrustDrift(series)


@pytest.mark.parametrize(
    "point, error",
    [
        (0.5, TypeError),
        ({"block": 1}, ValueError),
        ({"vtrust": 0.5}, ValueError),
        ((1, 0.5, 2), ValueError),
        ({"block": "1", "vtrust": 0.5}, TypeError),
        ({"block": True, "vtrust": 0.5}, TypeError),
        ({"block": -1, "vtrust": 0.5}, ValueError),
        ({"block": 1, "vtrust": "0.5"}, TypeError),
        ({"block": 1, "vtrust": False}, TypeError),
        ({"block": 1, "vtrust": 1.5}, ValueError),
        ({"block": 1, "vtrust": -0.1}, ValueError),
        ({"block": 1, "vtrust": math.nan}, ValueError),
        ({"block": 1, "vtrust": math.inf}, ValueError),
    ],
)
def test_rejects_invalid_points(point, error):
    with pytest.raises(error):
        detectValidatorVtrustDrift([point])


def test_rejects_duplicate_blocks():
    with pytest.raises(ValueError, match="duplicate block 7"):
        detectValidatorVtrustDrift([(7, 0.1), (7, 0.2)])


@pytest.mark.parametrize(
    "options, error",
    [
        ([("window", 2)], TypeError),
        ({"window": 0}, ValueError),
        ({"window": 2.0}, TypeError),
        ({"window": True}, TypeError),
        ({"threshold": 0}, ValueError),
        ({"threshold": -0.1}, ValueError),
        ({"threshold": math.nan}, ValueError),
        ({"threshold": "0.1"}, TypeError),
        ({"windw": 3}, ValueError),
    ],
)
def test_rejects_invalid_options(options, error):
    with pytest.raises(error):
        detectValidatorVtrustDrift(_series(STEP_UP), options)
