import pytest

from subnet_upgrade_radar.ops_alert_flap_dampener import (
    AlertState,
    DampenerConfig,
    SweepDecision,
    replay,
    step,
)

H, U = True, False


def actions(sweeps, config, initial=None):
    return [decision.action for decision in replay(sweeps, config, initial)]


def test_pages_only_after_n_consecutive_unhealthy_sweeps():
    config = DampenerConfig(page_after=3, resolve_after=2)
    assert actions([U, U, U, U], config) == [None, None, "page", None]


def test_healthy_sweep_resets_unhealthy_streak():
    config = DampenerConfig(page_after=3, resolve_after=2)
    assert actions([U, U, H, U, U, H], config) == [None] * 6


def test_resolves_only_after_m_consecutive_healthy_sweeps():
    config = DampenerConfig(page_after=1, resolve_after=3)
    assert actions([U, H, H, H, H], config) == ["page", None, None, "resolve", None]


def test_unhealthy_sweep_resets_healthy_streak_while_firing():
    config = DampenerConfig(page_after=1, resolve_after=2)
    assert actions([U, H, U, H, U, H, H], config) == [
        "page", None, None, None, None, None, "resolve",
    ]


def test_flapping_check_never_pages():
    config = DampenerConfig(page_after=2, resolve_after=2)
    assert actions([U, H] * 10, config) == [None] * 20


def test_thresholds_of_one_follow_raw_health():
    config = DampenerConfig(page_after=1, resolve_after=1)
    assert actions([U, U, H, H, U], config) == ["page", None, "resolve", None, "page"]


def test_full_cycle_can_page_again():
    config = DampenerConfig(page_after=2, resolve_after=2)
    sweeps = [U, U, H, H, U, U]
    assert actions(sweeps, config) == [None, "page", None, "resolve", None, "page"]


def test_replay_reports_state_after_each_sweep():
    config = DampenerConfig(page_after=2, resolve_after=2)
    assert replay([U, U, H], config) == [
        SweepDecision(sweep=0, healthy=U, state=AlertState(False, 1), action=None),
        SweepDecision(sweep=1, healthy=U, state=AlertState(True, 0), action="page"),
        SweepDecision(sweep=2, healthy=H, state=AlertState(True, 1), action=None),
    ]


def test_replay_resumes_from_initial_state():
    config = DampenerConfig(page_after=3, resolve_after=3)
    assert actions([H], config, AlertState(firing=True, streak=2)) == ["resolve"]
    assert actions([U], config, AlertState(firing=False, streak=2)) == ["page"]


def test_replay_accepts_any_iterable_and_empty_history():
    config = DampenerConfig(page_after=2, resolve_after=2)
    assert replay([], config) == []
    assert actions(iter((U, U)), config) == [None, "page"]


def test_replay_is_deterministic():
    config = DampenerConfig(page_after=2, resolve_after=3)
    sweeps = [U, U, H, U, H, H, H, U, U, U]
    assert replay(sweeps, config) == replay(list(sweeps), config)


def test_step_is_pure_and_does_not_mutate_state():
    config = DampenerConfig(page_after=2, resolve_after=2)
    state = AlertState()
    new_state, action = step(state, U, config)
    assert state == AlertState(firing=False, streak=0)
    assert (new_state, action) == (AlertState(firing=False, streak=1), None)


def test_step_clamps_oversized_streak_into_a_transition():
    config = DampenerConfig(page_after=2, resolve_after=2)
    assert step(AlertState(False, 9), U, config) == (AlertState(True, 0), "page")
    assert step(AlertState(True, 9), H, config) == (AlertState(False, 0), "resolve")


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", None, True])
def test_config_rejects_invalid_page_after(value):
    with pytest.raises(ValueError, match="page_after"):
        DampenerConfig(page_after=value, resolve_after=1)


@pytest.mark.parametrize("value", [0, -3, 2.0, "1", None, False])
def test_config_rejects_invalid_resolve_after(value):
    with pytest.raises(ValueError, match="resolve_after"):
        DampenerConfig(page_after=1, resolve_after=value)


@pytest.mark.parametrize("firing", [1, 0, "yes", None])
def test_state_rejects_non_bool_firing(firing):
    with pytest.raises(ValueError, match="firing"):
        AlertState(firing=firing)


@pytest.mark.parametrize("streak", [-1, 1.0, "0", None, True])
def test_state_rejects_invalid_streak(streak):
    with pytest.raises(ValueError, match="streak"):
        AlertState(streak=streak)


def test_step_rejects_invalid_arguments():
    config = DampenerConfig(page_after=1, resolve_after=1)
    with pytest.raises(ValueError, match="healthy"):
        step(AlertState(), 1, config)
    with pytest.raises(ValueError, match="state"):
        step({"firing": False}, H, config)
    with pytest.raises(ValueError, match="config"):
        step(AlertState(), H, (1, 1))


@pytest.mark.parametrize("sweeps", ["UUH", b"\x00", None, 3])
def test_replay_rejects_non_iterable_sweeps(sweeps):
    config = DampenerConfig(page_after=1, resolve_after=1)
    with pytest.raises(ValueError, match="sweeps"):
        replay(sweeps, config)


def test_replay_rejects_non_bool_sweep_without_echoing_value():
    config = DampenerConfig(page_after=1, resolve_after=1)
    with pytest.raises(ValueError, match=r"sweeps\[1\] must be a bool") as excinfo:
        replay([H, "private repo"], config)
    assert "private repo" not in str(excinfo.value)
