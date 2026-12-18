import pytest

from subnet_upgrade_radar.commit_reveal_calc import (
    U16_MAX,
    U64_MAX,
    EpochWindow,
    blocks_until_epoch_end,
    compute_epoch_window,
    next_commit_and_reveal_blocks,
)


def _reference_blocks_until_next_epoch(block: int, netuid: int, tempo: int) -> int:
    # Direct transcription of subtensor's blocks_until_next_epoch.
    return tempo - (block + netuid + 1) % (tempo + 1)


def test_blocks_until_epoch_end_known_values():
    assert blocks_until_epoch_end(0, 1, 360) == 358
    assert blocks_until_epoch_end(358, 1, 360) == 0
    assert blocks_until_epoch_end(359, 1, 360) == 360
    assert blocks_until_epoch_end(0, 0, 360) == 359


def test_blocks_until_epoch_end_matches_reference():
    for netuid in (0, 1, 7, 64, U16_MAX):
        for tempo in (1, 10, 99, 360):
            for block in range(0, 2 * (tempo + 1) + 5):
                expected = _reference_blocks_until_next_epoch(block, netuid, tempo)
                assert blocks_until_epoch_end(block, netuid, tempo) == expected


def test_blocks_until_epoch_end_default_tempo():
    assert blocks_until_epoch_end(1000, 3) == blocks_until_epoch_end(1000, 3, 360)


def test_compute_epoch_window_first_epoch_is_clamped_at_genesis():
    assert compute_epoch_window(0, 1, 360) == EpochWindow(
        netuid=1,
        tempo=360,
        current_block=0,
        epoch_index=0,
        start_block=0,
        end_block=358,
        blocks_until_end=358,
    )


def test_compute_epoch_window_full_epoch():
    window = compute_epoch_window(500, 1, 360)
    assert window.epoch_index == 1
    assert window.start_block == 359
    assert window.end_block == 719
    assert window.blocks_until_end == 219
    assert window.end_block - window.start_block == 360


def test_compute_epoch_window_boundaries_are_consistent():
    tempo, netuid = 99, 12
    for block in range(0, 1000):
        window = compute_epoch_window(block, netuid, tempo)
        assert window.start_block <= block <= window.end_block
        assert window.epoch_index == (block + netuid + 1) // (tempo + 1)
        assert blocks_until_epoch_end(window.end_block, netuid, tempo) == 0
        if window.start_block > 0:
            previous = compute_epoch_window(window.start_block - 1, netuid, tempo)
            assert previous.epoch_index == window.epoch_index - 1


def test_compute_epoch_window_is_frozen():
    window = compute_epoch_window(10, 1)
    with pytest.raises(AttributeError):
        window.epoch_index = 5  # type: ignore[misc]


def test_tempo_one_alternates_epochs():
    assert [blocks_until_epoch_end(b, 0, 1) for b in range(4)] == [0, 1, 0, 1]


def test_next_commit_and_reveal_blocks_default_period():
    assert next_commit_and_reveal_blocks(0, 1, 360) == (0, 359)
    assert next_commit_and_reveal_blocks(358, 1, 360) == (358, 359)
    assert next_commit_and_reveal_blocks(359, 1, 360) == (359, 720)


def test_next_commit_and_reveal_blocks_longer_period():
    commit, reveal = next_commit_and_reveal_blocks(500, 1, 360, reveal_period_epochs=3)
    assert commit == 500
    assert reveal == 4 * 361 - 2
    assert compute_epoch_window(reveal, 1, 360).epoch_index == 4
    assert compute_epoch_window(reveal - 1, 1, 360).epoch_index == 3


def test_outputs_are_deterministic_ints():
    first = [compute_epoch_window(123456, 18, 360), next_commit_and_reveal_blocks(123456, 18, 360, 2)]
    second = [compute_epoch_window(123456, 18, 360), next_commit_and_reveal_blocks(123456, 18, 360, 2)]
    assert first == second
    commit, reveal = first[1]
    assert type(commit) is int and type(reveal) is int
    assert type(blocks_until_epoch_end(123456, 18, 360)) is int


def test_u64_max_block_saturates_without_crashing():
    window = compute_epoch_window(U64_MAX, U16_MAX, U16_MAX)
    assert window.epoch_index == U64_MAX // (U16_MAX + 1)
    assert 0 <= window.blocks_until_end <= U16_MAX
    assert window.end_block <= U64_MAX
    _, reveal = next_commit_and_reveal_blocks(U64_MAX, 0, 360, 5)
    assert reveal == U64_MAX


@pytest.mark.parametrize("bad", ["100", 1.5, None, True, [], b"1"])
def test_non_int_arguments_raise_type_error(bad):
    with pytest.raises(TypeError):
        blocks_until_epoch_end(bad, 1, 360)
    with pytest.raises(TypeError):
        compute_epoch_window(10, bad, 360)
    with pytest.raises(TypeError):
        compute_epoch_window(10, 1, bad)
    with pytest.raises(TypeError):
        next_commit_and_reveal_blocks(10, 1, 360, bad)


@pytest.mark.parametrize(
    "block, netuid, tempo",
    [
        (-1, 1, 360),
        (U64_MAX + 1, 1, 360),
        (0, -1, 360),
        (0, U16_MAX + 1, 360),
        (0, 1, 0),
        (0, 1, -5),
        (0, 1, U16_MAX + 1),
    ],
)
def test_out_of_range_arguments_raise_value_error(block, netuid, tempo):
    with pytest.raises(ValueError):
        blocks_until_epoch_end(block, netuid, tempo)
    with pytest.raises(ValueError):
        compute_epoch_window(block, netuid, tempo)
    with pytest.raises(ValueError):
        next_commit_and_reveal_blocks(block, netuid, tempo)


@pytest.mark.parametrize("period", [0, -1])
def test_invalid_reveal_period_raises_value_error(period):
    with pytest.raises(ValueError, match="reveal_period_epochs"):
        next_commit_and_reveal_blocks(10, 1, 360, period)
