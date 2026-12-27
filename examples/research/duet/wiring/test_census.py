"""Small independent fixtures for the four-pair grid and older-history search."""
import numpy as np
import pytest

if __package__:
    from .census import closure, follow, four_ticks, machine, witness
else:
    from census import closure, follow, four_ticks, machine, witness


@pytest.mark.parametrize("a,b", [(1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_two_fresh_signs_do_not_overwrite_the_target_vote(a, b):
    # Unit 1 stores normalized B. Unit 0 sums current A and preceding B.
    # Unit 2 delays unit 0 another tick. A mixed pair yields exactly zero.
    g = np.zeros((1, 36), dtype=int)
    g[0, [0, 4, 7, 12, 32]] = [a, b, 1, 1, 1]
    native = np.zeros((1, 7, 7), dtype=int)
    native[..., 5] = -48
    h, t, action = machine(g, 3, a, b, native)
    grid = four_ticks(t, action)
    assert grid["joint3"][0] == grid["A2"][0] == grid["B3"][0] == 1
    assert all(grid[k][0] == 0 for k in ("B1", "B2", "B4", "A1", "A3", "A4"))
    row, = closure(h, t, action, (1, 0, 2))
    assert row["chain"] == row["decodes"] == 1
    assert row["exact_energies"] == 7 and row["both_bits"] == 0
    for lesion in ("cut", "u1", "r01"):
        _, broken, reads = machine(g, 3, a, b, native, lesion)
        q = four_ticks(broken, reads)
        assert q["B3"][0] == q["joint3"][0] == 0
        assert q["A2"][0] == int(lesion != "cut")


def test_a_recent_response_does_not_count_as_three_tick_memory():
    g = np.zeros((1, 36), dtype=int)
    g[0, [0, 4, 12, 31, 32]] = 1  # A to 0 to 2, B to 1, sum 1 and 2
    _, t, action = machine(g, 3, 1, 1, np.zeros((1, 7, 7), dtype=int))
    grid = four_ticks(t, action)
    assert grid["joint1"][0] == grid["B1"][0] == 1
    assert grid["joint3"][0] == grid["B3"][0] == 0
    assert not grid["B_specific"][0]


def test_short_perfection_does_not_guarantee_exact_long_histories():
    # Observed three-unit recipient UID 26. The fourth and fifth all-good
    # updates have states (0,1,1) and (1,1,0) from zero.
    g = np.array([[-2, 0, 0, 0, 6, 0, 0, 2, 0, -2, -2, -3, 3, 0, 0,
                   -2, -2, -5, 1, -2, -2, 0, -3, 2, -6, 0, -2, -2, -2, 1,
                   -1, -1, 2, -2, -2, 2]])
    native = np.array([0, -1111, -1221, -1008, -1049, -203, -1088])
    slope = np.array([0, 6, -4, 1, 0, -34, 2])
    h, t, act = machine(g, 3, -1, 1, (native + np.arange(7)[:, None] * slope)[None])
    assert four_ticks(t, act)["grid_energies"][0] == 7
    row, = closure(h, t, act, (1, 0, 2))
    assert row["exact_energies"] == row["decodes"] == 0
    assert witness(t[0], act[0]) == dict(energy=8, prefix="GG", suffix="GG GG GG GG",
                                          expected_gather=1, actual_action=0)
    for k, expected in [(4, [0, 1, 1]), (5, [1, 1, 0])]:
        state = follow(t, np.array([0]), k, 13)
        assert list(h[state[0, 0]]) == expected
