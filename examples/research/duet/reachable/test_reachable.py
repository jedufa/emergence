"""Small deterministic checks for the all-history census."""
import numpy as np
import pytest

if __package__:
    from .analyze import STATES, ZERO, inspect, read, transitions
else:
    from analyze import STATES, ZERO, inspect, read, transitions


def gather(unit):
    return np.repeat((5 * (STATES[:, unit] == 1))[:, None], 7, axis=1)


@pytest.mark.parametrize("a,b", [(1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_compressed_rule_and_missing_readout(a, b):
    # B to 0, A and 0 to 1, 1 to 2. Unit 3 is always zero.
    g = np.zeros((1, 52), dtype=int)
    g[0, [4, 1, 12, 17]] = [b, a, 1, 1]
    tr, = transitions(g, a, b)
    actions = gather(2)
    actions[STATES[:, 3] != 0] = 0  # unreachable errors must not count
    r = inspect(tr, actions)
    assert r["chain"] == r["single"] == r["decodes"] == r["exact_all"] == r["grid_all"] == 1
    assert r["both_bits"] == r["grid_only"] == 0
    assert r["path"] == "+0 +1 +2"
    actions[:, 1:] = 0
    r = inspect(tr, actions)
    assert r["exact_any"] == r["e8"] == 1
    assert r["exact_all"] == r["e16"] == 0
    r = inspect(tr, gather(0))  # only B1 is expressed in the decision
    assert r["decodes"] == 1 and r["exact_any"] == 0


def test_independent_lagged_bits_are_distinguishable():
    # Abstract 32-state shift register. Low five input bits suffice to
    # retain A2 and B3 independently. Start at the separate zero state.
    state = np.arange(81)
    state[ZERO] = 0
    tr = ((state[:, None] << 2) | np.arange(4)) & 31
    actions = np.repeat((5 * ((state & 24) == 0))[:, None], 7, axis=1)
    r = inspect(tr, actions)
    assert r["both_bits"] == r["decodes"] == r["exact_all"] == 1
    assert r["chain"] == 0 and r["reachable"] == 33


def test_distributed_rule():
    # Origin 29, UID 22. Replace the native readout with the proposed
    # equivalent rule for this founder. Neither coordinate alone suffices.
    g = np.zeros((1, 52), dtype=int)
    g[0, [0, 5, 2, 10, 11, 13, 17, 22, 23]] = [1, -4, 2, -4, -2, 2, 2, 5, -2]
    tr, = transitions(g, -1, 1)
    gather_pair = STATES[:, 0] - STATES[:, 3] == 2
    actions = np.repeat((5 * gather_pair)[:, None], 7, axis=1)
    r = inspect(tr, actions)
    assert r["exact_all"] == r["exact_all_multi"] == r["decodes"] == 1
    assert r["both_bits"] == r["single"] == r["chain"] == 0
    assert r["reachable"] == 29


def test_four_updates_can_hide_older_errors():
    # Recurrent weights from the three-unit UID 26 example, padded with
    # a disconnected unit. An extra all-good input flips the fifth action.
    g = np.zeros((1, 52), dtype=int)
    g[0, [0, 5, 9, 12, 13, 14, 16]] = [-2, 6, 2, -2, -2, -3, 3]
    tr, = transitions(g, -1, 1)
    r = inspect(tr, gather(2))
    assert r["grid_all"] == r["grid_only"] == r["older_failure"] == 1
    assert r["exact_any"] == 0


def test_blank_circuit():
    tr, = transitions(np.zeros((1, 52), dtype=int), -1, -1)
    r = inspect(tr, np.full((81, 7), 5, dtype=int))
    assert r["reachable"] == 1
    assert r["decodes"] == r["exact_any"] == r["grid_all"] == 0


def test_hidden_export_checked_against_chromosomes(tmp_path):
    p = tmp_path / "000.csv"
    row = ",".join(["0"] * 105 + ["40" * 324] + [str(i) * 81 for i in range(7)])
    data = "".join(f"{i},{row}\n" for i in range(1, 257))
    p.write_text(data)
    uid, source, tr, actions = next(read(p, 0, 1, 1))
    assert uid == 1 and source == 0 and (tr == ZERO).all()
    assert (actions == np.arange(7)).all()
    p.write_text(data.replace("4040", "4041", 1))
    with pytest.raises(ValueError, match="transition mismatch"):
        read(p, 0, 1, 1)
