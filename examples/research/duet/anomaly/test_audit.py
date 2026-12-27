"""Small independent checks on lag coding, gates and the chosen replay."""
import numpy as np

if __package__:
    from .audit import ORIGINAL, HOSTS, SOURCE, decisions, layout, score, triple
else:
    from audit import ORIGINAL, HOSTS, SOURCE, decisions, layout, score, triple


def test_replay_identity_and_sizes():
    assert (SOURCE, ORIGINAL) == (980168897, 990174339)
    assert len(set(HOSTS)) == 33 and min(HOSTS[1:]) >= 995000000 and max(HOSTS) < 1000000000
    assert [len(list(layout(k))) for k in ("natural", "edited", "dual")] == [477, 461, 101]


def test_two_delays_and_disabled_feedback():
    # Unit 0 stores A. Unit 1 joins delayed A to B, unit 2 joins current A to B.
    g = np.zeros((2, 36), dtype=int)
    g[:, [0, 4, 9, 2, 5]] = 1
    state = np.arange(27)
    targets = np.array([state // 3 % 3 == 2, state // 9 == 2])
    actions = np.repeat((5 * targets)[:, :, None], 7, axis=2)
    chosen = decisions(g, actions)
    assert np.array_equal(score(chosen, 8), [112, 0])
    assert np.array_equal(score(chosen, 2), [0, 112])
    assert not triple(chosen).any()
    assert not score(decisions(g, actions, False), 8).any()


def test_three_way_gate():
    # For 161 homozygotes a gather-minus-rest circuit term greater than
    # 3 in units of 192 occurs exactly at A2=A1=B1=+1. Exhaust even
    # unreachable earlier hidden states. Native policy has its own margin.
    state = np.arange(27)[:, None] // np.array([1, 3, 9]) % 3 - 1
    x, y, z = state.T
    for a2 in (-1, 1):
        for b2 in (-1, 1):
            u = np.sign(a2 - 2*b2 + y)
            v = np.sign(-3*a2 + x)
            w = np.sign(2*a2 + b2 + 2*x - 3*y + z)
            for a1 in (-1, 1):
                for b1 in (-1, 1):
                    s = np.sign(a1 - 2*b1 + v)
                    t = np.sign(-3*a1 + u)
                    r = np.sign(2*a1 + b1 + 2*u - 3*v + w)
                    margin = -2*s - 2*t + r
                    if a2 == a1 == b1 == 1:
                        assert (margin == 5).all()
                    else:
                        assert (margin <= 3).all()
    chosen = np.repeat(((np.arange(64) & 11) == 0)[None, :, None], 7, axis=2)
    assert triple(chosen)[0] == 56
    assert score(chosen, 2)[0] == score(chosen, 8)[0] == 56
