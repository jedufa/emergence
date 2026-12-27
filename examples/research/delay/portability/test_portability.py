"""Small, data-free checks of the crossed transfer design and its analysis."""
import numpy as np
import pytest

from examples.research.delay.portability import analysis, experiment


def test_new_host_keys_cross_draw_independently():
    seen = set()
    for i in range(experiment.confirm.N):
        _, old, _ = experiment.confirm.seeds(i)
        groups = experiment.cells(i)
        a, b = groups[1][0], groups[4][0]
        assert a != b and 810000000 <= a < b < 820000000
        assert not {a, b} & seen
        seen.update((a, b))
        assert groups[0] == (old, old, "replay")
        assert groups[1:5] == [(h, d, "ordinary") for h in (a, b) for d in (a, b)]
        assert groups[5:] == [(a, a, "fourth"), (a, a, "frozen")]


def test_direct_cell_enumeration_matches_weighted_auc_and_ties():
    x = np.array([4, 8, 8, 3])
    cells = np.array([[1, 0, 0, 0], [1, 0, 0, 1], [1, 1, 1, 1], [0, 1, 0, 0]])
    rates = cells.mean(1)
    draws = [[0, 1, 2, 3], [0, 2, 3, 3], [1, 1, 1, 3]]
    expected = []
    for ids in draws:
        expected.append(np.mean([
            float(x[i] > x[j]) + 0.5 * (x[i] == x[j])
            for i in ids for j in ids if i != j
            for positive in cells[i] if positive
            for negative in cells[j] if not negative
        ]))
    weights = np.array([np.bincount(ids, minlength=4) for ids in draws])
    assert analysis.auc(x, rates) == pytest.approx(expected[0])
    assert analysis.auc(x, rates, weights) == pytest.approx(expected)
    assert analysis.auc(-x, rates) == pytest.approx(1 - expected[0])
    assert analysis.midrank(x).tolist() == [3, 6, 6, 1]
    with pytest.raises(ValueError, match="informative"):
        analysis.auc(x, np.ones(4))


def test_host_vs_draw_flips():
    rows = np.array([[0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 0, 0], [1, 0, 0, 1]])
    host, draw = analysis.flips(rows)
    assert host.tolist() == [1, 0, .5, 1]
    assert draw.tolist() == [0, 1, .5, 1]


def test_whole_origin_bootstrap_uses_all_starts_for_interventions():
    live = np.arange(11) < 10
    score = np.arange(10)
    # Every active source has a mix of successful and failed recipients.
    ends = np.tile([0, 0, 1, 1, 0, 1, 1], (11, 1)).astype(bool)
    ends[-1] = False
    n = 27
    results = list(analysis.family({"joint": score, "strict": -score}, ends, live, draws=n))
    assert len(results) == 5
    assert [r[1] for r in results] == pytest.approx([.5, 0, 0, 10/11, 10/11])
    rng = np.random.default_rng(81273)
    rng.integers(0, 10, (n, 10))
    sample = rng.integers(0, 11, (n, 11))
    for _, _, values in results[-2:]:
        assert values == pytest.approx(live[sample].mean(1))


@pytest.mark.parametrize("column", ["seed", "arm", "alive", "mutations", "pos", "earned"])
def test_original_replay_checks_identity_and_all_counters(column):
    seed, old, mapping = experiment.confirm.seeds(0)
    data = {}
    rows = []
    for stop in experiment.STOPS:
        counters = dict.fromkeys(experiment.COUNTERS, 0)
        counters["alive"] = 256
        if stop in (0, 1800):
            arm = "late_start" if not stop else "late"
            data["selected", arm] = {k: [v] for k, v in counters.items()}
        values = [seed, old, old, mapping, "replay", stop, 10, 0, 0, *counters.values()]
        rows.append(list(map(str, values)))
    groups = experiment.cells(0)[:1]
    experiment.validate(0, groups, rows, data)
    rows[-1][experiment.HEADER.index(column)] = "1"
    with pytest.raises(ValueError):
        experiment.validate(0, groups, rows, data)


def test_selection_keeps_diploid_pairs_and_equalizes_available_richness():
    from examples.research.delay.portability import selection

    # Synthetic labels exercise pool construction, not the C++ score test.
    a, b, c = [np.full(20, value, dtype=int) for value in (0, 1, 2)]
    rows = np.array([np.r_[1, a, b], np.r_[1, b, a], np.r_[1, b, b],
                     np.r_[0, c, a], np.r_[0, a, a], np.r_[-1, c, c]])
    groups = list(selection.pools(0, rows))
    assert [name for name, _, _ in groups] == ["census", "correct", "other", "any"]
    assert all(sizes == (2, 3) for _, sizes, _ in groups)
    assert [len(g) for _, _, g in groups] == [6, 2, 2, 2]
    assert set(map(tuple, groups[1][-1])) == set(map(tuple, rows[[0, 2]]))
    assert all(row[0] != 1 for row in groups[2][-1])
    assert list(selection.cases(0, rows)) == list(selection.cases(0, rows))


def test_unavailable_arms_keep_the_unselected_census():
    from examples.research.delay.portability import selection

    for n in (0, 3):
        rows = np.zeros((n, 41), dtype=int)
        (label, text), = selection.cases(1, rows)
        assert label[:5] == ["census", "818002226", "0", str(int(n > 0)), str(n)]
        assert text.splitlines()[0] == f"450002038 -1 {n}"
    fresh = [k for i in range(128) for k in selection.keys(i)]
    assert len(set(fresh)) == 3 * 128
    assert min(fresh) >= 816000000 and max(fresh) < 820000000
