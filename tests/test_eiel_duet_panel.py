"""Synthetic checks of the frozen duet panel, without running any worlds."""
import csv
import sys

import numpy as np
import pytest

from examples.research.duet import panel, pilot


DEN = 256 * 16 * 7
SIGNS = [(1, 1), (-1, 1), (1, -1), (-1, -1)]


def test_frozen_origins_are_balanced_and_disjoint():
    assert panel.N == 96 and panel.DEVELOPMENT == 12
    assert len(panel.ORDER) == len(set(panel.ORDER)) == 40
    assert panel.DEN == DEN
    keys = set()
    for i in range(96):
        seed, host = 840000041 + 2179 * i, 850000067 + 2069 * i
        assert panel.seeds(i) == (seed, host, *SIGNS[i % 4])
        keys.update((seed, host))
    assert len(keys) == 192
    development = {k for i in range(12) for k in panel.seeds(i, True)[:2]}
    development.update(case[0] for name in ("initial", "gradual") for case in pilot.cases(name))
    assert len(development) == 32 and keys.isdisjoint(development)


def origin(i, development=False):
    """Make each origin distinguishable. Use complete factorial probe groups."""
    result = []
    for arm in panel.ORDER:
        record = dict.fromkeys(panel.HEADER, 0)
        record.update(zip(panel.HEADER, (*panel.seeds(i, development), 3, 1, 96, 8, 1, arm)))
        record["alive"] = 256
        if arm.endswith("_probe"):
            # i+1 founders gather only on GG. The cut reacts to B alone.
            hits = 112 * (i + 1)
            record.update(ctx=DEN, hit0=hits, b1=hits)
            if arm == "no_feedback_probe":
                record.update(hit2=hits)
            else:
                record.update(joint=hits, majority=i + 1, a2=hits)
        else:
            record.update(births=400, breeders=200 + i, mutations=int(arm in panel.DONOR),
                          decisions=10000, good=200, earned=800, bad=30, lost=90,
                          gg=2500, gb=2500, bg=2500, bb=2500, ggg=300, gbb=40)
        result.append(list(map(str, record.values())))
    return result


@pytest.mark.parametrize("development", [False, True])
def test_csv_reconstructs_whole_paired_origins(tmp_path, development):
    path = tmp_path / "synthetic.csv"
    n = 12 if development else 96
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(panel.HEADER)
        for i in range(n):
            writer.writerows(origin(i, development))
    result = panel.load(path, development)
    assert list(result) == panel.ORDER
    assert result["late_probe"]["joint"].tolist() == [112 * (i + 1) for i in range(n)]
    assert result["intact"]["breeders"].tolist() == list(range(200, 200 + n))
    assert result["both_transfer"]["host"].tolist() == [panel.seeds(i, development)[1] for i in range(n)]
    with pytest.raises(ValueError):
        panel.load(path, not development)
    with path.open("a") as f:
        csv.writer(f).writerow(origin(0, development)[0])
    with pytest.raises(ValueError):
        panel.load(path, development)


def test_load_rejects_bad_schema_incomplete_or_reordered_origins(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("host,seed\n")
    with pytest.raises(ValueError, match="schema"):
        panel.load(path)
    rows = origin(0)
    with pytest.raises(ValueError):
        panel.validate(0, rows[:-1])
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError):
        panel.validate(0, rows)
    with pytest.raises(ValueError):
        panel.validate(0, origin(0, True))


@pytest.mark.parametrize("arm,changes", [
    ("hard", dict(host=1)), ("alone_a", dict(a=-1)), ("both_probe", dict(units=4)),
    ("intact", dict(alive=513)), ("intact", dict(breeders=401)), ("intact", dict(births=5001)),
    ("intact", dict(earned=199)), ("intact", dict(lost=211)), ("intact", dict(mutations=1)),
    ("intact", dict(gg=2499)), ("intact", dict(ggg=2501)), ("intact", dict(ggg=180)),
    ("intact", dict(bad=-1)), ("intact", dict(joint=1)), ("late_probe", dict(ctx=DEN-1)),
    ("early_probe", dict(alive=255)), ("alone_probe", dict(births=1)),
    ("late_probe", dict(a2=0)), ("late_probe", dict(b1=0)), ("late_probe", dict(b3=-DEN-1)),
    ("late_probe", dict(hit3=DEN)), ("late_probe", dict(joint=113)),
    ("late_probe", dict(majority=2)),  # 112 hits cannot give 57 to each of two agents.
    ("late_probe", dict(majority=0, joint=DEN, hit0=DEN, a2=DEN, b1=DEN)),
    ("no_feedback_probe", dict(a3=1)), ("no_feedback_probe", dict(b2=-1)),
    ("no_feedback_probe", dict(hit2=0, a2=112, joint=112, majority=1)),
])
def test_rejects_invalid_record(arm, changes):
    rows = origin(0)
    panel.validate(0, rows)
    row = rows[panel.ORDER.index(arm)]
    for k, v in changes.items():
        row[panel.HEADER.index(k)] = str(v)
    with pytest.raises(ValueError):
        panel.validate(0, rows)


def fixture():
    # The best control switches by origin. Neither averaging controls first
    # nor picking one control for the entire panel can give the same answer.
    data = {arm: {k: np.zeros(5, dtype=int) for k in panel.HEADER[10:]} for arm in panel.ORDER}
    data["early_probe"].update(a1=np.array([9, -7, 0, 3, 1]), a2=np.array([11, 8, 2, 3, 0]),
                               a3=np.array([-5, 1, -4, 0, -2]), b1=np.array([6, -7, 3, 0, 3]),
                               joint=np.array([8, 5, 0, 6, 2]))
    data["late_probe"].update(a1=np.array([-5, 3, 0, 2, -4]), a2=np.array([8, 0, 4, 1, 0]),
                              a3=np.array([0, -3, 1, -7, 3]), b1=np.array([5, 6, -3, 0, 4]),
                              b2=np.array([-3, -7, 3, 0, 0]), b3=np.array([0, 1, -4, 0, -6]),
                              joint=np.array([7, 12, 4, 6, 0]))
    data["alone_probe"]["joint"][:] = [1, 9, 3, 6, 5]
    for arm, counts in {
        "intact": [1, 0, 512, 0, 42], "alone_both": [0, 42, 17, 0, 0],
        "early_both": [9, 0, 0, 1, 3], "circuit": [1, 0, 0, 9, 0],
        "native": [0, 32, 0, 0, 2],
    }.items():
        data[arm]["alive"][:] = counts
    for arm, counts in {
        "intact": [8, 3, 7, 9, 5], "noise_a": [2, 3, 1, 11, 0], "noise_b": [7, 9, 2, 9, 7],
        "a_short": [9, 0, 0, 1, 3], "a_long": [0, 2, 0, 0, 3],
        "b_short": [2, 0, 7, 1, 1], "b_long": [0, 0, 1, 6, 3],
    }.items():
        data[arm]["breeders"][:] = counts
    return data


EXPECTED = {
    "first_specificity": [2, 1, -2, 0, -2],
    "retained_specificity": [3, -3, 3, -6, -4],
    "added_specificity": [2, -1, -7, 0, -2],
    "acquired_b": [-1, 13, -6, 0, 1],
    "simultaneous": [-1, 3, 1, 0, -5],
    "both_vs_one": [1, -1, 0, 0, 1],
    "both_vs_early": [0, 0, 1, -1, 0],
    "depends_on_a": [6, 0, 6, -2, 5],
    "depends_on_b": [1, -6, 5, 0, -2],
    "timing": [-1, 1, 0, 3, 2],
    "full_vs_parts": [0, -1, 1, -1, 0],
}


def test_paired_contrasts_include_extinctions_and_signed_probe_controls():
    observed = panel.effects(fixture())
    assert list(observed) == list(EXPECTED)
    for i, (name, counts) in enumerate(EXPECTED.items()):
        assert observed[name] == pytest.approx(np.array(counts) / (DEN if i < 5 else 1))


def test_score_only_matches_independent_whole_origin_bootstrap(monkeypatch, capsys):
    sample = fixture()
    sample["noise_a"]["breeders"][:] = [2, 1, 1, 2, 0]  # A uniformly positive contrast.
    monkeypatch.setattr(panel, "run", lambda *_: pytest.fail("no simulation in score-only mode"))
    monkeypatch.setattr(panel, "load", lambda *_: sample)
    monkeypatch.setattr(sys, "argv", ["panel.py", "synthetic.csv", "--score-only"])
    panel.main()
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert [r["name"] for r in rows] == list(EXPECTED)
    expected = dict(EXPECTED, depends_on_a=[6, 2, 6, 7, 5])
    origins = np.array(list(expected.values()), dtype=float).T
    origins[:, :5] /= DEN
    ids = np.random.default_rng(84377).integers(0, 5, size=(20000, 5))
    means = origins[ids].mean(axis=1)
    bounds = np.quantile(means, [.025, .975, .025/11, 1-.025/11], axis=0)
    assert {r["positive"] for r in rows} == {"0", "1"}
    for j, r in enumerate(rows):
        values = origins[:, j]
        assert int(r["n"]) == 5
        assert float(r["mean"]) == pytest.approx(values.mean())
        assert [int(r[k]) for k in ("wins", "ties", "losses")] == [
            (values > 0).sum(), (values == 0).sum(), (values < 0).sum()]
        assert [float(r[k]) for k in ("lower95", "upper95", "lower_family", "upper_family")] == pytest.approx(
            bounds[:, j])
        assert int(r["positive"]) == int(bounds[2, j] > 0)
