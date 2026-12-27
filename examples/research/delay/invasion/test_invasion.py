"""One development origin. No fresh panel seeds are executed by these tests."""
import csv
import shutil

import numpy as np
import pytest

if __package__:
    from . import run, score
else:
    import run
    import score


@pytest.fixture(scope="module")
def development(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("requires a C++20 compiler")
    exe = tmp_path_factory.mktemp("invade") / "competition"
    run.build(exe)
    return run.trial(exe, 800000001)


def test_native_continuations_and_controllers(development, tmp_path):
    path = tmp_path / "panel.csv"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows([run.HEADER, *development])
    d = score.load(path, seeds=(800000001,))
    assert len(d) == 210 and len(score.contrasts(d)) == 9
    for (risk, dose, arm, tick), rows in d.items():
        # The first donor implements the same shift under the frozen background.
        for left, right in [("tag", "cut"), ("minimal", "first")]:
            if arm == left:
                for k, x in rows.items():
                    np.testing.assert_array_equal(x, d[risk, dose, right, tick][k])
        if tick == 1800:
            assert rows["direct"][0] == d[risk, dose, arm, 512]["direct"][0]
    # The donor arms are distinct from neutral in a nonempty experiment.
    assert d[1024, 512, "minimal", 1800]["alive"][0] > 0
    assert d[1024, 512, "tag", 1800]["alive"][0] == 0
    with pytest.raises(ValueError, match="trailing"):
        score.load(path, seeds=())


def test_validation_rejects_mismatches(development):
    with pytest.raises(ValueError, match="incomplete"):
        run.validate(800000001, development[:-1])
    with pytest.raises(ValueError, match="identity"):
        run.validate(800000001, development[::-1])
    rows = [r[:] for r in development]
    rows[0][run.HEADER.index("copies")] = "1025"
    with pytest.raises(ValueError, match="counters"):
        run.validate(800000001, rows)


def test_frequency_and_survival_components():
    def arm(alive, copies):
        result = {k: np.zeros(4, dtype=int) for k in run.HEADER[6:]}
        result.update(alive=np.array(alive), copies=np.array(copies))
        return result

    tag = arm([256, 0, 100, 0], [1, 0, 100, 0])
    candidate = arm([256, 512, 0, 0], [2, 1024, 0, 0])
    assert score.frequency(candidate).tolist() == [2 / 512, 1, 0, 0]
    groups = {(256, 2, "tag", 1800): tag, (256, 2, "minimal", 1800): candidate}
    _, r = score.describe(groups)
    assert r["n"] == 4 and r["survive"] == 2 and r["both_survive"] == 1
    assert r["retain"] == 2 and r["fixed"] == 1
    assert r["both_contribution"] == 1 / 512 / 4
    assert r["unequal_survival_contribution"] == (1 - 0.5) / 4
