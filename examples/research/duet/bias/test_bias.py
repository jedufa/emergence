"""Synthetic audits of the crossed bias, cue, transfer and recovery conditions."""
import csv

import numpy as np
import pytest

from examples.research.duet.bias import run, score


def test_new_hosts_are_unique_and_disjoint():
    keys = [run.host(i) for i in range(96)]
    assert keys == [880000009 + 2087 * i for i in range(96)]
    assert len(set(keys)) == 96
    assert min(keys) >= 880000000 and max(keys) < 890000000
    assert not set(keys).intersection(k for i in range(96) for k in run.panel.seeds(i)[:2])


def group(i):
    seed, _, a, b = run.panel.seeds(i)
    result = []
    for arm in run.ARMS:
        r = dict.fromkeys(run.HEADER, 0)
        r.update(seed=seed, host=run.host(i), a=a, b=b, stage=arm)
        r.update(decisions=10000, rest=10000, ticks=640, births=1000, breeders=800,
                 gg=2500, gb=2500, bg=2500, bb=2500)
        if arm in ("circuit", "level_-48", "intact", "policy_uptake", "blank", "cut"):
            r["ctx"] = 28672
        result.append(list(map(str, r.values())))
    return result


@pytest.mark.parametrize("arm,updates", [
    ("noise_both", {"host": 4}), ("intact", {"mutations": 1}),
    ("circuit", {"rest": 9000}), ("cut", {"hit1": 5, "b1": -5}),
    ("cut", {"a3": 3}), ("noise_a", {"alive": 2}),
    ("level_-48", {"hit0": 100, "b1": 100, "a2": 100, "joint": 90}),
    ("level_-48", {"gg": 2499}), ("level_-48", {"late_births": 2}),
    ("level_-48", {"ticks": 1800, "late_births": 2, "late_breeders": 3}),
    ("level_-48", {"good": 1, "earned": 4, "rest": 9999, "ggb": 1}),
    ("level_-48", {"bad": 1, "lost": 4, "rest": 9999, "ggg": 1}),
])
def test_bad_row_cannot_pass(arm, updates):
    rows = group(0)
    run.validate(0, rows)
    row = rows[run.ARMS.index(arm)]
    for k, v in updates.items():
        row[run.HEADER.index(k)] = str(v)
    with pytest.raises(ValueError):
        run.validate(0, rows)


def test_load_checks_matched_transplants_and_intercept_direction(tmp_path, monkeypatch):
    monkeypatch.setattr(run.panel, "N", 1)
    path = tmp_path / "panel.csv"

    def read(rows, available):
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(run.HEADER)
            writer.writerows(rows)
        return score.load(path, np.array([available]))

    rows = group(0)
    assert read(rows, False)["blank"]["breeders"].tolist() == [800]
    rows[run.ARMS.index("noise_a")][run.HEADER.index("breeders")] = "799"
    with pytest.raises(ValueError, match="blank networks"):
        read(rows, False)
    for arm, message in [("level_-48", "intercept"), ("intact", "traits")]:
        rows = group(0)
        for k in ("hit0", "a2", "b1", "joint"):
            rows[run.ARMS.index(arm)][run.HEADER.index(k)] = "1"
        with pytest.raises(ValueError, match=message):
            read(rows, True)


def test_six_controls_keep_zero_outcomes_and_match_within_origin():
    data = {"level_-48": {"alive": np.array([0, 512, 1]), "breeders": np.array([50, 80, 5])}}
    for j, name in enumerate(score.CONTROLS):
        data[name] = {"alive": np.array([1, 0, 2]), "breeders": np.array([40, 100+j, 2])}
    effects = score.effects(data)
    assert len(effects) == 12
    for j, name in enumerate(("circuit", "blank", "noise_a", "noise_b", "noise_both", "cut")):
        assert effects["survival_vs_" + name].tolist() == [-1, 1, 0]
        assert effects["breeders_vs_" + name].tolist() == [10, -20-j, 3]


def test_rest_is_distinct_from_consumption_and_probe():
    blank = {k: np.array([int(v)]) for k, v in zip(run.HEADER[5:], group(0)[4][5:])}
    record = score.table("blank", blank, np.array([True]))
    assert record["rest"] == 1 and record["gathering"] == 0
    assert record["net"] == 0 and record["spoiled"] == ""
    assert record["breeders"] == 800 and record["late_breeders"] == 0
    assert record["probe_joint"] == 0


def test_field_and_probe_each_use_their_own_denominator():
    record = {k: np.array([int(v), int(v)]) for k, v in zip(run.HEADER[5:], group(0)[0][5:])}
    record["gg"][:] = [1000, 9000]
    record["ggg"][:] = [400, 900]
    record["good"][:] = [380, 890]
    record["bad"][:] = [4, 6]
    record["ggb"][:] = [5, 10]
    record["hit0"][:] = [28672, 14336]
    record["hit1"][:] = [28672, 0]
    pooled = score.table("circuit", record, np.array([True, True]))
    assert pooled["field_gg"] == pytest.approx(.13)
    assert pooled["field_unsafe"] == pytest.approx(.001)
    assert pooled["spoiled"] == pytest.approx(10/1280)
    assert pooled["probe_hit0"] == pytest.approx(.75)
    assert pooled["probe_unsafe"] == pytest.approx(1/6)
    one = score.table("circuit", record, np.array([False, True]))
    assert one["field_gg"] == pytest.approx(.1)
    assert one["probe_hit0"] == pytest.approx(.5)
