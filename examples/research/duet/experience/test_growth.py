"""Small integration and evidence tests. No fresh cohort is launched."""
import csv
from pathlib import Path
import subprocess

import pytest

from examples.research.duet.experience.empty import study as empty
from examples.research.duet.experience.growth import study as growth
from examples.research.duet.experience.launch import study as launch
from examples.research.duet.experience.unforced import study as unforced
from examples.research.duet.experience.horizon import study as horizon

HERE = Path(__file__).resolve().parent


def compile_cpp(tmp, source):
    exe = tmp/"example"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O2",
                    "-DDUET_UNITS=2", HERE/source, "-o", exe], check=True)
    return exe


def test_frozen_sets():
    groups = [set(values) for values in (
        growth.origins(), unforced.KEYS, launch.KEYS, empty.PREPARED, horizon.WEATHER)]
    assert list(map(len, groups)) == [64, 1024, 64, 32, 32]
    assert sum(map(len, groups)) == len(set.union(*groups))
    assert unforced.CASE == launch.KEYS[57]
    assert empty.cases()[64:] == [(s, "unforced") for s in unforced.KEYS]
    assert len(growth.cases()) == 576


def test_existing_width_matches_native_and_circuit_state(tmp_path):
    exe = compile_cpp(tmp_path, "growth/bridge.cpp")
    out = subprocess.check_output([exe], input="1855422096 1 0\n", text=True)
    assert out.strip() == "1855422096 0 1 2400 413"


def test_empty_is_reachable(tmp_path):
    subprocess.run([compile_cpp(tmp_path, "empty/check.cpp")], check=True)


def test_paired_statistics():
    assert unforced.exact(0, 0) == unforced.exact(20, 20) == 1
    assert unforced.exact(0, 9) == unforced.exact(9, 0) == 1/256
    assert unforced.exact(1, 8) == 20/512
    assert unforced.exact(512, 512) == 1.0
    assert 0 < unforced.bounds(0, 1024)[1] < .004
    assert .996 < unforced.bounds(1024, 1024)[0] <= 1


def test_reject_counter_corruption(tmp_path):
    exe = compile_cpp(tmp_path, "unforced/one.cpp")
    seed = 2001000017  # archived launch diagnostic, lost early
    rows = unforced.one(exe, seed)
    d = unforced.validate(seed, rows)
    assert d["free", "source", 1]["ticks"] == 582
    assert d["bare", "source", 1]["ticks"] == 812
    assert not any(d["free", "hard", 4][n] for n in unforced.OUTPUT.split())
    for i, name, value in [(0, "part", 2), (1, "start", 583), (1, "active", 1),
                           (0, "weak", 5000000), (0, "first_birth", 90000)]:
        altered = [r[:] for r in rows]
        altered[i][unforced.HEADER.index(name)] = str(value)
        with pytest.raises(ValueError):
            unforced.validate(seed, altered)
    with pytest.raises(ValueError):
        unforced.validate(seed, rows[:-1])
    with pytest.raises(ValueError):
        unforced.validate(seed, rows, solo=True)


def test_legacy_initialization_and_counts(tmp_path):
    exe = compile_cpp(tmp_path, "launch/launch.cpp")
    seed = 1050000013
    rows = list(csv.reader(subprocess.check_output([exe], input=f"{seed} 1\n", text=True).splitlines()))
    launch.check(seed, rows)
    assert int(rows[0][launch.HEADER.index("births")]) == 14
    assert int(rows[0][launch.HEADER.index("breeders")]) == 0
    rows[1][launch.HEADER.index("ticks")] = "1"
    with pytest.raises(ValueError):
        launch.check(seed, rows)


def test_panel_clocks_and_locus_counts():
    seed, arm = 1050000013, "alternating"
    rows = []
    for phase, part in empty.schedule(False):
        row = dict.fromkeys(empty.HEADER, 0)
        row.update(seed=seed, task=arm, phase=phase, part=part)
        if not rows:
            row.update(ticks=1, decisions=256)
        else:
            row.update(start=1)
        rows.append([str(row[k]) for k in empty.HEADER])
    empty.validate((seed, arm), rows)
    for i, field, value in [(0, "loci_now", 1), (0, "first_path", 1),
                            (1, "active", 1), (1, "start", 0), (27, "born", 1)]:
        bad = [row[:] for row in rows]
        bad[i][empty.HEADER.index(field)] = str(value)
        with pytest.raises(ValueError):
            empty.validate((seed, arm), bad)


def test_distinct_schedule_and_padded_constraints():
    seed = growth.origins()[0]
    key = seed, "cue", "grow"
    rows = []
    for phase, part in growth.stages("grow"):
        row = dict.fromkeys(growth.HEADER, 0)
        row.update(seed=seed, task="cue", arm="grow", phase=phase, part=part, cap=6, need=4)
        if rows:
            row["start"] = 1
        else:
            row.update(ticks=1, decisions=256)
        rows.append([str(row[k]) for k in growth.HEADER])
    growth.validate(key, rows)
    with pytest.raises(ValueError):
        growth.validate(key, rows, True)
    rows[0][growth.HEADER.index("altered")] = "1"
    with pytest.raises(ValueError):
        growth.validate(key, rows)
