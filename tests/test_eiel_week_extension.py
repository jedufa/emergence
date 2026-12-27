"""Synthetic panels and small parent histories for the W32 extension reader."""
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

import pytest

from examples.research.week import analyze, extension, plan, snapshot


def test_bounds_cover_every_small_parent_history():
    # 0 and 1 were born in training, 2 and 3 early in the test. Initially
    # only 0 has bred. Allow any distinct parents, including repeat parents.
    def check(births, parents):
        early_test = len(parents & {2, 3})
        new = len(parents - {0, 1, 2, 3})
        lo, hi = extension.breeder_bounds(dict(
            alive=4, births=4, breeders=1, test_births=2, test_breeders=0,
            late_test_births=2 + births, late_test_breeders=early_test + new,
            late_breeders=len(parents | {0})))
        assert lo <= new <= hi
        if births < 3:
            for a, b in combinations(range(4 + births), 2):
                check(births + 1, parents | {a, b})

    check(0, set())


def test_boundary_survivors_and_last_newborn():
    # Of three early survivors, one must be a training child that later breeds.
    x = dict(alive=3, births=14, breeders=3, test_births=10, test_breeders=2,
             late_test_births=15, late_test_breeders=7, late_breeders=9)
    assert extension.breeder_bounds(x) == (3, 4)
    # A single additional birth cannot itself produce an extension-born parent.
    assert extension.breeder_bounds(dict(x, late_test_births=11, late_test_breeders=4,
                                         late_breeders=5)) == (0, 0)
    # Too many supposed first-time training parents, or a newborn required
    # to be its own parent, respectively.
    with pytest.raises(ValueError, match="parent counts"):
        extension.breeder_bounds(dict(x, late_breeders=12))
    with pytest.raises(ValueError, match="cohort bounds"):
        extension.breeder_bounds(dict(x, test_breeders=10, breeders=11,
                                      late_test_births=11, late_test_breeders=11,
                                      late_breeders=12))


def simulated_row(case, extinct=False):
    """Make the early best arm 0, late best 1 and training pick 0 by tie."""
    arm = case[1]
    row = dict.fromkeys(plan.HEADER, 0)
    row.update(zip(plan.HEADER, case))
    for k in plan.HEADER[-3:]:
        row[k] = "0" * 16
    if extinct:
        return list(map(str, row.values())) * 2
    train = 5 if arm in (0, 1, 5) else 4
    early = {0: 4, 1: 1, 5: 4, 8: 3}.get(arm, 2)
    extra = {0: 3, 1: 7, 5: 3, 8: 9}.get(arm, 2)
    row.update(start_alive=6, train_alive=6, alive=4, decisions=100,
               births=train + 10, test_births=10, breeders=3 + early, test_breeders=early,
               copies0=int(5 <= arm <= 7))
    late = dict(row, decisions=180, births=train + 20, test_births=20,
                breeders=3 + early + extra, test_breeders=early + extra)
    return list(map(str, row.values())) + list(map(str, late.values()))


def test_mean_reversal_can_lack_any_individual_reversal():
    # First origin stays behind but closes the gap. Second stays ahead
    # and extends its lead. Both signs of the mean occur, no loss -> win.
    setting = extension.Setting()
    reducer = analyze.Summary()
    for i, (early, late) in enumerate(((0, 7), (5, 12))):
        cases = [(seed + i, *rest) for seed, *rest in plan.batch(0, plan.BUNDLE)]
        rows = [simulated_row(case) for case in cases]
        for key, value in (("test_breeders", early), ("breeders", 3 + early),
                           ("late_test_breeders", late), ("late_breeders", 3 + late)):
            rows[8][plan.PANEL_HEADER.index(key)] = str(value)
        plan.validate_panel(cases, rows)
        setting.add(rows)
        reducer.add(rows)
    cell = next(iter(reducer.cells.values()))[0]
    setting.verify(cell)
    assert cell.effects[8, 16, "breeders"].mean < 0 < cell.effects[8, 16, "late_breeders"].mean
    assert setting.cross["breeders"] == {"loss_loss": 1, "win_win": 1}


@pytest.fixture
def live(tmp_path):
    root = tmp_path / "live"
    (root / "chunks").mkdir(parents=True)
    source = {f"examples/research/week/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (Path(plan.__file__), Path(analyze.__file__))}
    manifest = dict(commit=snapshot.PIN, bundle=plan.BUNDLE, total=plan.TOTAL,
                    schema=plan.PANEL_HEADER, source=source)
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "status.json").write_text(json.dumps(dict(cases=3072, state="running")))
    for start, count in ((0, 512), (512, 2560)):
        rows = [",".join(plan.PANEL_HEADER)]
        for i, case in enumerate(plan.batch(start, count), start):
            rows.append(",".join(simulated_row(case, 1024 <= i < 2048)))
        raw = ("\n".join(rows) + "\n").encode("ascii")
        name = f"{start:012d}-{count:06d}-{hashlib.sha256(raw).hexdigest()}.csv"
        (root / "chunks" / name).write_bytes(raw)
    return root


def test_paired_tables_include_extinctions_and_verify_split_prefix(live, tmp_path):
    out = tmp_path / "out"
    before = {p: p.read_bytes() for p in live.rglob("*") if p.is_file()}
    _, digest = snapshot.read_prefix(live, 2)
    subprocess.run([sys.executable, "-B", "-E", "-s", extension.__file__,
                    "--root", live, "--output", out, "--cycles", "2"], check=True)
    assert before == {p: p.read_bytes() for p in live.rglob("*") if p.is_file()}
    assert digest in (out / "scope.txt").read_text()
    with (out / "crossovers.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 64 * 3 and {row["n"] for row in rows} == {"2"}
    for row in rows:
        assert sum(int(row[k]) for k in extension.PAIRS) == 2
        if row["outcome"] == "survival":
            assert row["tie_tie"] == "2"
        else:
            assert row["loss_win"] == row["tie_tie"] == "1"
    with (out / "bounds.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 64 * len(extension.CONTROLS)
    for row in rows:
        assert sum(int(row[k]) for k in extension.COUNTS[-4:]) == 2
        if row["control"] == "16":
            assert [int(row[k]) for k in extension.COUNTS] == [5, 9, 3, 7, -2, 6, 0, 1, 0, 1]
        elif row["control"] == "17":
            assert [int(row[k]) for k in extension.COUNTS] == [5, 9, 0, 3, 2, 9, 1, 1, 0, 0]


def test_refuse_drift_or_unsafe_output(live, tmp_path, monkeypatch):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="outside"):
        extension.extension(live, live / "overlap", 1)
    with pytest.raises(ValueError, match="already exists"):
        extension.extension(live, tmp_path, 1)
    with pytest.raises(ValueError, match="need 4,096"):
        extension.extension(live, out, 4)
    summary, _ = snapshot.read_prefix(live, 1)
    monkeypatch.setattr(snapshot, "read_prefix", lambda *args: (summary, "0" * 64))
    with pytest.raises(ValueError, match="changed"):
        extension.extension(live, out, 1)
    assert not out.exists()
