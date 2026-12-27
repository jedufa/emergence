"""Small deterministic W32 worlds plus independent checks of exported accounting."""
import csv
import shutil

import pytest

from examples.research.duet.ledger import analyze, run


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("requires a C++20 compiler")
    exe = tmp_path_factory.mktemp("energy") / "ledger"
    run.compile_ledger(exe)
    rows = run.one(exe, 0)
    return {(r[1], int(r[2]), int(r[3]), int(r[4])): r for r in rows}


def read(row):
    return dict(zip(run.HEADER[5:], map(int, row[5:])))


def test_locked_design():
    assert len(run.CONDITIONS) == 20
    assert {run.seed(i) for i in range(run.N)} == {950000017 + 2111*i for i in range(64)}
    assert run.STOPS == (200, 512, 1024, 1800, 3600)


def test_same_slot_loss_and_conservation(worlds):
    assert len(worlds) == 100
    for (mode, _, credit, _), row in worlds.items():
        r = read(row)
        initial = sum(300 if i in (2, 3) else 160 + i % 32 for i in range(256)) if mode == "native" else 60*256
        assert r["initial"] == initial
        assert r["uptake"] == 0 and r["rests"] >= 256
        assert r["energy"] == initial - r["lost"] + (credit - 60) * r["births"]
        assert r["alive"] == 256 + r["births"] - r["deaths"]
        assert 2 * r["births"] == r["founder_payments"] + r["breeders"] + r["twice"]
    balanced = read(worlds["native", 30, 60, 200])
    assert balanced["zero_alive"] > 0
    assert 0 < balanced["reused_zero"] < balanced["reused"]
    assert balanced["reuse_loss"] > 0 and balanced["injection"] == 0
    old = read(worlds["native", 30, 80, 200])
    assert old["injection"] == old["births"] * 20 > 0
    assert old["reuse_loss"] > 0


def test_reproduction_budget_boundaries(worlds):
    for (start, threshold, credit, stop), row in worlds.items():
        r = read(row)
        if threshold > credit:
            assert r["breeders"] == 0
        if threshold > credit - 30:
            assert r["twice"] == 0
        if start == "60" and threshold > 60:
            assert r["births"] == 0 and r["ticks"] <= 385
        if stop >= 1024:
            assert r["alive"] == r["energy"] == r["late_births"] == 0
        if threshold == 60 and credit == 80:
            balanced = read(worlds[start, threshold, 60, stop])
            for k in ("births", "breeders", "depth", "deaths", "alive", "rests"):
                assert r[k] == balanced[k]
    assert read(worlds["native", 30, 60, 3600])["twice"] > 0
    assert read(worlds["native", 31, 60, 3600])["twice"] == 0


@pytest.mark.parametrize("key", [
    "seed", "credit", "energy", "lost", "child_credits", "parent_fees", "injection", "uptake",
    "births", "founder_payments", "breeders", "late_births", "window_births", "deaths", "aged",
])
def test_bad_entry_cannot_pass(worlds, key):
    rows = [worlds["native", 30, 60, stop].copy() for stop in run.STOPS]
    j = run.HEADER.index(key)
    rows[0][j] = str(int(rows[0][j]) + 1)
    with pytest.raises(ValueError):
        run.validate((run.seed(0), "native", 30, 60), rows)


def test_summary_computes_differences_by_seed_and_retains_extinctions(worlds, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "N", 1)
    path = tmp_path / "ledger.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(run.HEADER)
        writer.writerows(worlds.values())
    grouped = analyze.load(path)
    summaries = list(analyze.summarize(grouped))
    assert len(summaries) == 100
    assert sum(r["survived"] for r in summaries if r["checkpoint"] >= 1024) == 0
    assert all(r["n"] == 1 for r in summaries)
    contrasts = list(analyze.contrasts(grouped))
    expected = read(worlds["native", 30, 60, 3600])["breeders"] - read(worlds["native", 30, 80, 3600])["breeders"]
    assert contrasts[2]["metric"] == "breeders" and contrasts[2]["mean"] == expected
    with path.open("a") as f:
        f.write("extra\n")
    with pytest.raises(ValueError, match="extra"):
        analyze.load(path)
