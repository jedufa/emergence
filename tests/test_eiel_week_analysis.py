"""Block-level accounting, conservative reporting and immutable input checks."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

import pytest

from examples.research.week import analyze, plan


def row(case, **values):
    fields = dict.fromkeys(plan.HEADER, 0)
    fields.update(dict(zip(plan.HEADER, case)), **values)
    for name in plan.HEADER[-3:]:
        fields[name] = f"{fields[name]:016x}"
    return list(map(str, fields.values()))


def block(seed, live):
    return [row((seed, arm, 1, 100, 8, 200, 400), start_alive=live,
                train_alive=live, alive=live) for arm in range(16)]


def change(rows, arm, **updates):
    for field, value in updates.items():
        rows[arm][plan.HEADER.index(field)] = str(value)


def test_paired_statistics_include_extinctions_and_common_histories(tmp_path):
    summary = analyze.Summary()
    active = block(21, 100)
    change(active, 5, copies=1, copies0=7, carriers=1)
    change(active, 6, copies=3, copies0=7, carriers=2)
    change(active, 8, test_breeders=9, food_switches=60, positive=50, both=40)
    change(active, 9, test_breeders=5)
    change(active, 4, test_breeders=11)
    change(active, 12, food_switches=30, positive=10, both=3)
    summary.add(active)
    summary.add(block(22, 0))
    summary.write(tmp_path)
    with (tmp_path / "contrasts.csv").open() as fh:
        data = {(r["subset"], int(r["candidate"]), int(r["control"]), r["outcome"]): r
                for r in csv.DictReader(fh)}
    assert float(data["all", 6, 5, "frequency"]["difference"]) == pytest.approx(.005)
    assert float(data["all", 6, 5, "retained"]["difference"]) == 0
    assert float(data["all", 8, 16, "test_breeders"]["difference"]) == -1
    pair = data["all", 8, 9, "test_breeders"]
    assert [int(pair[c]) for c in ("wins", "ties", "losses")] == [1, 1, 0]
    assert [float(pair[c]) for c in ("difference", "se")] == [2, 2]
    assert float(pair["lower_family"]) < float(pair["lower95"]) < 0
    assert pair["direction"] == "sparse"
    assert float(data["reached_switch", 8, 9, "test_breeders"]["difference"]) == 4
    assert float(data["all", 8, 12, "joint_share"]["difference"]) == pytest.approx(.185)
    assert float(data["all", 8, 12, "excess_overlap"]["difference"]) == pytest.approx(.05)
    assert data["reached_switch", 8, 9, "test_breeders"]["se"] == ""
    assert "32 worlds from 2 paired seed blocks" in (tmp_path / "report.md").read_text()


def test_online_uncertainty_and_sparse_screen():
    paired = analyze.Paired()
    values = [6, 7, 8, 5, 9, 6] * 20
    for v in values:
        paired.add(v)
    assert paired.limits(1.96)[0] == pytest.approx(statistics.stdev(values) / len(values)**.5)
    assert paired.direction(4) == "higher"
    uninformative = analyze.Paired()
    for _ in range(100):
        uninformative.add(0)
    assert uninformative.direction(4) == "sparse"
    assert uninformative.limits(4) == ("", "", "")


@pytest.mark.parametrize("arm,field", [(1, "prefix_hash"), (8, "fork_hash"), (15, "fork_hash")])
def test_unpaired_histories_rejected(arm, field):
    rows = block(1, 100)
    change(rows, arm, **{field: "1" * 16})
    with pytest.raises(ValueError):
        analyze.Summary().add(rows)


def write_chunk(root: Path, start, rows, header=plan.PANEL_HEADER):
    data = ("\n".join(",".join(r) for r in (header, *rows)) + "\n").encode("ascii")
    path = root / "chunks" / f"{start:012d}-{len(rows):06d}-{hashlib.sha256(data).hexdigest()}.csv"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    return path


def test_resume_validation_checks_integrity_before_replacing_report(tmp_path):
    # The fixture has already gone extinct at the switch. No data are missing.
    cases = plan.batch(0, 32)
    rows = [row(case, prefix_hash=1, fork_hash=2, state_hash=3) * 2 for case in cases]
    second = write_chunk(tmp_path, 16, rows[16:])
    with pytest.raises(ValueError, match="gap"):
        analyze.analyze(tmp_path)
    write_chunk(tmp_path, 0, rows[:16])
    (tmp_path / "chunks" / "ignored.csv.part").write_text("interrupted")
    analyze.analyze(tmp_path)
    report = (tmp_path / "report.md").read_bytes()
    assert b"0 blocks reached" in report
    second.write_bytes(second.read_bytes() + b"bad")
    with pytest.raises(ValueError, match="digest"):
        analyze.analyze(tmp_path)
    assert (tmp_path / "report.md").read_bytes() == report
    second.unlink()
    (tmp_path / "status.json").write_text('{"cases":32}')
    with pytest.raises(ValueError, match="last recorded"):
        analyze.analyze(tmp_path)


def test_chunk_requires_complete_blocks(tmp_path):
    write_chunk(tmp_path, 0, block(1, 10)[:-1])
    with pytest.raises(ValueError, match="size"):
        list(analyze.chunks(tmp_path))


def test_access_change_is_separate_from_constant_access(tmp_path):
    summary = analyze.Summary()
    for gap in (400, 1400):
        rows = block(21, 100)
        for r in rows:
            r[plan.HEADER.index("gap")] = str(gap)
        summary.add(rows)
    text = summary.write(tmp_path)
    assert "1 / 400 → 850 / 8" in text
    assert "1 / 400 / 8" in text
    with (tmp_path / "contrasts.csv").open() as fh:
        data = list(csv.DictReader(fh))
    assert {r["gap"] for r in data} == {"400", "1400"}
    assert {r["n"] for r in data} == {"1"}
    assert not any(r["outcome"].startswith("late_") for r in data)
    assert "crossover" not in text


def test_sparse_tail_does_not_trigger_a_direction():
    effects = analyze.Paired()
    for value in [0] * 500 + [1] * 19:
        effects.add(value)
    assert effects.limits(1.96)[1] > 0
    assert effects.direction(1.96) == "sparse"


def test_marker_decomposition_keeps_full_denominator(tmp_path):
    # World survival and marker retention differ. Include a living but marker-free pair
    # and a pre-switch extinction. The first three frequency differences are +.05,
    # +.25 and -.15, respectively.
    summary = analyze.Summary()
    for seed, (a, b, copies_a, copies_b) in enumerate([
        (100, 100, 20, 10), (100, 0, 50, 0), (0, 100, 0, 30),
        (100, 100, 0, 0), (0, 0, 0, 0),
    ]):
        rows = block(seed, max(a, b))
        change(rows, 5, alive=b, copies=copies_b, carriers=copies_b)
        change(rows, 6, alive=a, copies=copies_a, carriers=copies_a)
        summary.add(rows)
    summary.write(tmp_path)
    with (tmp_path / "marker_survival.csv").open() as f:
        all_seeds, reached = list(csv.DictReader(f))
    assert [int(all_seeds[k]) for k in ("both_alive", "informed_only_alive",
                                         "neutral_only_alive", "neither_alive")] == [2, 1, 1, 1]
    assert float(all_seeds["both_contribution"]) == pytest.approx(.01)
    assert float(all_seeds["informed_only_contribution"]) == pytest.approx(.05)
    assert float(all_seeds["neutral_only_contribution"]) == pytest.approx(-.03)
    assert float(all_seeds["asymmetric_contribution"]) == pytest.approx(.02)
    assert float(all_seeds["total_difference"]) == pytest.approx(.03)
    assert float(reached["total_difference"]) == pytest.approx(.15 / 4)


@pytest.mark.parametrize("pick", [0, 1, 4, 13])
def test_exploratory_pick_uses_only_training_births_and_fixed_ties(tmp_path, pick):
    summary = analyze.Summary()
    rows = block(21, 100)
    for i, arm in enumerate((0, 1, 4, 13)):
        # Tie from pick through arm 13. Arm 13 has the largest total births
        # and best test, while the largest pre-test breeder count is arm 0.
        training_births = 100 if arm >= pick else 99
        test_births = 10 + i
        change(rows, arm, births=training_births + test_births, test_births=test_births,
               breeders=30 - i, test_breeders=i + 1)
    change(rows, 8, test_breeders=3)
    summary.add(rows)
    text = summary.write(tmp_path)
    assert "exploratory control 17" in text
    with (tmp_path / "contrasts.csv").open() as fh:
        data = {int(r["control"]): r for r in csv.DictReader(fh)
                if r["candidate"] == "8" and r["outcome"] == "test_breeders"}
    assert float(data[16]["difference"]) == -1
    assert float(data[17]["difference"]) == 3 - {0: 1, 1: 2, 4: 3, 13: 4}[pick]
    with (tmp_path / "arms.csv").open() as fh:
        assert {int(r["arm"]) for r in csv.DictReader(fh)} == set(range(16))


def test_review_zip_contains_aggregate_files_and_no_machine_identifiers(tmp_path):
    cases = plan.batch(0, 16)
    write_chunk(tmp_path, 0, [row(c, prefix_hash=1, fork_hash=2, state_hash=3) * 2 for c in cases])
    path = str(tmp_path / "private-path")
    gpu = {"name": "NVIDIA GeForce GTX 1660", "uuid": "GPU-device-id", "memory.total": 6144}
    source = {"examples/research/week/plan.py": "a" * 64}
    (tmp_path / "manifest.json").write_text(json.dumps({
        "commit": "b" * 40, "source": {**source, path: "c" * 64}, "operator": path,
    }))
    (tmp_path / "status.json").write_text(json.dumps({
        "cases": 16, "gpu": gpu, "pid": 12345, "receipt": path, "width": 64,
    }))
    (tmp_path / "launch-01.json").write_text(json.dumps({
        "start": 0, "commands": [[path]], "gpu": gpu,
        "binaries": {"reference": "d" * 64, path: "e" * 64},
        "settings": {"hours": 168, "device": gpu["uuid"], "root": path},
        "tuning": [{"width": 64, "command": path}],
    }))
    analyze.analyze(tmp_path)
    reports = {"report.md", "arms.csv", "contrasts.csv", "marker_survival.csv"}
    with zipfile.ZipFile(tmp_path / "week_summary.zip") as z:
        assert set(z.namelist()) == reports | {"run.json"}
        for name in reports:
            assert z.read(name) == (tmp_path / name).read_bytes()
        raw = z.read("run.json").decode()
        assert "private-path" not in raw and gpu["uuid"] not in raw and '"pid"' not in raw
        meta = json.loads(raw)
        assert meta["worlds"] == 16 and meta["blocks"] == 1
        assert meta["commit"] == "b" * 40 and meta["source"] == source
        assert meta["device"] == {"name": gpu["name"], "memory.total": 6144}
        assert meta["launches"] == [{"start": 0, "settings": {"hours": 168},
                                     "tuning": [{"width": 64}], "binaries": {"reference": "d" * 64}}]


def test_dual_horizon_maximum_and_training_control(tmp_path):
    # Arm 1 wins cumulative early and ties 4 for most training births. Each
    # of the other three maxima comes from a different simple arm.
    # Values are training births and the cumulative and test breeder counts
    # at early and late observations.
    arms = {
        0: (40, 50, 11, 90, 55),
        1: (60, 60, 12, 87, 35),
        4: (60, 30, 20, 70, 67),
        13: (10, 17, 13, 85, 80),
        8: (70, 45, 19, 120, 95),
        9: (70, 30, 11, 80, 60),
        10: (70, 30, 10, 80, 51),
        11: (70, 30, 8, 80, 50),
        2: (60, 35, 18, 110, 97),
    }
    arms[5] = arms[0]
    rows = []
    for case in plan.batch(0, 16):
        i = case[1]
        training, early, early_test, late, late_test = arms.get(i, (40, 25, 16, 55, 41))
        common = dict(start_alive=100, train_alive=100, copies0=7 if 5 <= i <= 7 else 0)
        first = row(case, **common, births=training + 40, test_births=40, alive=100,
                    breeders=early, test_breeders=early_test, decisions=1000)
        last = row(case, **common, births=training + 100 + i % 5, test_births=100 + i % 5,
                   alive=0 if i in (0, 1, 4, 5, 13) else 100,
                   breeders=late, test_breeders=late_test, decisions=2000)
        rows.append(first + last)
    write_chunk(tmp_path, 0, rows)
    text = analyze.analyze(tmp_path)
    assert "16 worlds from 1 paired seed blocks" in text
    assert "1,500 and 6,000 test ticks" in text
    assert "crossover" in text and "Late cumulative" in text
    assert "-15.000? | +30.000? | -1.000? | +15.000? | +0.000? | +100.000?" in text
    with (tmp_path / "contrasts.csv").open() as fh:
        data = {(int(r["control"]), r["outcome"]): float(r["difference"])
                for r in csv.DictReader(fh) if r["candidate"] == "8" and r["subset"] == "all"}
    assert [data[16, k] for k in ("breeders", "test_breeders", "survival")] == [-15, -1, 0]
    assert [data[16, k] for k in ("late_breeders", "late_test_breeders", "late_survival")] == [30, 15, 1]
    assert data[17, "test_breeders"] == 7
    assert [data[i, "late_test_breeders"] for i in (9, 10, 11, 17, 2)] == [35, 44, 45, 60, -2]
    with (tmp_path / "arms.csv").open() as fh:
        intact = next(r for r in csv.DictReader(fh) if r["arm"] == "8")
    assert float(intact["late_breeders"]) == 120
    assert float(intact["late_test_breeders"]) == 95
    assert float(intact["late_survival"]) == 1


def test_chunks_must_contain_valid_continuations(tmp_path):
    early = [row(c) for c in plan.batch(0, 16)]
    old = write_chunk(tmp_path, 0, early, header=plan.HEADER)
    with pytest.raises(ValueError, match="schema"):
        list(analyze.chunks(tmp_path))
    old.unlink()
    rows = [r + r for r in early]
    rows[0][plan.PANEL_HEADER.index("late_decisions")] = "1"
    write_chunk(tmp_path, 0, rows)
    with pytest.raises(ValueError, match="activity after extinction"):
        list(analyze.chunks(tmp_path))


def test_summary_refuses_mixed_or_unpaired_horizons():
    early = block(21, 100)
    joined = [r + r for r in early]
    summary = analyze.Summary()
    summary.add(early)
    with pytest.raises(ValueError, match="mix"):
        summary.add(joined)
    joined[8][plan.PANEL_HEADER.index("late_fork_hash")] = "1" * 16
    with pytest.raises(ValueError, match="unmatched history"):
        analyze.Summary().add(joined)
