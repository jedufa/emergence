"""Block-level accounting, conservative reporting and immutable input checks."""
import csv
import hashlib
from pathlib import Path
import statistics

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
    change(active, 12, food_switches=30, positive=10, both=3)
    summary.add(active)
    summary.add(block(22, 0))
    summary.write(tmp_path)
    with (tmp_path / "contrasts.csv").open() as fh:
        data = {(r["subset"], int(r["candidate"]), int(r["control"]), r["outcome"]): r
                for r in csv.DictReader(fh)}
    assert float(data["all", 6, 5, "frequency"]["difference"]) == pytest.approx(.005)
    assert float(data["all", 6, 5, "retained"]["difference"]) == 0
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


def write_chunk(root: Path, start, rows):
    data = ("\n".join(",".join(r) for r in (plan.HEADER, *rows)) + "\n").encode("ascii")
    path = root / "chunks" / f"{start:012d}-{len(rows):06d}-{hashlib.sha256(data).hexdigest()}.csv"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    return path


def test_resume_validation_checks_integrity_before_replacing_report(tmp_path):
    # The fixture has already gone extinct at the switch. No data are missing.
    cases = plan.batch(0, 32)
    rows = [row(case, prefix_hash=1, fork_hash=2, state_hash=3) for case in cases]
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
