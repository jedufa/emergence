"""The reference, sampling plan and replay endpoints must agree across runs."""
import hashlib
import shutil

import pytest

from examples.research.week import campaign, plan, replicate


def test_cycle_balance_and_addressability_without_running_the_panel():
    width = len(plan.ENVIRONMENTS) * plan.BUNDLE
    seeds = set()
    for start in (0, width, plan.TOTAL - width):
        rows = plan.batch(start, width)
        assert rows == plan.batch(start, 48) + plan.batch(start + 48, width - 48)
        assert {r[2:5] for r in rows} == set(plan.ENVIRONMENTS)
        for i in range(0, width, 16):
            group = rows[i:i + 16]
            assert [r[1] for r in group] == list(range(16))
            assert len({(r[0], *r[2:]) for r in group}) == 1
            seed = group[0][0]
            assert seed >= 600000000 and seed not in seeds
            seeds.add(seed)
    with pytest.raises(ValueError):
        plan.batch(plan.TOTAL, 1)


@pytest.mark.skipif(not shutil.which("g++"), reason="requires C++20")
def test_cpu_calibration_digest_and_history_invariants(tmp_path):
    campaign.build(tmp_path)
    cases = plan.calibration(32)
    rows = campaign.execute(tmp_path / "reference", cases, 1, follow=False)
    data = "".join(",".join(row) + "\n" for row in rows).encode("ascii")
    assert hashlib.sha256(data).hexdigest() == (
        "6d8d0369ffd9c86c665d5099ff670631760da97c799bac3e2324aca6928fa660"
    )
    campaign.require_activity(rows)
    joined = campaign.execute(tmp_path / "reference", cases, 1)
    n = len(plan.HEADER)
    assert [r[:n] for r in joined] == rows
    assert all(r[n + 6] == r[6] and r[n - 1] != r[-1] for r in joined)
    assert plan.extension(6000) == 4500
    for j in (0, 6, 8, 10, 23, n - 2):
        changed = [r[:] for r in joined]
        changed[0][n + j] = "123456"
        with pytest.raises(ValueError):
            plan.validate_panel(cases, changed)
    for i, j in ((3, -3), (10, -2), (15, -2)):
        changed = [r[:] for r in rows]
        changed[i][j] = f"{int(changed[i][j], 16) ^ 1:016x}"
        with pytest.raises(ValueError, match="paired state"):
            plan.validate(cases, changed)


def test_registered_endpoints_use_per_origin_maximum_and_keep_extinctions():
    assert replicate.cases(0)[0] == (210000011, 0, 2, 1400, 0, 1500, 3600)
    rows = []
    for case in replicate.cases(0):
        arm = case[1]
        r = [*case, *([0] * (len(plan.HEADER) - len(case)))]
        r[plan.HEADER.index("test_breeders")] = {
            0: 6, 1: 2, 4: 5, 8: 8, 9: 2, 10: 1, 11: 4, 13: 9
        }.get(arm, 0)
        if arm == 8:
            r[plan.HEADER.index("positive")] = 3
            r[plan.HEADER.index("alive")] = 4
        rows.append(r)
    assert replicate.endpoints(rows) == [6, 7, 4, -1, .75]


def test_crossover_uses_opposite_early_and_late_directions():
    import numpy as np
    from examples.research.week import confirm

    assert confirm.cases(0)[0] == (320000011, 0, 2, 1400, 0, 1500, 3600)
    assert len({c[0] for i in range(confirm.N) for c in confirm.cases(i)}) == 192
    early, late = [{a: np.zeros((2, len(plan.HEADER)), dtype=int)
                    for a in confirm.ARMS} for _ in range(2)]
    cumulative = plan.HEADER.index("breeders")
    test = plan.HEADER.index("test_breeders")
    early[4][0, cumulative], early[8][0, cumulative] = 15, 11
    late[4][0, cumulative], late[13][0, cumulative], late[8][0, cumulative] = 17, 21, 29
    for arm, value in ((8, 18), (9, 3), (10, 5), (11, 0)):
        late[arm][0, test] = value
    assert confirm.effects(early, late).tolist() == [[4, 8, 15, 13, 18], [0] * 5]
