"""Sampling, panel validation and effect directions for the two-tick study."""
from collections import Counter

import numpy as np
import pytest

from examples.research.delay import confirm, mechanism, persist, screens


def test_disjoint_origins_and_design():
    pairs = [confirm.seeds(i) for i in range(confirm.N)]
    assert len({seed for pair in pairs for seed in pair[:2]}) == 256
    assert Counter(pair[2] for pair in pairs) == {-1: 64, 1: 64}
    development = [c for name in screens.SCREENS for c in screens.cases(name)]
    assert len(development) == 3320
    assert sum(len(screens.modes(c)) for c in development) == 9540
    assert not {c[0] for c in development}.intersection(seed for pair in pairs for seed in pair[:2])
    assert len(confirm.ORDER) == len(set(confirm.ORDER)) == 61
    assert len(mechanism.cases(0)) == 15


def fixture():
    rows = []
    for src, arm in confirm.ORDER:
        record = dict.fromkeys(confirm.HEADER, 0)
        record.update(zip(confirm.HEADER, (*confirm.seeds(0), src, arm)))
        record["alive"] = 256 if arm.endswith("start") else 0
        rows.append(list(map(str, record.values())))
    return rows


@pytest.mark.parametrize("arm,field", [
    ("late", "host"), ("late_start", "alive"), ("train", "cut2"),
    ("host", "breeders"), ("cut", "mutations"), ("intact", "earned"),
])
def test_bad_row_cannot_pass(arm, field):
    rows = fixture()
    confirm.validate(0, rows)
    row = rows[confirm.ORDER.index(("selected", arm))]
    row[confirm.HEADER.index(field)] = "1"
    with pytest.raises(ValueError):
        confirm.validate(0, rows)


def test_primary_timing_controls_use_the_per_origin_maximum():
    data = {key: {k: np.zeros(2) for k in confirm.HEADER[5:]} for key in confirm.ORDER}
    data["selected", "late"]["breeders"][:] = [12, 14]
    data["selected", "late_one"]["breeders"][:] = [11, 0]
    data["selected", "late_three"]["breeders"][:] = [0, 17]
    s = data["selected", "late_start"]
    s["lag1"][:] = [-70, 0]
    s["lag2"][:] = [95, 31]
    s["lag3"][:] = [12, -43]
    effects = confirm.effects(data)
    assert len(effects) == 9
    assert effects["transfer_timing"].tolist() == [1, -3]
    assert effects["late_action_specificity"] * confirm.DEN == pytest.approx([25, -12])


def test_recovery_origins_and_windows():
    training = {c[0] for name in screens.SCREENS for c in screens.cases(name)}
    main = {seed for i in range(confirm.N) for seed in confirm.seeds(i)[:2]}
    diagnostic = {mechanism.cases(i)[0][0] for i in range(mechanism.N)}
    pilot = {persist.seeds(i, False)[0] for i in range(persist.N)}
    scan = [persist.seeds(i, True) for i in range(persist.SCAN_N)]
    assert len({seed for seed, _ in scan} - (training | main | diagnostic | pilot)) == 80
    assert Counter(m for _, m in scan) == {-1: 40, 1: 40}
    assert len(set(persist.SCAN_ORDER)) == len(persist.SCAN_ORDER) == 20
    assert len(set(persist.ORDER)) == len(persist.ORDER) == 17


@pytest.mark.parametrize("index,field,new_value", [
    (2, "arm", "ordinary"), (3, "after", 7200), (3, "breeders", 1),
    (2, "lost", -1), (2, "alive", 513), (2, "pos", 3),
    (2, "decisions", 1), (1, "alive", 0), (0, "mapping", -1),
])
def test_recovery_score_rejects_bad_data(index, field, new_value):
    seed, mapping = persist.seeds(0, True)
    rows = [list(map(str, (seed, mapping, name, tick, 2, 4, 2, 12, 3, 2, 5, 5, 1, 0, 0)))
            for name, tick in persist.SCAN_ORDER]
    persist.validate(rows, seed, mapping, persist.SCAN_ORDER)
    rows[index][persist.HEADER.index(field)] = str(new_value)
    with pytest.raises(ValueError):
        persist.validate(rows, seed, mapping, persist.SCAN_ORDER)


def test_recovery_choice_rejects_lost_worlds_and_uncertain_gains():
    def estimates():
        return [dict(name=arm + "_" + metric, mean=mean, lower_family=lower)
                for arm, (survival, gain, bound) in example.items()
                for metric, mean, lower in [("survival", survival, -1), ("breeders", gain, bound)]]

    example = dict(half=(0, 10, 1), third=(0, 9, 2), fourth=(0, 10, 1),
                   fifth=(-0.01, 20, 1), ordinary=(0, 50, 0))
    assert persist.working_rate(estimates()) == "fourth"
    example.update(half=(0, 12, 1))
    assert persist.working_rate(estimates()) == "half"
    example = {a: (0, 12, -1) for a in example}
    assert persist.working_rate(estimates()) == "extra"
