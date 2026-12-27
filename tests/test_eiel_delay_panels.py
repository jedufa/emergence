"""Sampling, panel validation and effect directions for the two-tick study."""
from collections import Counter

import numpy as np
import pytest

from examples.research.delay import confirm, mechanism, screens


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
