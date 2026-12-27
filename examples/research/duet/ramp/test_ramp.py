"""Synthetic fixtures for the predeclared comparison and its independent audit."""
import csv

import numpy as np
import pytest

from examples.research.duet.ramp import audit, compare


def synthetic():
    # Aggregate accounting fixture, with no simulation or study seeds.
    case = {}
    for path, stage in audit.expected_keys():
        if stage in audit.STEPS:
            ticks = audit.STEPS[stage]
            duration = ticks - dict(warm=0, first=3600, add=6000, rise=9000, hard=12000)[stage]
        elif stage.endswith("_start"):
            ticks, duration = 1800, 1800
        else:
            ticks, duration = 7200, 5400
        x = dict.fromkeys(audit.COUNTS, 0)
        x.update(alive=256, births=500, breeders=200, decisions=256*duration, gg=256*duration,
                 elapsed=ticks, minimum=245, total_waste=256)
        case[path, stage] = x
    return case


def test_protocol_and_checkpoints():
    records = synthetic()
    assert len(records) == 36
    assert list(records) == [(p, s) for p, s, end in compare.ORDER]
    audit.check_origin(records)
    key = (17, 29, 1, -1)
    rows = [list(map(str, (*key, p, s, *x.values()))) for (p, s), x in records.items()]
    compare.validate(key, rows)
    with pytest.raises(ValueError):
        compare.validate(key, rows[:-1])
    with pytest.raises(ValueError):
        compare.validate(key, rows[::-1])


@pytest.mark.parametrize("change", [
    {"mutations": 1}, {"decisions": 1}, {"alive": 513}, {"total_waste": 4000000},
    {"elapsed": 7199}, {"minimum": 0}, {"breeders": 501},
    {"ggg": 1, "bad": 1, "lost": 2},  # GG cannot have negative uptake at full exposure.
])
def test_bad_frozen_totals(change):
    records = synthetic()
    records["both_hold", "flux"].update(change)
    with pytest.raises(ValueError):
        audit.check_origin(records)


def test_blank_recipient_and_absorbing_extinction():
    records = synthetic()
    hard = records["both_hold", "hard"]
    hard.update(alive=0, minimum=0)
    audit.check_origin(records)
    records["both_hold", "noise_a"]["breeders"] = 199
    with pytest.raises(ValueError, match="blank"):
        audit.check_origin(records)
    records = synthetic()
    records["both_hold", "flux_start"].update(alive=0, minimum=0)
    with pytest.raises(ValueError, match="population"):
        audit.check_origin(records)


def test_per_origin_controls_and_common_resampling(tmp_path):
    cases = [synthetic() for _ in range(4)]
    cases[0]["both_hold", "noise_a"]["breeders"] = 150
    cases[0]["both_hold", "noise_b"]["breeders"] = 0
    cases[1]["both_hold", "noise_b"]["breeders"] = 230
    cases[1]["both_hold", "a3"]["breeders"] = 285
    cases[2]["transport", "flux"]["alive"] = 0
    cases[2]["both_hold", "on"]["alive"] = 0
    cases[2]["both_hold", "cut"]["breeders"] = 20
    cases[2]["both_hold", "on_noise_b"]["breeders"] = 201
    assert audit.differences(cases[0]) == (0, 0, 50, 0, 0, 0)
    assert audit.differences(cases[1]) == (0, 0, -30, -85, 0, 0)
    assert audit.differences(cases[2]) == (1, -1, 0, 0, 180, -1)
    data = {k: {v: np.array([c[k][v] for c in cases]) for v in ("alive", "breeders")}
            for k in cases[0]}
    stats = compare.recovery.panel.summarize(compare.effects(data), seed=1010321, draws=20000)
    path = tmp_path / "effects.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)
    audit.verify(cases, path)
    cases[0]["both_hold", "noise_a"]["breeders"] = 149
    with pytest.raises(ValueError, match="mismatch"):
        audit.verify(cases, path)
