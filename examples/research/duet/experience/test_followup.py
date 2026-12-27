"""Fast checks of controls, time boundaries and gain handling."""
from pathlib import Path
import csv
import subprocess

import pytest

from examples.research.duet.experience import from_zero
from examples.research.duet.experience.bias import study as bias
from examples.research.duet.experience.ceiling import study as ceiling
from examples.research.duet.experience.seven import study as seven
from examples.research.duet.experience.timing import replay, study as timing

HERE = Path(__file__).resolve().parent


def test_key_pairing():
    assert len(set(bias.KEYS)) == 2048
    assert len(set(seven.KEYS)) == 48
    assert set(bias.KEYS).isdisjoint(seven.KEYS)
    assert bias.KEYS[from_zero.INDEX] == from_zero.SEED
    assert len(set(k for k, c in timing.KEYS)) == 24
    assert all(k in bias.KEYS and c in (0, 1) for k, c in timing.KEYS)
    assert timing.KEYS[5] == (3312321937, 1)
    assert timing.KEYS[17] == (3350172442, 1)
    assert len(ceiling.schedule(False)) == 40
    assert len(seven.schedule(6, False)) == 28
    assert len(seven.schedule(12, False)) == 44
    assert len(timing.schedule(False)) == 96
    assert len(timing.schedule(True)) == 52


def test_bad_files(tmp_path):
    p = tmp_path/"x.csv"
    p.write_text("test\n")
    with pytest.raises(ValueError, match="digest differs"):
        from_zero.verify(p)
    for i in replay.HASH:
        with pytest.raises(ValueError, match="52 measurement"):
            replay.verify(p, i)
    (tmp_path/"states.bin").touch()
    (tmp_path/"events.bin").touch()
    with pytest.raises(ValueError, match="invalid boundaries"):
        from_zero.ledger(tmp_path, ["0"]*29, [])
    other = tmp_path/"other"
    other.mkdir()
    (other/"states.bin").touch()
    (other/"events.bin").touch()
    with pytest.raises(ValueError, match="invalid tape length"):
        from_zero.ledger(other, ["0 0"]*29, [])


def test_gain_from_native_row(tmp_path):
    exe = tmp_path/"world"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O2",
                    "-DDUET_UNITS=2", HERE/"bias/world.cpp", "-o", exe], check=True)

    def simulate(gain):
        out = subprocess.check_output([exe], input=f"1050000013 {gain}\n", text=True)
        return list(csv.reader(out.splitlines()))

    rows = simulate(-1)
    v = bias.validate(1050000013, rows)
    assert v[0]["grandchild"] and not v[32]["grandchild"]
    for gain in bias.GAINS:
        assert simulate(gain) == [r for r in rows if r[1] == str(gain) and r[2] != "short"]
    rows[0][bias.HEADER.index("generations")] = "0"
    with pytest.raises(ValueError, match="invalid descent"):
        bias.validate(1050000013, rows)


@pytest.mark.parametrize("module,identity", [(ceiling, 42), (seven, (42, 12)), (timing, (42, 1))])
def test_after_extinction(module, identity):
    rows = []
    schedule = module.schedule(12, False) if module == seven else module.schedule(False)
    for phase, part in schedule:
        v = dict.fromkeys(module.HEADER, 0)
        v.update(seed=42, phase=phase, part=part)
        if module == seven:
            v["cap"] = 12
        if module == timing:
            v["constant"] = 1
        if not rows:
            v.update(ticks=1, decisions=256)
        else:
            v["start"] = 1
        rows.append([str(v[k]) for k in module.HEADER])
    module.validate(identity, rows)
    with pytest.raises(ValueError):
        module.validate(identity, rows[:-1])
    rows[-1][module.HEADER.index("active")] = "1"
    with pytest.raises(ValueError):
        module.validate(identity, rows)
