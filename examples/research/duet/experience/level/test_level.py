"""Small sensor, replay and pairing checks. No prospective worlds run."""
from pathlib import Path
import subprocess

import numpy as np
import pytest

if __package__:
    from . import compare, measure
else:
    import compare
    import measure


def test_seeds_and_resampling_unit():
    assert len({v for pair in compare.keys(False) for v in pair}) == 192
    assert not set(compare.keys(True)).intersection(compare.keys(False))
    d = {k: dict(alive=np.array([0, 0]), breeders=np.array([0, 0]),
                 up=np.array([0, 0]), down=np.array([0, 0]), paired=np.array([0, 0]))
         for k in compare.ORDER}
    d["centered", "own"].update(alive=np.array([512, 0]), breeders=np.array([80, 3]),
                                 up=np.array([2, 0]), down=np.array([1, 0]), paired=np.array([5, 0]))
    d["centered", "repeat"]["breeders"] = np.array([3, 10])
    effects = compare.effects(d)
    assert len(effects) == 14
    assert effects["centered_breeders_repeat"].tolist() == [77, -7]
    assert effects["centered_response"].tolist() == [0.2, 0]
    assert effects["raw_survival_blind"].tolist() == [0, 0]


def test_cut_cannot_have_a_directional_response():
    key = compare.keys(True)[0]
    rows = {k: [str(key[0]), str(key[1]), "centered", k] + ["0"]*(len(compare.HEADER)-4)
            for k in compare.STAGES}

    def assign(k, **fields):
        for col, value in fields.items():
            rows[k][compare.HEADER.index(col)] = str(value)

    assign("probe", alive=256, paired=1792, visible=1792, neither=1792)
    compare.validate(key, "centered", list(rows.values()))
    assign("immediate", ticks=1, decisions=1, prev_zero=1, checked=1, paired=1, visible=1, up=1)
    with pytest.raises(ValueError, match="live probe"):
        compare.validate(key, "centered", list(rows.values()))


def test_native_bins_and_older_input(tmp_path):
    source = tmp_path / "test.cpp"
    source.write_text(r'''
#include "study.hpp"
using namespace levels;
int main() {
    for (int e=0;e<=32767;++e) {
        assert(level(e,centered)==clamp_i8(e/8-16)+12);
        assert(level(e,raw)==e-32);
    }
    assert(level(31,centered)==-1 && level(32,centered)==0 && level(39,centered)==0);
    Agent a{};
    a.g.copy[0][0]=1;
    a.g.copy[0][rec+n]=1;
    History h;
    h.to=32;
    assert(h.read(a.g,28,centered)[1]==-1);
    assert(h.read(a.g,36,centered)[1]==0);
    assert(h.read(a.g,28,centered,false)==h.read(a.g,36,centered,false));
    // With recurrent input fixed, the level reading is independent of prior energy.
    Observer s;
    auto b=a;
    s.update(a,0,raw,intact,8,35);
    s.update(b,1,raw,intact,45,35);
    assert(a.h==b.h && s.prev[0]==1 && s.prev[1]==-1);
}
''')
    exe = tmp_path / "test"
    subprocess.run(measure.screen.FLAGS + ["-I", Path(__file__).parent, source, "-o", exe], check=True)
    subprocess.run([exe], check=True)
